//! The copying (semi-space) garbage collector.
//!
//! This implements a Cheney-style semi-space copying collector. The GC heap is
//! divided into two halves: the "active" semi-space where new objects are
//! allocated, and the "idle" semi-space. During collection, live objects are
//! copied from the idle space (which was the previous active space) to the new
//! active space, and all roots are updated to point to the new locations.
//!
//! Allocation is a simple bump pointer within the active semi-space.
//!
//! This collector does not require any read or write barriers.

use super::VMArrayRef;
use super::WaitqueueKeys;
use super::is_poisoned;
use super::trace_infos::TraceInfos;
use crate::runtime::vm::{
    ExternRefHostDataId, GarbageCollection, GcHeap, GcHeapObject, GcProgress, GcRootsIter,
    GcRuntime, GcStoreTraceState, SendSyncUnsafeCell, TraceInfo, TypedGcRef, VMCopyingHeader,
    VMCopyingHeapData, VMExternRef, VMGcHeader, VMGcRef, VMMemoryDefinition,
};
use crate::{Engine, bail_bug, prelude::*};
use alloc::sync::Arc;
use core::{
    alloc::Layout, any::Any, mem, num::NonZeroU32, ptr::NonNull, sync::atomic::AtomicUsize,
};
use wasmtime_environ::copying::{
    ALIGN, ARRAY_LENGTH_OFFSET, CopyingTypeLayouts, HEADER_COPIED_BIT, HEADER_SIZE, InlineTraceInfo,
};
#[cfg(feature = "std")]
use wasmtime_environ::copying::{CARD_SHIFT, FORWARDING_REF_OFFSET, MIN_OBJECT_SIZE};
use wasmtime_environ::{
    GcArrayLayout, GcStructLayout, GcTypeLayouts, POISON, VMGcKind, VMSharedTypeIndex, gc_assert,
};

#[expect(clippy::cast_possible_truncation, reason = "known to not overflow")]
const GC_REF_ARRAY_ELEMS_OFFSET: u32 = ARRAY_LENGTH_OFFSET + (mem::size_of::<u32>() as u32);

/// The copying collector.
#[derive(Default)]
pub struct CopyingCollector {
    layouts: CopyingTypeLayouts,
}

unsafe impl GcRuntime for CopyingCollector {
    fn layouts(&self) -> &dyn GcTypeLayouts {
        &self.layouts
    }

    fn new_gc_heap(&self, _engine: &Engine) -> Result<Box<dyn GcHeap>> {
        let heap = CopyingHeap::new()?;
        let heap = try_new::<Box<CopyingHeap>>(heap)?;
        Ok(heap as _)
    }
}

// Safety: All copying collector objects have a `VMCopyingHeader`.
unsafe impl GcHeapObject for VMCopyingHeader {
    #[inline]
    fn is(_header: &VMGcHeader) -> bool {
        true
    }
}

impl VMCopyingHeader {
    /// Get the size of this object in the GC heap.
    #[inline]
    fn object_size(&self) -> u32 {
        self.object_size
    }

    /// Check whether this object has been copied to the new semi-space during
    /// a collection.
    #[inline]
    fn copied(&self) -> bool {
        self.header.reserved_u26() & HEADER_COPIED_BIT != 0
    }

    /// Mark this object as having been copied to the new semi-space.
    #[inline]
    fn set_copied(&mut self) {
        let reserved = self.header.reserved_u26();
        self.header.set_reserved_u26(reserved | HEADER_COPIED_BIT);
    }

    /// Decode the inline trace info from this header's reserved bits.
    #[inline]
    fn inline_trace_info(&self) -> InlineTraceInfo {
        InlineTraceInfo::decode(self.header.reserved_u26())
    }
}

/// A copying collector header together with a forwarding reference.
///
/// During collection, after an object has been copied to the new semi-space,
/// its old location is overwritten with the forwarding reference pointing to
/// the new location.
#[repr(C)]
struct VMCopyingHeaderAndForwardingRef {
    header: VMCopyingHeader,
    forwarding_ref: Option<VMGcRef>,
}

// Safety: All copying collector objects have a `VMCopyingHeader` and space for
// the forwarding reference.
unsafe impl GcHeapObject for VMCopyingHeaderAndForwardingRef {
    #[inline]
    fn is(_header: &VMGcHeader) -> bool {
        true
    }
}

impl VMCopyingHeaderAndForwardingRef {
    /// Get the forwarding reference for this object, if it has been copied
    /// during the current collection.
    fn forwarding_ref(&self) -> Result<Option<VMGcRef>> {
        debug_assert!(
            self.header.object_size()
                >= u32::try_from(mem::size_of::<VMCopyingHeaderAndForwardingRef>()).unwrap()
        );
        Ok(if self.header.copied() {
            match self.forwarding_ref.as_ref() {
                Some(r) => Some(r.unchecked_copy()),
                None => bail_bug!("should always have a forwarding ref if the copied bit is set"),
            }
        } else {
            None
        })
    }

    /// Set the forwarding reference for this object and mark it as copied.
    fn set_forwarding_ref(&mut self, forwarding_ref: VMGcRef) {
        debug_assert!(!self.header.copied());
        debug_assert!(
            self.header.object_size()
                >= u32::try_from(mem::size_of::<VMCopyingHeaderAndForwardingRef>()).unwrap()
        );
        self.header.set_copied();
        self.forwarding_ref = Some(forwarding_ref);
    }
}

/// The header for an array in the copying collector.
#[repr(C)]
struct VMCopyingArrayHeader {
    header: VMCopyingHeader,
    length: u32,
}

unsafe impl GcHeapObject for VMCopyingArrayHeader {
    #[inline]
    fn is(header: &VMGcHeader) -> bool {
        header.kind() == Some(VMGcKind::ArrayRef)
    }
}

/// greent patch: the representation of a waitqueue in the copying collector.
#[repr(C)]
struct VMCopyingWaitqueue {
    /// Room for the forwarding ref, as in `VMCopyingExternRef`.
    header: VMCopyingHeaderAndForwardingRef,
    key: u32,
}

unsafe impl GcHeapObject for VMCopyingWaitqueue {
    #[inline]
    fn is(header: &VMGcHeader) -> bool {
        header.kind() == Some(VMGcKind::WaitqueueRef)
    }
}

/// The representation of an `externref` in the copying collector.
#[repr(C)]
struct VMCopyingExternRef {
    /// NB: Explicitly leave room for the forwarding ref so that our other
    /// fields aren't overwritten after copying to the new semi-space.
    header: VMCopyingHeaderAndForwardingRef,

    /// The raw encoding of this ref's `ExternRefHostDataId`; the ID type does
    /// not accept every bit pattern, and heap bytes are untrusted.
    host_data: u32,

    /// Link to the next `externref` in this semi-space.
    next_extern_ref: Option<VMExternRef>,
}

unsafe impl GcHeapObject for VMCopyingExternRef {
    #[inline]
    fn is(header: &VMGcHeader) -> bool {
        header.kind() == Some(VMGcKind::ExternRef)
    }
}

/// A [`VMCopyingHeapData`] as this heap owns it.
///
/// Compiled Wasm holds a pointer to the inner `VMCopyingHeapData` and bumps its
/// allocation pointer, so all of the runtime's own accesses go through an
/// `UnsafeCell`. Both this wrapper and `SendSyncUnsafeCell` are
/// `repr(transparent)`, so the layout that compiled code sees is exactly the
/// generated one.
#[derive(Default)]
#[repr(transparent)]
struct VMCopyingHeapDataCell {
    inner: SendSyncUnsafeCell<VMCopyingHeapData>,
}

impl VMCopyingHeapDataCell {
    fn bump_ptr(&self) -> u32 {
        // Safety: `inner` is valid to read from.
        unsafe { (*self.inner.get()).bump_ptr }
    }

    fn set_bump_ptr(&mut self, val: u32) {
        self.inner.get_mut().bump_ptr = val;
    }

    fn active_space_end(&self) -> u32 {
        // Safety: `inner` is valid to read from.
        unsafe { (*self.inner.get()).active_space_end }
    }

    fn set_active_space_end(&mut self, val: u32) {
        self.inner.get_mut().active_space_end = val;
    }
}

/// Get a typed reference to a copying-collector object from a raw `VMGcRef`.
fn copying_ref(gc_ref: &VMGcRef) -> &TypedGcRef<VMCopyingHeader> {
    debug_assert!(!gc_ref.is_i31());
    gc_ref.as_typed_unchecked()
}

/// Get a typed reference to a forwarding-ref header from a raw `VMGcRef`.
fn header_and_forwarding_ref(gc_ref: &VMGcRef) -> &TypedGcRef<VMCopyingHeaderAndForwardingRef> {
    debug_assert!(!gc_ref.is_i31());
    gc_ref.as_typed_unchecked()
}

fn externref_to_copying(externref: &VMExternRef) -> &TypedGcRef<VMCopyingExternRef> {
    let gc_ref = externref.as_gc_ref();
    debug_assert!(!gc_ref.is_i31());
    gc_ref.as_typed_unchecked()
}

/// Round a raw GC-heap byte length down to a usable capacity.
///
/// The result is a multiple of `2 * ALIGN` so that each semi-space (half the
/// capacity) is itself a multiple of `ALIGN`. (Rounding only to `ALIGN` is not
/// enough: e.g. `0xffff_fff0` is an odd multiple of `ALIGN`, and halving it
/// yields the misaligned `0x7fff_fff8`).
fn round_down_heap_capacity(current_length: usize) -> u32 {
    let len = u32::try_from(current_length).unwrap_or(u32::MAX);
    len & !(2 * ALIGN - 1)
}

/// A copying (semi-space) heap.
struct CopyingHeap {
    /// For every type that we have allocated in this heap, how do we trace it?
    trace_infos: TraceInfos,

    /// Count of how many no-gc scopes we are currently within.
    no_gc_count: u64,

    /// The storage for the GC heap itself.
    memory: Option<crate::vm::Memory>,

    /// The cached `VMMemoryDefinition` for `self.memory` so that we don't have
    /// to make indirect calls through a `dyn LinearMemory` object.
    ///
    /// Must be updated and kept in sync with `self.memory`, cleared when the
    /// memory is taken and updated when the memory is replaced.
    vmmemory: Option<VMMemoryDefinition>,

    /// JIT-accessible allocation state: bump pointer and active-space end.
    ///
    /// NB: The bump pointer is written to by compiled Wasm code via the pointer
    /// returned by `vmctx_gc_heap_data`.
    vmctx_data: VMCopyingHeapDataCell,

    /// The start of the active semi-space.
    active_space_start: u32,

    /// The start of the idle semi-space.
    idle_space_start: u32,

    /// The end of the idle semi-space.
    idle_space_end: u32,

    /// "Pointer" (really an index) to the start of the worklist.
    ///
    /// This is always within the active semi-space and is always less than or
    /// equal to `bump_ptr`.
    ///
    /// This is used to implement a Cheney-style worklist: grey objects (the set
    /// of objects that have been copied to the new semi-space but have not yet
    /// been scanned) are always within `worklist_ptr..bump_ptr`. The worklist
    /// is empty when `worklist_ptr == bump_ptr` and we can pop from the
    /// worklist by advancing `worklist_ptr`.
    worklist_ptr: u32,

    /// The set of `externref`s in the active semi-space.
    ///
    /// The set is implemented as an intrusive linked-list, and this is the
    /// head of the list.
    active_extern_ref_set_head: Option<VMExternRef>,

    /// Like `active_extern_ref_set_head` but for the idle semi-space.
    idle_extern_ref_set_head: Option<VMExternRef>,

    /// greent patch: the heap this one shares with other stores. Its "active
    /// space" is then the chunk it bump-allocates in; it collects only the
    /// whole shared heap (`begin_shared_collection`).
    shared: Option<Arc<super::SharedGcHeapInner>>,

    /// greent patch: the keys of the waitqueues in this heap (the shared
    /// heap's, when shared).
    waitqueues: Arc<WaitqueueKeys>,

    /// greent patch: the keys of the waitqueues the collection in progress
    /// has copied so far.
    live_waitqueues: Vec<u32>,

    /// greent patch: the collection in progress is one of only the young part
    /// of a generational shared heap, copying into the old one from here on.
    minor: Option<u32>,
}

/// greent patch: objects larger than this are allocated in the old part.
pub(super) const LARGE: u32 = 32 << 10;

impl CopyingHeap {
    fn new() -> Result<Self> {
        log::trace!("allocating new copying heap");
        Ok(Self {
            trace_infos: TraceInfos::new(),
            no_gc_count: 0,
            memory: None,
            vmmemory: None,
            vmctx_data: VMCopyingHeapDataCell::default(),
            active_space_start: 0,
            idle_space_start: 0,
            idle_space_end: 0,
            worklist_ptr: 0,
            active_extern_ref_set_head: None,
            idle_extern_ref_set_head: None,
            shared: None,
            waitqueues: Default::default(),
            live_waitqueues: Vec::new(),
            minor: None,
        })
    }

    /// greent patch: take a new chunk of the shared heap to allocate `size`
    /// bytes in, if there is room.
    fn take_shared_chunk(&mut self, size: u32) -> bool {
        let Some(chunk) = self.shared.as_ref().and_then(|s| s.take_chunk(size)) else {
            return false;
        };
        self.fill_shared_chunk();
        self.active_space_start = chunk.start;
        self.set_active_space_end(chunk.end);
        self.set_bump_ptr(chunk.start);
        true
    }

    /// greent patch: leave no unused bytes behind the last object of this
    /// store's chunk if it is in the old part of a generational heap, where a
    /// collection walks the objects.
    fn fill_shared_chunk(&mut self) {
        let rest = self.bump_ptr()..self.active_space_end();
        if let Some(shared) = self.shared.as_ref().filter(|s| s.nursery() > 0)
            && rest.start >= shared.nursery()
            && !rest.is_empty()
        {
            shared.fill(rest);
        }
    }

    fn bump_ptr(&self) -> u32 {
        self.vmctx_data.bump_ptr()
    }

    fn set_bump_ptr(&mut self, val: u32) {
        self.vmctx_data.set_bump_ptr(val);
    }

    fn active_space_end(&self) -> u32 {
        self.vmctx_data.active_space_end()
    }

    fn set_active_space_end(&mut self, val: u32) {
        self.vmctx_data.set_active_space_end(val);
    }

    fn capacity(&self) -> u32 {
        let len = self.vmmemory.as_ref().unwrap().current_length();
        round_down_heap_capacity(len)
    }

    /// Initialize the semi-spaces for a heap of the given capacity.
    fn initialize_semi_spaces(&mut self) {
        debug_assert_eq!(self.active_space_start, 0);
        debug_assert_eq!(self.active_space_end(), 0);
        debug_assert_eq!(self.idle_space_start, 0);
        debug_assert_eq!(self.idle_space_end, 0);
        debug_assert_eq!(self.bump_ptr(), 0);

        self.resize_semi_spaces();
        self.reset_bump_ptr();
    }

    fn resize_semi_spaces(&mut self) {
        debug_assert_eq!(
            self.active_space_end() - self.active_space_start,
            self.idle_space_end - self.idle_space_start,
            "the active and idle spaces should be the same size"
        );

        // We only adjust the semi-space regions for new memory capacity if the
        // active semi-space is the first half of the GC heap. Else, when the
        // the second half of the GC heap is the active semi-space, wait until
        // the next collection to automatically update the regions.
        if self.idle_space_start < self.active_space_start {
            return;
        }

        let capacity = self.capacity();
        let halfway = capacity / 2;

        debug_assert!(self.bump_ptr() <= halfway);
        debug_assert!(self.idle_space_start <= halfway);
        debug_assert!(self.active_space_end() <= halfway);

        self.set_active_space_end(halfway);
        self.idle_space_start = halfway;
        self.idle_space_end = capacity;

        debug_assert_eq!(
            self.active_space_end() - self.active_space_start,
            self.idle_space_end - self.idle_space_start,
            "the active and idle spaces should be the same size"
        );
    }

    fn reset_bump_ptr(&mut self) {
        // We always need to keep `bump_ptr` aligned to `ALIGN`.
        //
        // When the active space is the first half of the GC heap, we need to
        // skip past index 0, since `VMGcRef` is a `NonZeroU32`.
        //
        // When the active space is the second half of the GC heap, we *also*
        // skip the first `ALIGN` bytes. This ensures that the active and idle
        // spaces are always equally sized, which is required to guarantee that
        // evacuating objects from one to the other will succeed.
        let mut bp = self.active_space_start;
        if self.active_space_end() - self.active_space_start >= ALIGN {
            bp += ALIGN;
        }
        self.set_bump_ptr(bp);
        debug_assert!(self.bump_ptr().is_multiple_of(ALIGN));
    }

    /// Allocate `size` bytes from the active semi-space bump pointer.
    ///
    /// Returns `None` if there isn't enough room.
    fn allocate(&mut self, size: u32) -> Option<u32> {
        debug_assert!(size.is_multiple_of(ALIGN));
        debug_assert!(self.bump_ptr().is_multiple_of(ALIGN));
        debug_assert!(self.bump_ptr() >= self.active_space_start);
        debug_assert!(self.bump_ptr() <= self.active_space_end());

        let result = self.bump_ptr();
        let new_bump_ptr = result.checked_add(size)?;
        if new_bump_ptr > self.active_space_end() {
            return None;
        }

        self.set_bump_ptr(new_bump_ptr);
        debug_assert!(self.bump_ptr().is_multiple_of(ALIGN));
        debug_assert!(self.bump_ptr() >= self.active_space_start);
        debug_assert!(self.bump_ptr() <= self.active_space_end());

        Some(result)
    }

    /// Check whether an index is within the active semi-space.
    fn is_in_active_space(&self, index: u32) -> bool {
        index >= self.active_space_start && index < self.active_space_end()
    }

    /// Check whether an index is within the idle semi-space.
    fn is_in_idle_space(&self, index: u32) -> bool {
        index >= self.idle_space_start && index < self.idle_space_end
    }

    /// Swap the active and idle semi-spaces.
    fn flip(&mut self) {
        debug_assert_eq!(
            self.active_space_end() - self.active_space_start,
            self.idle_space_end - self.idle_space_start,
            "the active and idle spaces should be the same size"
        );

        mem::swap(&mut self.active_space_start, &mut self.idle_space_start);
        let new_active_space_end = self.idle_space_end;
        self.idle_space_end = self.active_space_end();
        self.set_active_space_end(new_active_space_end);
        self.reset_bump_ptr();

        // The active idle list becomes the old active list; the active list is
        // cleared because we are starting fresh in the new space.
        self.idle_extern_ref_set_head = self.active_extern_ref_set_head.take();
    }

    /// Initialize the worklist at the start of a collection.
    fn initialize_worklist(&mut self) {
        self.worklist_ptr = self.bump_ptr();
    }

    /// Pop the next item off the worklist, or return `None` if the worklist is
    /// empty.
    fn worklist_pop(&mut self) -> Result<Option<VMGcRef>> {
        debug_assert!(
            self.is_in_active_space(self.worklist_ptr)
                || self.worklist_ptr == self.active_space_end()
        );
        debug_assert!(
            self.is_in_active_space(self.bump_ptr()) || self.bump_ptr() == self.active_space_end()
        );
        debug_assert!(self.worklist_ptr <= self.bump_ptr());

        if self.worklist_ptr == self.bump_ptr() {
            return Ok(None);
        }

        let result = self.worklist_ptr;
        let result = match NonZeroU32::new(result) {
            Some(result) => result,
            None => bail_bug!("worklist ptr is zero"),
        };
        let result = match VMGcRef::from_heap_index(result) {
            Some(result) => result,
            None => bail_bug!("corrupt worklist_ptr"),
        };

        let obj_size = self.index(copying_ref(&result))?.object_size();

        self.worklist_ptr += obj_size;
        debug_assert!(self.worklist_ptr <= self.bump_ptr());

        Ok(Some(result))
    }

    /// Insert `gc_ref`, which points to a grey object, into the worklist.
    fn worklist_insert(&self, gc_ref: &VMGcRef) -> Result<()> {
        // This is a no-op: insertion happens implicitly in `copy` when
        // allocating space for the copied object and advancing the
        // `bump_ptr`. But we still define and call this method just for the
        // debug assertions.
        if !cfg!(debug_assertions) {
            return Ok(());
        }

        let index = gc_ref.heap_index()?.get();
        debug_assert!(self.is_in_active_space(index));
        let obj_size = self.index(copying_ref(gc_ref))?.object_size();
        debug_assert_eq!(index + obj_size, self.bump_ptr());
        debug_assert!(self.worklist_ptr <= index);
        Ok(())
    }

    /// Get-or-create the location of this idle-space ref in the new active
    /// semi-space.
    fn forward(&mut self, from_ref: &VMGcRef) -> Result<VMGcRef> {
        debug_assert!(!from_ref.is_i31());
        debug_assert!(self.is_in_idle_space(from_ref.heap_index()?.get()));

        if let Some(to_ref) = self
            .index(header_and_forwarding_ref(from_ref))?
            .forwarding_ref()?
        {
            return Ok(to_ref);
        }
        self.copy(from_ref)
    }

    /// Copy this idle-space ref into the new active semi-space and return its
    /// new location.
    fn copy(&mut self, from_ref: &VMGcRef) -> Result<VMGcRef> {
        debug_assert!(!from_ref.is_i31());
        let from_index = from_ref.heap_index()?.get();
        debug_assert!(self.is_in_idle_space(from_index));
        debug_assert!(!self.index(copying_ref(from_ref))?.copied());

        let size = self.index(copying_ref(from_ref))?.object_size();
        let to_index = match self.allocate(size) {
            Some(i) => i,
            None => {
                bail_bug!(
                    "\
there should always be enough room in the active semi-space for objects that \
survived collection, since the active space is the same size as the idle space",
                )
            }
        };
        debug_assert!(self.is_in_active_space(to_index));

        let to_ref = match NonZeroU32::new(to_index).and_then(VMGcRef::from_heap_index) {
            Some(r) => r,
            None => bail_bug!("invalid to_index"),
        };

        // Copy the object bytes.
        let from_start = usize::try_from(from_index)?;
        let to_start = usize::try_from(to_index)?;
        let size_usize = usize::try_from(size)?;
        let heap = self.heap_slice_mut();
        if heap
            .get(from_start..)
            .and_then(|s| s.get(..size_usize))
            .is_none()
            || heap
                .get(to_start..)
                .and_then(|s| s.get(..size_usize))
                .is_none()
        {
            bail_bug!("corrupt gc heap");
        }
        heap.copy_within(from_start..from_start + size_usize, to_start);

        // Set the forwarding ref in the old (idle-space) object.
        self.index_mut(header_and_forwarding_ref(from_ref))?
            .set_forwarding_ref(to_ref.unchecked_copy());

        // If this is an externref, insert it into the active externref list.
        if self
            .index(copying_ref(&to_ref))?
            .header
            .matches_kind(VMGcKind::ExternRef)
        {
            let old_head = self.active_extern_ref_set_head.take();
            self.index_mut::<VMCopyingExternRef>(to_ref.as_typed_unchecked())?
                .next_extern_ref = old_head;
            self.active_extern_ref_set_head =
                Some(to_ref.unchecked_copy().into_externref_unchecked());
        }

        // greent patch: a waitqueue that survives keeps its key.
        if let Some(waitqueue) = to_ref.as_typed::<VMCopyingWaitqueue>(self) {
            let key = self.index(waitqueue)?.key;
            self.live_waitqueues.push(key);
        }

        self.worklist_insert(&to_ref)?;
        Ok(to_ref)
    }

    /// Trace a grey object's outgoing edges, copying their referents into the
    /// new semi-space if necessary, and updating the object's references with
    /// their forwarded locations in the new semi-space.
    fn scan(
        &mut self,
        gc_ref: &VMGcRef,
        trace_infos: &mut TraceInfos,
        trace_state: &mut GcStoreTraceState<'_>,
    ) -> Result<()> {
        debug_assert!(!gc_ref.is_i31());
        let index = gc_ref.heap_index()?.get();
        debug_assert!(self.is_in_active_space(index));

        let inline_info = self.index(copying_ref(gc_ref))?.inline_trace_info();
        let object_start = usize::try_from(index)?;

        match inline_info {
            InlineTraceInfo::Struct { gc_ref_bitmap } => {
                let mut remaining = gc_ref_bitmap;
                while remaining != 0 {
                    let slot = remaining.trailing_zeros();
                    self.scan_field(object_start, HEADER_SIZE + slot * 4)?;
                    remaining &= remaining - 1;
                }
            }
            InlineTraceInfo::Array { elems_are_gc_refs } => {
                if elems_are_gc_refs {
                    let array_ref = gc_ref.as_arrayref_unchecked();
                    let len = self.array_len(array_ref)?;

                    for i in 0..len {
                        let elem_offset = match i
                            .checked_mul(u32::try_from(mem::size_of::<u32>())?)
                            .and_then(|i| i.checked_add(GC_REF_ARRAY_ELEMS_OFFSET))
                        {
                            Some(i) => i,
                            None => bail_bug!("array element offset overflow"),
                        };
                        self.scan_field(object_start, elem_offset)?;
                    }
                }
            }
            InlineTraceInfo::OutOfLine => {
                let ty = self.index(copying_ref(gc_ref))?.header.ty();
                let Some(ty) = ty else {
                    bail_bug!("out-of-line trace info but no type index");
                };
                match trace_infos.trace_info(&ty, trace_state)? {
                    TraceInfo::Struct { gc_ref_offsets } => {
                        for &offset in gc_ref_offsets {
                            self.scan_field(object_start, offset)?;
                        }
                    }
                    TraceInfo::Array { .. } => {
                        bail_bug!("arrays should always have inline trace info");
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn scan_field(&mut self, object_start: usize, offset: u32) -> Result<()> {
        let offset = usize::try_from(offset)?;
        let field_start = match object_start.checked_add(offset) {
            Some(start) => start,
            None => bail_bug!("field offset overflow"),
        };
        let field_end = field_start + mem::size_of::<u32>();

        let raw = match self
            .heap_slice()
            .get(field_start..)
            .and_then(|s| s.first_chunk())
        {
            Some(raw) => u32::from_le_bytes(*raw),
            None => bail_bug!("corrupt gc heap"),
        };

        if let Some(child) = VMGcRef::from_raw_u32(raw)
            && !child.is_i31()
        {
            debug_assert!(self.is_in_idle_space(child.heap_index()?.get()));
            let new_ref = self.forward(&child)?;
            debug_assert!(self.is_in_active_space(new_ref.heap_index()?.get()));
            // Write the new reference back.
            let new_raw = new_ref.as_raw_u32().to_le_bytes();
            self.heap_slice_mut()[field_start..field_end].copy_from_slice(&new_raw);
        }

        Ok(())
    }
}

unsafe impl GcHeap for CopyingHeap {
    fn is_attached(&self) -> bool {
        debug_assert_eq!(self.memory.is_some(), self.vmmemory.is_some());
        self.memory.is_some()
    }

    fn attach_shared(
        &mut self,
        memory: crate::vm::Memory,
        shared: Arc<super::SharedGcHeapInner>,
    ) -> Result<()> {
        assert!(!self.is_attached());
        // Allocation takes the first chunk: the active space starts empty.
        self.vmmemory = Some(memory.vmmemory());
        self.memory = Some(memory);
        self.waitqueues = shared.waitqueues.clone();
        self.shared = Some(shared);
        Ok(())
    }

    fn is_shared(&self) -> bool {
        self.shared.is_some()
    }

    fn shared_heap(&self) -> Option<&Arc<super::SharedGcHeapInner>> {
        self.shared.as_ref()
    }

    fn gc_object_data_mut(&mut self, gc_ref: &VMGcRef) -> Result<&mut crate::vm::VMGcObjectData> {
        let start = gc_ref.heap_index()?.get();
        let size = self.object_size(gc_ref)?;
        if let Some(shared) = &self.shared {
            shared.mark(start, u32::try_from(size)?);
        }
        let start = usize::try_from(start)?;
        match self.heap_slice_mut().get_mut(start..start.saturating_add(size)) {
            Some(data) => Ok(data.into()),
            None => bail_bug!("gc object out of bounds"),
        }
    }

    fn begin_shared_collection(
        &mut self,
        from: core::ops::Range<u32>,
        to: core::ops::Range<u32>,
        minor: Option<u32>,
    ) {
        debug_assert!(self.shared.is_some());
        self.minor = minor;
        debug_assert!(self.active_extern_ref_set_head.is_none());
        self.active_space_start = from.start;
        self.set_active_space_end(from.end);
        self.set_bump_ptr(from.end);
        self.idle_space_start = to.start;
        self.idle_space_end = to.end;
    }

    fn end_shared_collection(&mut self) -> (core::ops::Range<u32>, u32) {
        let result = (
            self.active_space_start..self.active_space_end(),
            self.bump_ptr(),
        );
        // The rest of the space isn't this store's.
        self.set_bump_ptr(self.active_space_end());
        self.drop_shared_chunk();
        result
    }

    fn drop_shared_chunk(&mut self) {
        debug_assert!(self.shared.is_some());
        self.fill_shared_chunk();
        self.active_space_start = 0;
        self.set_active_space_end(0);
        self.set_bump_ptr(0);
        self.idle_space_start = 0;
        self.idle_space_end = 0;
    }

    fn reserve_shared_chunk(&mut self) {
        self.take_shared_chunk(ALIGN);
    }

    fn attach(&mut self, memory: crate::vm::Memory) {
        assert!(!self.is_attached());
        assert!(!memory.is_shared_memory());
        self.vmmemory = Some(memory.vmmemory());
        self.memory = Some(memory);
        self.initialize_semi_spaces();

        if cfg!(gc_zeal) {
            self.heap_slice_mut().fill(POISON);
        }
    }

    fn detach(&mut self) -> crate::vm::Memory {
        assert!(self.is_attached());

        self.set_bump_ptr(0);
        self.set_active_space_end(0);

        let CopyingHeap {
            no_gc_count,
            memory,
            vmmemory,
            vmctx_data: _,
            active_space_start,
            idle_space_start,
            idle_space_end,
            worklist_ptr,
            active_extern_ref_set_head,
            idle_extern_ref_set_head,
            trace_infos,
            shared,
            waitqueues,
            live_waitqueues,
            minor: _,
        } = self;
        // greent patch: a shared heap's waitqueues outlive this store.
        if shared.take().is_none() {
            waitqueues.give_back_all();
        }
        *waitqueues = Default::default();
        live_waitqueues.clear();

        *no_gc_count = 0;
        *vmmemory = None;
        *active_space_start = 0;
        *idle_space_start = 0;
        *idle_space_end = 0;
        *worklist_ptr = 0;
        *active_extern_ref_set_head = None;
        *idle_extern_ref_set_head = None;
        trace_infos.clear();

        memory.take().unwrap()
    }

    fn as_any(&self) -> &dyn Any {
        self as _
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self as _
    }

    fn enter_no_gc_scope(&mut self) {
        self.no_gc_count += 1;
    }

    fn exit_no_gc_scope(&mut self) {
        self.no_gc_count -= 1;
    }

    fn clone_gc_ref(&mut self, gc_ref: &VMGcRef) -> VMGcRef {
        // The copying collector doesn't use reference counting; cloning is a
        // simple copy.
        gc_ref.unchecked_copy()
    }

    fn write_gc_ref(
        &mut self,
        destination: &mut Option<VMGcRef>,
        source: Option<&VMGcRef>,
    ) -> Result<()> {
        // The copying collector doesn't use reference counting; writes are
        // simple overwrites.
        *destination = source.map(|s| s.unchecked_copy());
        Ok(())
    }

    fn expose_gc_ref_to_wasm(&mut self, _gc_ref: VMGcRef) -> Result<()> {
        // The copying collector doesn't need any special handling when exposing
        // a GC ref to Wasm. There is no over-approximated-stack-roots list.
        Ok(())
    }

    fn alloc_externref(
        &mut self,
        host_data: ExternRefHostDataId,
    ) -> Result<Result<VMExternRef, u64>> {
        // greent patch: the host data table is the store's own, which a
        // collection of a shared heap (by another store) cannot sweep.
        if self.shared.is_some() {
            bail!("a shared GC heap cannot hold `externref`s the host creates");
        }
        let align = usize::try_from(ALIGN).unwrap();
        let size = core::mem::size_of::<VMCopyingExternRef>();
        let size = (size + align - 1) & !(align - 1);
        let mut header = VMGcHeader::externref();
        header.set_reserved_u26(InlineTraceInfo::NO_GC_EDGES.encode());
        let gc_ref = match self.alloc_raw(header, Layout::from_size_align(size, align)?)? {
            Err(n) => return Ok(Err(n)),
            Ok(gc_ref) => gc_ref,
        };
        // Take the old list head before borrowing self mutably through index_mut.
        let old_head = self.active_extern_ref_set_head.take();
        let externref_obj = self.index_mut::<VMCopyingExternRef>(gc_ref.as_typed_unchecked())?;
        externref_obj.host_data = host_data.into_raw();
        externref_obj.next_extern_ref = old_head;
        let externref = gc_ref.into_externref_unchecked();
        self.active_extern_ref_set_head = Some(externref.unchecked_copy());
        Ok(Ok(externref))
    }

    fn alloc_waitqueue(&mut self, key: u32) -> Result<Result<VMGcRef, u64>> {
        let align = usize::try_from(ALIGN).unwrap();
        let size = core::mem::size_of::<VMCopyingWaitqueue>();
        let size = (size + align - 1) & !(align - 1);
        let mut header = VMGcHeader::waitqueue();
        header.set_reserved_u26(InlineTraceInfo::NO_GC_EDGES.encode());
        let gc_ref = match self.alloc_raw(header, Layout::from_size_align(size, align)?)? {
            Err(n) => return Ok(Err(n)),
            Ok(gc_ref) => gc_ref,
        };
        self.index_mut::<VMCopyingWaitqueue>(gc_ref.as_typed_unchecked())?
            .key = key;
        self.waitqueues.insert(key);
        Ok(Ok(gc_ref))
    }

    fn waitqueue_key(&self, gc_ref: &VMGcRef) -> Result<u32> {
        let Some(typed) = gc_ref.as_typed::<VMCopyingWaitqueue>(self) else {
            bail_bug!("not a waitqueue");
        };
        Ok(self.index(typed)?.key)
    }

    fn externref_host_data(&self, externref: &VMExternRef) -> Result<ExternRefHostDataId> {
        let typed_ref = externref_to_copying(externref);
        match ExternRefHostDataId::from_raw(self.index(typed_ref)?.host_data) {
            Some(id) => Ok(id),
            None => bail_bug!("invalid `ExternRefHostDataId`"),
        }
    }

    fn header(&self, gc_ref: &VMGcRef) -> Result<&VMGcHeader> {
        let header: &VMGcHeader = self.index(gc_ref.as_typed_unchecked())?;

        debug_assert!(
            header.kind().is_some(),
            "header: invalid VMGcKind at gc_ref {gc_ref:#p}",
        );

        Ok(header)
    }

    fn header_mut(&mut self, gc_ref: &VMGcRef) -> Result<&mut VMGcHeader> {
        let header: &mut VMGcHeader = self.index_mut(gc_ref.as_typed_unchecked())?;

        debug_assert!(
            header.kind().is_some(),
            "header_mut: invalid VMGcKind at gc_ref {gc_ref:#p}",
        );

        Ok(header)
    }

    fn object_size(&self, gc_ref: &VMGcRef) -> Result<usize> {
        Ok(usize::try_from(
            self.index(copying_ref(gc_ref))?.object_size(),
        )?)
    }

    fn alloc_raw(&mut self, header: VMGcHeader, layout: Layout) -> Result<Result<VMGcRef, u64>> {
        let align = u32::try_from(layout.align()).unwrap();
        ensure!(
            align == ALIGN,
            "copying collector requires all allocations to have alignment {ALIGN}, \
             but got alignment {align}",
        );

        debug_assert!(layout.size() >= core::mem::size_of::<VMCopyingHeader>());
        debug_assert_eq!(
            self.bump_ptr() % ALIGN,
            0,
            "bump_ptr is not aligned to ALIGN"
        );
        debug_assert_eq!(header.reserved_u26() & HEADER_COPIED_BIT, 0);

        let size = u32::try_from(layout.size()).unwrap();
        // Round up the allocation size to ALIGN so that the next bump-pointer
        // allocation is also aligned.
        let size = size
            .checked_next_multiple_of(ALIGN)
            .ok_or_else(|| crate::Trap::AllocationTooLarge)?;

        let mut index = self.allocate(size);
        if index.is_none() {
            if let Some(shared) = self.shared.as_ref().filter(|s| s.nursery() > 0 && size > LARGE) {
                index = shared.take_old(size);
                // Filling it runs no barriers.
                if let Some(at) = index
                    && !matches!(
                        InlineTraceInfo::decode(header.reserved_u26()),
                        InlineTraceInfo::Struct { gc_ref_bitmap: 0 }
                            | InlineTraceInfo::Array { elems_are_gc_refs: false }
                    )
                {
                    shared.mark(at, size);
                }
            } else if self.take_shared_chunk(size) {
                index = self.allocate(size);
            }
        }
        let gc_ref = match index {
            None => {
                // Multiply by two because we need capacity in both semi-spaces.
                let bytes_needed = (u64::from(size) + u64::from(ALIGN)).saturating_mul(2);
                return Ok(Err(bytes_needed));
            }
            Some(index) => {
                debug_assert_ne!(index, 0, "index 0 is reserved; bump_ptr should skip it");
                VMGcRef::from_heap_index(NonZeroU32::new(index).unwrap()).unwrap()
            }
        };

        // Assert that the newly-allocated memory is still filled with the
        // poison pattern.
        if cfg!(gc_zeal) {
            let start = usize::try_from(gc_ref.heap_index()?.get()).unwrap();
            let slice = &self.heap_slice()[start..][..layout.size()];
            gc_assert!(
                is_poisoned(slice),
                "newly allocated GC object at index {start} is not fully poisoned; \
                 freed memory was corrupted",
            );
        }

        let object_size = size;
        *self.index_mut(copying_ref(&gc_ref))? = VMCopyingHeader {
            header,
            object_size,
        };
        Ok(Ok(gc_ref))
    }

    fn alloc_uninit_struct_or_exn(
        &mut self,
        ty: VMSharedTypeIndex,
        layout: &GcStructLayout,
    ) -> Result<Result<VMGcRef, u64>> {
        let kind = if layout.is_exception {
            VMGcKind::ExnRef
        } else {
            VMGcKind::StructRef
        };
        let mut header = VMGcHeader::from_kind_and_index(kind, ty);
        header.set_reserved_u26(InlineTraceInfo::r#struct(layout).encode());
        let gc_ref = match self.alloc_raw(header, layout.layout())? {
            Err(n) => return Ok(Err(n)),
            Ok(gc_ref) => gc_ref,
        };

        Ok(Ok(gc_ref))
    }

    fn dealloc_uninit_struct_or_exn(&mut self, _gcref: VMGcRef) -> Result<()> {
        // The copying collector doesn't support individual deallocation; memory
        // is reclaimed during collection.
        Ok(())
    }

    fn alloc_uninit_array(
        &mut self,
        ty: VMSharedTypeIndex,
        length: u32,
        layout: &GcArrayLayout,
    ) -> Result<Result<VMArrayRef, u64>> {
        let mut header = VMGcHeader::from_kind_and_index(VMGcKind::ArrayRef, ty);
        header.set_reserved_u26(InlineTraceInfo::array(layout).encode());
        let layout = layout
            .layout(length)
            .ok_or_else(|| crate::Trap::AllocationTooLarge)?;

        let gc_ref = match self.alloc_raw(header, layout)? {
            Err(n) => return Ok(Err(n)),
            Ok(gc_ref) => gc_ref,
        };

        self.index_mut(gc_ref.as_typed_unchecked::<VMCopyingArrayHeader>())?
            .length = length;

        Ok(Ok(gc_ref.into_arrayref_unchecked()))
    }

    fn dealloc_uninit_array(&mut self, _arrayref: VMArrayRef) -> Result<()> {
        // The copying collector doesn't support individual deallocation; memory
        // is reclaimed during collection.
        Ok(())
    }

    fn array_len(&self, arrayref: &VMArrayRef) -> Result<u32> {
        debug_assert!(arrayref.as_gc_ref().is_typed::<VMCopyingArrayHeader>(self));
        Ok(self
            .index::<VMCopyingArrayHeader>(arrayref.as_gc_ref().as_typed_unchecked())?
            .length)
    }

    fn allocated_bytes(&self) -> usize {
        usize::try_from(self.bump_ptr() - self.active_space_start).unwrap()
    }

    fn allocatable_bytes(&self) -> usize {
        usize::try_from(self.active_space_end() - self.active_space_start).unwrap()
    }

    fn gc<'a, 'b>(
        &'a mut self,
        roots: GcRootsIter<'a>,
        trace_state: &'a mut GcStoreTraceState<'b>,
    ) -> Result<Box<dyn GarbageCollection + 'a>, OutOfMemory>
    where
        'b: 'a,
    {
        assert_eq!(self.no_gc_count, 0, "Cannot GC inside a no-GC scope!");
        Ok(try_new::<Box<CopyingCollection>>(CopyingCollection {
            roots: Some(roots),
            trace_state,
            heap: self,
            phase: CopyingCollectionPhase::ProcessRoots,
        })?)
    }

    unsafe fn vmctx_gc_heap_data(&self) -> NonNull<u8> {
        NonNull::from(&self.vmctx_data).cast::<u8>()
    }

    fn take_memory(&mut self) -> crate::vm::Memory {
        debug_assert!(self.is_attached());
        self.vmmemory.take();
        self.memory.take().unwrap()
    }

    fn needs_gc_before_next_growth(&self) -> bool {
        if self.shared.is_some() {
            return false;
        }
        // We need a GC before growth when the active space is the second half
        // of the GC heap, because we cannot safely extend the active space in
        // that configuration without making it larger than the idle space.
        self.idle_space_start < self.active_space_start
    }

    unsafe fn replace_memory(&mut self, memory: crate::vm::Memory, delta_bytes_grown: u64) {
        debug_assert!(self.memory.is_none());
        debug_assert!(!memory.is_shared_memory());
        self.vmmemory = Some(memory.vmmemory());
        self.memory = Some(memory);

        // If the heap was previously empty, reinitialize the semi-spaces from
        // scratch.
        if self.active_space_end() == 0 && self.idle_space_end == 0 {
            self.initialize_semi_spaces();
        } else {
            // Otherwise the memory was grown: try to resize the semi-spaces
            // accordingly.
            self.resize_semi_spaces();
        }

        // Poison the newly-grown region.
        if cfg!(gc_zeal) && delta_bytes_grown > 0 {
            let slice = self.heap_slice_mut();
            let len = slice.len();
            let delta_bytes_grown = usize::try_from(delta_bytes_grown).unwrap();
            slice[len - delta_bytes_grown..].fill(POISON);
        }
    }

    #[inline]
    fn vmmemory(&self) -> VMMemoryDefinition {
        debug_assert!(self.is_attached());
        debug_assert!(!self.memory.as_ref().unwrap().is_shared_memory());
        let vmmemory = self.vmmemory.as_ref().unwrap();
        VMMemoryDefinition {
            base: vmmemory.base,
            current_length: AtomicUsize::new(vmmemory.current_length()),
        }
    }
}

const OBJECTS_PER_INCREMENT: usize = 16_384;

struct CopyingCollection<'a, 'b> {
    roots: Option<GcRootsIter<'a>>,
    trace_state: &'a mut GcStoreTraceState<'b>,
    heap: &'a mut CopyingHeap,
    phase: CopyingCollectionPhase,
}

enum CopyingCollectionPhase {
    ProcessRoots,
    ProcessWorklist,
    SweepExternRefs,
    Done,
}

impl CopyingCollection<'_, '_> {
    /// Forward all GC roots from the idle space to the active space.
    fn process_roots(&mut self) -> Result<()> {
        log::trace!("Begin processing GC roots");
        let roots = self.roots.take().unwrap();
        for mut root in roots {
            let gc_ref = root.get()?;
            if gc_ref.is_i31() {
                continue;
            }
            let old_index = gc_ref.heap_index()?.get();
            // greent patch: a shared heap's roots come from several stores,
            // which may name one slot twice; it is forwarded already.
            if self.heap.shared.is_some() && self.heap.is_in_active_space(old_index) {
                continue;
            }
            debug_assert!(self.heap.is_in_idle_space(old_index));
            let new_ref = self.heap.forward(&gc_ref)?;
            root.set(new_ref);
        }
        log::trace!("End processing GC roots");
        Ok(())
    }

    /// Handle the `ProcessRoots` phase: flip semi-spaces, initialize the
    /// worklist, forward all roots, then transition to `ProcessWorklist`.
    fn begin_collection(&mut self) -> Result<GcProgress> {
        log::trace!("Begin copying collection: processing roots");

        assert!(self.heap.active_space_start <= self.heap.bump_ptr());
        assert!(self.heap.bump_ptr() <= self.heap.active_space_end());
        assert!(self.heap.idle_space_start <= self.heap.idle_space_end);
        assert!(
            self.heap.active_space_end() <= self.heap.idle_space_start
                || self.heap.idle_space_end <= self.heap.active_space_start
        );

        match self.heap.minor {
            Some(next) => self.heap.set_bump_ptr(next),
            None => self.heap.flip(),
        }
        self.heap.initialize_worklist();
        self.heap.live_waitqueues.clear();

        // greent patch: a shared heap's live objects are copied by several
        // threads once there are many of them.
        #[cfg(feature = "std")]
        if self.heap.shared.is_some() {
            let roots = self.roots.take().unwrap();
            parallel::collect(self.heap, roots, self.trace_state)?;
            self.phase = CopyingCollectionPhase::SweepExternRefs;
            return Ok(GcProgress::Continue);
        }

        self.process_roots()?;

        self.phase = CopyingCollectionPhase::ProcessWorklist;
        Ok(GcProgress::Continue)
    }

    /// Scan up to `OBJECTS_PER_INCREMENT` grey objects from the worklist.
    ///
    /// When the worklist is fully drained, transitions to `SweepExternRefs`.
    /// Always returns `GcProgress::Continue` so the caller yields after each
    /// increment regardless of whether the worklist still has items.
    fn process_worklist_increment(&mut self) -> Result<GcProgress> {
        log::trace!("Begin processing worklist increment");
        // Take ownership for the increment, but always put `trace_infos` back
        // even if `worklist_pop` or `scan` fails. Otherwise a mid-increment
        // error would permanently empty the heap's table and leave the GC in
        // an inconsistent state.
        let mut trace_infos = mem::take(&mut self.heap.trace_infos);
        let result = (|| {
            let mut count = 0;
            let has_more = loop {
                if count >= OBJECTS_PER_INCREMENT {
                    break true;
                }
                match self.heap.worklist_pop()? {
                    Some(gc_ref) => {
                        debug_assert!(self.heap.is_in_active_space(gc_ref.heap_index()?.get()));
                        self.heap
                            .scan(&gc_ref, &mut trace_infos, self.trace_state)?;
                        count += 1;
                    }
                    None => break false,
                }
            };
            if !has_more {
                self.phase = CopyingCollectionPhase::SweepExternRefs;
            }
            log::trace!("End processing worklist increment (has_more={has_more})");
            Ok(GcProgress::Continue)
        })();
        self.heap.trace_infos = trace_infos;
        result
    }

    /// Clean up dead externrefs by iterating the idle semi-space's externref
    /// linked list and deallocating host data for any that were not forwarded.
    fn sweep_extern_refs(&mut self) -> Result<()> {
        log::trace!("Begin sweeping `externref`s");

        let mut link = self.heap.idle_extern_ref_set_head.take();
        while let Some(externref) = link {
            let gc_ref = externref.as_gc_ref();
            debug_assert!(self.heap.is_in_idle_space(gc_ref.heap_index()?.get()));
            let header = self.heap.index(copying_ref(gc_ref))?;
            if !header.copied() {
                let typed: &TypedGcRef<VMCopyingExternRef> = gc_ref.as_typed_unchecked();
                match ExternRefHostDataId::from_raw(self.heap.index(typed)?.host_data) {
                    Some(id) => {
                        self.trace_state.host_data_table.dealloc(id)?;
                    }
                    None => {
                        bail_bug!("invalid `ExternRefHostDataId`");
                    }
                }
            }
            link = self
                .heap
                .index::<VMCopyingExternRef>(gc_ref.as_typed_unchecked())?
                .next_extern_ref
                .as_ref()
                .map(|e| e.unchecked_copy());
        }
        log::trace!("End sweeping `externref`s");
        Ok(())
    }

    /// Handle the `SweepExternRefs` phase: sweep dead externrefs, resize
    /// semi-spaces, and transition to `Done`.
    fn finish_collection(&mut self) -> Result<GcProgress> {
        log::trace!("Copying collection: sweeping externrefs");

        assert!(self.heap.active_space_start <= self.heap.bump_ptr());
        assert!(self.heap.bump_ptr() <= self.heap.active_space_end());
        assert!(self.heap.idle_space_start <= self.heap.idle_space_end);
        assert!(
            self.heap.active_space_end() <= self.heap.idle_space_start
                || self.heap.idle_space_end <= self.heap.active_space_start
        );

        self.sweep_extern_refs()?;
        // greent patch: give back the keys of the waitqueues not copied.
        let live = mem::take(&mut self.heap.live_waitqueues);
        if self.heap.minor.take().is_none() {
            self.heap.waitqueues.keep_only(live);
        }
        // greent patch: a shared heap's semi-spaces are fixed.
        if self.heap.shared.is_none() {
            self.heap.resize_semi_spaces();
        }

        debug_assert_eq!(
            self.heap.active_space_end() - self.heap.active_space_start,
            self.heap.idle_space_end - self.heap.idle_space_start,
            "the active and idle spaces should be the same size"
        );

        if cfg!(gc_zeal) {
            let idle_start = usize::try_from(self.heap.idle_space_start).unwrap();
            let idle_end = usize::try_from(self.heap.idle_space_end).unwrap();
            self.heap.heap_slice_mut()[idle_start..idle_end].fill(POISON);
        }

        log::trace!("End copying collection");
        self.phase = CopyingCollectionPhase::Done;
        Ok(GcProgress::Complete)
    }
}

impl GarbageCollection for CopyingCollection<'_, '_> {
    fn collect_increment(&mut self) -> Result<GcProgress> {
        match self.phase {
            CopyingCollectionPhase::ProcessRoots => self.begin_collection(),
            CopyingCollectionPhase::ProcessWorklist => self.process_worklist_increment(),
            CopyingCollectionPhase::SweepExternRefs => self.finish_collection(),
            CopyingCollectionPhase::Done => Ok(GcProgress::Complete),
        }
    }
}

impl Drop for CopyingCollection<'_, '_> {
    fn drop(&mut self) {
        // A collection is logically atomic with respect to the mutator: the
        // mutator must never run while the heap is in a half-collected
        // (half-flipped, half-forwarded) state. The collection only yields
        // between increments to cooperate with the async runtime and
        // `Future::poll`; it does not interleave with the mutator.
        //
        // However, the future driving an incremental collection can be dropped
        // before the collection completes (e.g. when a `call_async` future is
        // cancelled while a GC is in progress). If we did nothing here, the
        // store would be left with a half-collected GC heap and reusing it
        // (e.g. starting another `call_async`) would corrupt the GC heap. So,
        // to uphold the logical atomicity of collection, we finish any
        // in-progress collection here synchronously when dropped.
        match self.phase {
            CopyingCollectionPhase::ProcessWorklist | CopyingCollectionPhase::SweepExternRefs => {
                if let Err(e) = self.collect() {
                    log::error!("error finishing an interrupted copying collection: {e:?}");
                }
            }
            CopyingCollectionPhase::ProcessRoots | CopyingCollectionPhase::Done => {}
        }
    }
}

/// greent patch: copying a shared heap's live objects with several threads.
///
/// Each thread copies into blocks of the new semi-space it takes for itself
/// and scans what it copied from a stack of its own, sharing part of the stack
/// with threads that ran out of work. A thread claims an object by setting the
/// low bit of its size (sizes are multiples of `ALIGN`), copies it, writes the
/// forwarding reference and then sets the copied bit, which threads that lost
/// the claim wait for. A collection starts alone and only starts helpers once
/// it has scanned `alone()` objects without running out.
#[cfg(feature = "std")]
mod parallel {
    use super::*;
    use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
    use std::collections::HashMap;
    use std::sync::{Condvar, Mutex, OnceLock};

    /// Bytes of the new semi-space a thread takes at a time.
    const BLOCK: u32 = 64 * 1024;
    /// Objects scanned alone before helpers start: `GREENT_GC_ALONE` (tests
    /// set 0 to start helpers in every collection), else 4096.
    fn alone() -> usize {
        static N: OnceLock<usize> = OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("GREENT_GC_ALONE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4096)
        })
    }
    /// A thread with more objects than this to scan shares half with threads
    /// waiting for work (a linked list keeps only one at a time).
    const SHARE_ABOVE: usize = 1;
    const SIZE_CLAIMED: u32 = 1;
    const SIZE_OFFSET: u32 = wasmtime_environ::VM_GC_HEADER_SIZE;

    /// How many threads copy: `GREENT_GC_THREADS`, else the CPUs, at most 8.
    pub(super) fn threads() -> usize {
        static N: OnceLock<usize> = OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("GREENT_GC_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| {
                    std::thread::available_parallelism().map_or(1, |n| n.get().min(8))
                })
                .max(1)
        })
    }

    struct Heap {
        base: *mut u8,
        len: usize,
        from: core::ops::Range<u32>,
        to_end: u32,
        /// Where the next block of the new semi-space starts.
        bump: AtomicU32,
        /// The heap, if generational.
        generational: Option<Arc<super::super::SharedGcHeapInner>>,
        /// The end of the young part, 0 if there is none.
        nursery: u32,
        /// Only the young part is collected.
        minor: bool,
    }

    // SAFETY: threads only touch the heap as the protocol above describes:
    // a from-space object's size and header words atomically, its forwarding
    // slot by the thread that claimed it, and a new copy by the thread that
    // made it or the one it handed the copy to (through `Shared::pool`).
    unsafe impl Send for Heap {}
    unsafe impl Sync for Heap {}

    impl Heap {
        fn check(&self, at: u32, len: u32) -> Result<usize> {
            let start = usize::try_from(at)?;
            match start.checked_add(usize::try_from(len)?) {
                Some(end) if end <= self.len => Ok(start),
                _ => bail_bug!("corrupt gc heap"),
            }
        }

        fn word(&self, at: u32) -> Result<&AtomicU32> {
            let at = self.check(at, 4)?;
            if at % 4 != 0 {
                bail_bug!("unaligned gc heap word");
            }
            // SAFETY: in bounds and aligned; see `Heap`'s `Sync`.
            Ok(unsafe { AtomicU32::from_ptr(self.base.add(at).cast()) })
        }

        /// A word of an object this thread owns.
        fn read(&self, at: u32) -> Result<u32> {
            let at = self.check(at, 4)?;
            // SAFETY: in bounds; nobody else writes an owned object.
            Ok(unsafe { self.base.add(at).cast::<u32>().read_unaligned() })
        }

        fn write(&self, at: u32, val: u32) -> Result<()> {
            let at = self.check(at, 4)?;
            // SAFETY: as in `read`.
            unsafe { self.base.add(at).cast::<u32>().write_unaligned(val) };
            Ok(())
        }

        fn in_from(&self, index: u32) -> bool {
            index < self.nursery || (!self.minor && self.from.contains(&index))
        }

        /// The end of the part of the old space that `index` is in.
        fn from_end(&self, index: u32) -> u32 {
            if index < self.nursery {
                self.nursery
            } else {
                self.from.end
            }
        }

        /// Fill an unused part of the old generation with an object without
        /// references, so that a walk over the objects passes it.
        fn gap(&self, gap: core::ops::Range<u32>) -> Result<()> {
            if let Some(shared) = &self.generational
                && !gap.is_empty()
            {
                shared.fill(gap);
            }
            Ok(())
        }
    }

    /// Lets the threads use the collection's `TraceInfos` and trace state,
    /// one at a time.
    struct TraceCtx<'a, 'b> {
        infos: &'a mut TraceInfos,
        state: &'a GcStoreTraceState<'b>,
    }
    // SAFETY: only used under `Shared::trace`'s lock.
    unsafe impl Send for TraceCtx<'_, '_> {}

    struct Pool {
        stacks: Vec<Vec<u32>>,
        /// Threads that take part, and those of them without work.
        active: usize,
        idle: usize,
        done: bool,
    }

    /// Cards of the old part a thread looks at at a time.
    const CARDS: u32 = 4096;
    /// How often a thread without work looks for some before it sleeps.
    const IDLE_SPINS: u32 = 2000;
    /// Objects scanned before the stopped threads are called to help: fewer
    /// take less time than they need to come and go.
const CALL_AFTER: usize = 256;

    struct Shared<'a, 'b> {
        heap: Heap,
        pool: Mutex<Pool>,
        /// How many stacks `pool` has, and whether it is done (`usize::MAX`).
        offered: AtomicUsize,
        /// The next card to look at, and the end of them.
        card: AtomicU32,
        cards_end: u32,
        /// Where the objects of the old part ended before the collection.
        old_end: u32,
        /// What helpers copied.
        helped: Mutex<Vec<Result<Local>>>,
        more: Condvar,
        /// Threads waiting for work, read without the lock.
        hungry: AtomicU32,
        /// A thread failed: threads waiting for an object it claimed give up.
        failed: AtomicBool,
        trace: Mutex<TraceCtx<'a, 'b>>,
    }

    #[derive(Default)]
    struct Local {
        stack: Vec<u32>,
        block: core::ops::Range<u32>,
        externrefs: Vec<u32>,
        waitqueues: Vec<u32>,
        out_of_line: HashMap<u32, Vec<u32>>,
    }

    impl Local {
        fn alloc(&mut self, sh: &Shared, size: u32) -> Result<u32> {
            if self.block.end - self.block.start >= size {
                let at = self.block.start;
                self.block.start += size;
                return Ok(at);
            }
            // Big objects get room of their own; the block stays.
            let want = if size > BLOCK / 4 { size } else { BLOCK };
            let mut cur = sh.heap.bump.load(Ordering::Relaxed);
            loop {
                let room = sh.heap.to_end.saturating_sub(cur);
                let take = want.min(room);
                if take < size {
                    bail!("the GC heap has no room left to copy the live objects into");
                }
                match sh.heap.bump.compare_exchange_weak(
                    cur,
                    cur + take,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        if take > size {
                            let block = cur + size..cur + take;
                            sh.heap.gap(mem::replace(&mut self.block, block))?;
                        }
                        return Ok(cur);
                    }
                    Err(now) => cur = now,
                }
            }
        }

        /// The new location of the from-space object at `from`, copying it
        /// unless another thread has.
        fn forward(&mut self, sh: &Shared, from: u32) -> Result<u32> {
            let heap = &sh.heap;
            let header = heap.word(from)?;
            let fwd = from + FORWARDING_REF_OFFSET;
            if header.load(Ordering::Acquire) & HEADER_COPIED_BIT != 0 {
                return Ok(heap.word(fwd)?.load(Ordering::Relaxed));
            }
            let old = heap
                .word(from + SIZE_OFFSET)?
                .fetch_or(SIZE_CLAIMED, Ordering::AcqRel);
            if old & SIZE_CLAIMED != 0 {
                while header.load(Ordering::Acquire) & HEADER_COPIED_BIT == 0 {
                    if sh.failed.load(Ordering::Relaxed) {
                        bail!("another GC thread failed");
                    }
                    core::hint::spin_loop();
                }
                return Ok(heap.word(fwd)?.load(Ordering::Relaxed));
            }
            let size = old;
            if size < MIN_OBJECT_SIZE
                || size % ALIGN != 0
                || from.checked_add(size).is_none_or(|e| e > heap.from_end(from))
            {
                bail_bug!("corrupt object size in gc heap");
            }
            let to = self.alloc(sh, size)?;
            if let Some(shared) = &heap.generational {
                shared.note_object(to, size);
            }
            let (src, dst) = (heap.check(from, size)?, heap.check(to, size)?);
            // SAFETY: both in bounds and apart (from- and to-space). Only the
            // size word is written meanwhile (by losing claims, atomically),
            // so it is copied with an atomic load instead.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    heap.base.add(src),
                    heap.base.add(dst),
                    SIZE_OFFSET as usize,
                );
                let rest = SIZE_OFFSET as usize + 4;
                core::ptr::copy_nonoverlapping(
                    heap.base.add(src + rest),
                    heap.base.add(dst + rest),
                    size as usize - rest,
                );
            }
            heap.write(to + SIZE_OFFSET, size)?;
            heap.word(fwd)?.store(to, Ordering::Relaxed);
            header.fetch_or(HEADER_COPIED_BIT, Ordering::Release);

            let word = heap.read(to)?;
            match VMGcKind::from_high_bits_of_u32(word) {
                Some(kind) if kind.matches(VMGcKind::ExternRef) => self.externrefs.push(to),
                Some(VMGcKind::WaitqueueRef) => self.waitqueues.push(to),
                _ => {}
            }
            match InlineTraceInfo::decode(word & VMGcKind::UNUSED_MASK) {
                InlineTraceInfo::Struct { gc_ref_bitmap: 0 } => {}
                InlineTraceInfo::Array {
                    elems_are_gc_refs: false,
                } => {}
                _ => self.stack.push(to),
            }
            Ok(to)
        }

        fn field(&mut self, sh: &Shared, at: u32) -> Result<()> {
            let raw = sh.heap.read(at)?;
            let Some(child) = VMGcRef::from_raw_u32(raw) else {
                return Ok(());
            };
            if child.is_i31() {
                return Ok(());
            }
            if !sh.heap.in_from(raw) {
                if sh.heap.minor {
                    return Ok(());
                }
                bail_bug!("gc reference outside the old semi-space");
            }
            let to = self.forward(sh, raw)?;
            sh.heap.write(at, to)
        }

        fn scan(&mut self, sh: &Shared, obj: u32) -> Result<()> {
            self.scan_part(sh, obj, 0..u32::MAX)
        }

        /// Scan the fields of `obj` at addresses in `part`.
        fn scan_part(&mut self, sh: &Shared, obj: u32, part: core::ops::Range<u32>) -> Result<()> {
            let word = sh.heap.read(obj)?;
            let size = sh.heap.read(obj + SIZE_OFFSET)?;
            match InlineTraceInfo::decode(word & VMGcKind::UNUSED_MASK) {
                InlineTraceInfo::Struct { gc_ref_bitmap } => {
                    let mut remaining = gc_ref_bitmap;
                    while remaining != 0 {
                        let slot = remaining.trailing_zeros();
                        let at = obj + HEADER_SIZE + slot * 4;
                        if part.contains(&at) {
                            self.field(sh, at)?;
                        }
                        remaining &= remaining - 1;
                    }
                }
                InlineTraceInfo::Array { elems_are_gc_refs } => {
                    if elems_are_gc_refs {
                        let len = sh.heap.read(obj + ARRAY_LENGTH_OFFSET)?;
                        let end = match len
                            .checked_mul(4)
                            .and_then(|n| n.checked_add(GC_REF_ARRAY_ELEMS_OFFSET))
                        {
                            Some(end) if end <= size => end,
                            _ => bail_bug!("corrupt array length in gc heap"),
                        };
                        let mut at = GC_REF_ARRAY_ELEMS_OFFSET.max(part.start.saturating_sub(obj));
                        let end = end.min(part.end.saturating_sub(obj));
                        while at < end {
                            self.field(sh, obj + at)?;
                            at += 4;
                        }
                    }
                }
                InlineTraceInfo::OutOfLine => {
                    let ty_raw = sh.heap.read(obj + 4)?;
                    if !self.out_of_line.contains_key(&ty_raw) {
                        // SAFETY: this thread owns `obj`.
                        let header = unsafe {
                            &*sh.heap
                                .base
                                .add(sh.heap.check(obj, HEADER_SIZE)?)
                                .cast::<VMGcHeader>()
                        };
                        let Some(ty) = header.ty() else {
                            bail_bug!("out-of-line trace info but no type index");
                        };
                        let mut trace = sh.trace.lock().unwrap();
                        let TraceCtx { infos, state } = &mut *trace;
                        let offsets = match infos.trace_info(&ty, state)? {
                            TraceInfo::Struct { gc_ref_offsets } => gc_ref_offsets.to_vec(),
                            TraceInfo::Array { .. } => {
                                bail_bug!("arrays should always have inline trace info")
                            }
                        };
                        self.out_of_line.insert(ty_raw, offsets);
                    }
                    let offsets = mem::take(self.out_of_line.get_mut(&ty_raw).unwrap());
                    let result = offsets
                        .iter()
                        .filter(|&&off| part.contains(&(obj + off)))
                        .try_for_each(|&off| self.field(sh, obj + off));
                    *self.out_of_line.get_mut(&ty_raw).unwrap() = offsets;
                    result?;
                }
            }
            Ok(())
        }

        /// Looks at the marked cards that no other thread has taken.
        fn take_cards(&mut self, sh: &Shared) -> Result<()> {
            while sh.card.load(Ordering::Relaxed) < sh.cards_end {
                let card = sh.card.fetch_add(CARDS, Ordering::Relaxed);
                if card >= sh.cards_end {
                    break;
                }
                self.scan_cards(sh, card, (card + CARDS).min(sh.cards_end))?;
                self.offer(sh);
            }
            Ok(())
        }

        /// Gives half of the objects to scan to a thread without any.
        fn offer(&mut self, sh: &Shared) {
            if self.stack.len() > SHARE_ABOVE && sh.hungry.load(Ordering::Relaxed) > 0 {
                let half = self.stack.split_off(self.stack.len() / 2);
                let mut pool = sh.pool.lock().unwrap();
                pool.stacks.push(half);
                sh.offered.store(pool.stacks.len(), Ordering::Relaxed);
                drop(pool);
                sh.more.notify_one();
            }
        }

        /// Forward the young objects that the marked ones of the cards
        /// `card..last` of the old part refer to, and clear the marks.
        fn scan_cards(&mut self, sh: &Shared, mut card: u32, last: u32) -> Result<()> {
            let end = sh.old_end;
            let shared = sh.heap.generational.as_ref().unwrap();
            let cards = shared.cards();
            while card < last {
                // SAFETY: the cards are in the table, whose size is a multiple
                // of 8, and nobody else writes this thread's cards.
                let marked = unsafe {
                    if card % 8 == 0 && cards.add(card as usize).cast::<u64>().read() == 0 {
                        card += 8;
                        continue;
                    }
                    cards.add(card as usize).replace(0) != 0
                };
                if marked {
                    let part = card << CARD_SHIFT..((card + 1) << CARD_SHIFT).min(end);
                    let mut obj = shared.object_at(card).load(Ordering::Relaxed);
                    if obj > part.start {
                        bail_bug!("corrupt object starts in gc heap");
                    }
                    while obj < part.end {
                        self.scan_part(sh, obj, part.clone())?;
                        let size = sh.heap.read(obj + SIZE_OFFSET)?;
                        if size == 0 || size % ALIGN != 0 {
                            bail_bug!("corrupt object size in gc heap");
                        }
                        // Until now it may be only the chunk's first object.
                        // Once for each object: a large array may have many
                        // marked cards.
                        let last = (obj + size).div_ceil(1 << CARD_SHIFT) - 1;
                        if last << CARD_SHIFT >= obj
                            && shared.object_at(last).load(Ordering::Relaxed) != obj
                        {
                            shared.note_object(obj, size);
                        }
                        obj += size;
                    }
                }
                card += 1;
            }
            Ok(())
        }

        /// Scans at most `most` objects of this thread's stack.
        #[inline(never)]
        fn drain(&mut self, sh: &Shared, most: usize) -> Result<()> {
            let mut left = most;
            while left > 0
                && let Some(obj) = self.stack.pop()
            {
                self.scan(sh, obj)?;
                self.offer(sh);
                left -= 1;
            }
            Ok(())
        }

        /// Scans until there is no work left anywhere.
        fn work(&mut self, sh: &Shared) -> Result<()> {
            loop {
                self.drain(sh, usize::MAX)?;
                let mut pool = sh.pool.lock().unwrap();
                loop {
                    if let Some(stack) = pool.stacks.pop() {
                        sh.offered.store(pool.stacks.len(), Ordering::Relaxed);
                        self.stack = stack;
                        break;
                    }
                    if pool.done {
                        return Ok(());
                    }
                    pool.idle += 1;
                    if pool.idle == pool.active {
                        pool.done = true;
                        sh.offered.store(usize::MAX, Ordering::Relaxed);
                        sh.more.notify_all();
                        return Ok(());
                    }
                    sh.hungry.fetch_add(1, Ordering::Relaxed);
                    drop(pool);
                    let mut spins = 0;
                    while spins < IDLE_SPINS && sh.offered.load(Ordering::Relaxed) == 0 {
                        core::hint::spin_loop();
                        spins += 1;
                    }
                    pool = sh.pool.lock().unwrap();
                    if pool.stacks.is_empty() && !pool.done {
                        pool = sh.more.wait(pool).unwrap();
                    }
                    sh.hungry.fetch_sub(1, Ordering::Relaxed);
                    pool.idle -= 1;
                }
            }
        }

        /// Stops all threads after an error, so the others return.
        fn fail(sh: &Shared) {
            sh.failed.store(true, Ordering::Relaxed);
            let mut pool = sh.pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.done = true;
            sh.offered.store(usize::MAX, Ordering::Relaxed);
            drop(pool);
            sh.more.notify_all();
        }

        /// A thread besides the collecting one: takes part until all is done.
        fn join(sh: &Shared) {
            {
                let mut pool = sh.pool.lock().unwrap();
                if pool.done {
                    return;
                }
                pool.active += 1;
            }
            let _guard = FailOnPanic(sh);
            let mut local = Local::default();
            let r = local.take_cards(sh).and_then(|()| local.work(sh));
            if r.is_err() {
                Local::fail(sh);
            }
            sh.helped.lock().unwrap().push(r.map(|()| local));
        }
    }

    /// Fails the collection if a thread panics, so the others do not wait
    /// for it.
    struct FailOnPanic<'s, 'a, 'b>(&'s Shared<'a, 'b>);

    impl Drop for FailOnPanic<'_, '_, '_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                Local::fail(self.0);
            }
        }
    }

    pub(super) fn collect(
        heap: &mut CopyingHeap,
        roots: GcRootsIter<'_>,
        trace_state: &mut GcStoreTraceState<'_>,
    ) -> Result<()> {
        let mut infos = mem::take(&mut heap.trace_infos);
        let result = collect_(heap, roots, &mut infos, trace_state);
        heap.trace_infos = infos;
        result
    }

    fn collect_(
        heap: &mut CopyingHeap,
        roots: GcRootsIter<'_>,
        infos: &mut TraceInfos,
        trace_state: &mut GcStoreTraceState<'_>,
    ) -> Result<()> {
        let minor = heap.minor.is_some();
        let from = if minor {
            heap.active_space_start..heap.active_space_end()
        } else {
            heap.idle_space_start..heap.idle_space_end
        };
        let generational = heap.shared.clone().filter(|s| s.nursery() > 0);
        let start = heap.bump_ptr();
        let to_end = heap.active_space_end();
        let to_start = heap.active_space_start;
        let threads = threads();
        // Threads take whole words of cards.
        let first_card = (from.start >> CARD_SHIFT) & !7;
        let helpers = heap.shared.as_ref().map(|s| s.helpers.clone());
        let slice = heap.heap_slice_mut();
        let sh = Shared {
            heap: Heap {
                base: slice.as_mut_ptr(),
                len: slice.len(),
                from,
                to_end,
                bump: AtomicU32::new(start),
                nursery: generational.as_ref().map_or(0, |s| s.nursery()),
                generational,
                minor,
            },
            pool: Mutex::new(Pool {
                stacks: Vec::new(),
                active: 1,
                idle: 0,
                done: false,
            }),
            offered: AtomicUsize::new(0),
            card: AtomicU32::new(if minor { first_card } else { 0 }),
            cards_end: if minor { start.div_ceil(1 << CARD_SHIFT) } else { 0 },
            old_end: start,
            helped: Mutex::new(Vec::new()),
            more: Condvar::new(),
            hungry: AtomicU32::new(0),
            failed: AtomicBool::new(false),
            trace: Mutex::new(TraceCtx {
                infos,
                state: trace_state,
            }),
        };
        let mut main = Local::default();
        for mut root in roots {
            let gc_ref = root.get()?;
            if gc_ref.is_i31() {
                continue;
            }
            let index = gc_ref.heap_index()?.get();
            // A shared heap's roots come from several stores, which may name
            // one slot twice; it is forwarded already.
            if (to_start..to_end).contains(&index) {
                continue;
            }
            if !sh.heap.in_from(index) {
                bail_bug!("gc root outside the old semi-space");
            }
            let to = main.forward(&sh, index)?;
            root.set(VMGcRef::from_raw_u32(to).unwrap());
        }
        if !minor && let Some(shared) = &sh.heap.generational {
            shared.clear_cards();
            // `reset_bump_ptr` may skip the first bytes of the space.
            sh.heap.gap(to_start..start)?;
        }
        if sh.cards_end.saturating_sub(first_card) <= CARDS {
            main.take_cards(&sh)?;
        }
        let call_after = CALL_AFTER.min(alone());
        main.drain(&sh, call_after)?;
        let few = main.stack.is_empty() && sh.card.load(Ordering::Relaxed) >= sh.cards_end;
        // Runs with the threads that were stopped for the collection, if they
        // come; starts others if there are none and much is left.
        let collecting = || {
            let guard = FailOnPanic(&sh);
            let mut r = main.take_cards(&sh);
            r = r.and_then(|()| main.drain(&sh, alone().saturating_sub(call_after)));
            let more = match main.stack.is_empty() {
                false if r.is_ok() && !(minor && sh.pool.lock().unwrap().active > 1) => {
                    threads.saturating_sub(sh.pool.lock().unwrap().active)
                }
                _ => 0,
            };
            std::thread::scope(|scope| {
                for _ in 0..more {
                    scope.spawn(|| Local::join(&sh));
                }
                let guard = FailOnPanic(&sh);
                r = mem::replace(&mut r, Ok(())).and_then(|()| main.work(&sh));
                if r.is_err() {
                    Local::fail(&sh);
                }
                drop(guard);
            });
            drop(guard);
            r.map(|()| main)
        };
        let main = match &helpers {
            Some(helpers) if !few => helpers.during(&|| Local::join(&sh), collecting),
            _ => collecting(),
        };
        let helped = mem::take(&mut *sh.helped.lock().unwrap());
        if helped.len() + 1 != sh.pool.lock().unwrap().active {
            bail!("a GC helper panicked");
        }
        let mut locals = Vec::with_capacity(helped.len() + 1);
        for r in [main].into_iter().chain(helped) {
            locals.push(r?);
        }
        for local in &mut locals {
            let block = mem::take(&mut local.block);
            // Give the end of the last block back.
            if block.end == sh.heap.bump.load(Ordering::Relaxed) && !block.is_empty() {
                sh.heap.bump.store(block.start, Ordering::Relaxed);
            } else {
                sh.heap.gap(block)?;
            }
        }
        let end = sh.heap.bump.load(Ordering::Relaxed);
        drop(sh);
        heap.set_bump_ptr(end);
        for local in &locals {
            for &to in &local.externrefs {
                let to_ref = VMGcRef::from_raw_u32(to).unwrap();
                let old_head = heap.active_extern_ref_set_head.take();
                heap.index_mut::<VMCopyingExternRef>(to_ref.as_typed_unchecked())?
                    .next_extern_ref = old_head;
                heap.active_extern_ref_set_head = Some(to_ref.into_externref_unchecked());
            }
            for &to in &local.waitqueues {
                let to_ref = VMGcRef::from_raw_u32(to).unwrap();
                let key = heap
                    .index::<VMCopyingWaitqueue>(to_ref.as_typed_unchecked())?
                    .key;
                heap.live_waitqueues.push(key);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vm_copying_header_size_align() {
        assert_eq!(
            wasmtime_environ::copying::HEADER_SIZE as usize,
            core::mem::size_of::<VMCopyingHeader>(),
        );
        // The struct's natural alignment must not exceed ALIGN, which is
        // enforced by the bump allocator.
        assert!(
            core::mem::align_of::<VMCopyingHeader>() <= wasmtime_environ::copying::ALIGN as usize,
        );
    }

    #[test]
    fn vm_copying_array_header_length_offset() {
        assert_eq!(
            wasmtime_environ::copying::ARRAY_LENGTH_OFFSET,
            u32::try_from(core::mem::offset_of!(VMCopyingArrayHeader, length)).unwrap(),
        );
    }

    #[test]
    fn vm_copying_header_object_size_offset() {
        assert_eq!(
            // object_size comes right after the VMGcHeader
            wasmtime_environ::VM_GC_HEADER_SIZE,
            u32::try_from(core::mem::offset_of!(VMCopyingHeader, object_size)).unwrap(),
        );
    }

    #[test]
    fn vm_copying_forwarding_ref_offset() {
        assert_eq!(
            wasmtime_environ::copying::FORWARDING_REF_OFFSET as usize,
            core::mem::offset_of!(VMCopyingHeaderAndForwardingRef, forwarding_ref),
        );
    }

    #[test]
    fn vm_copying_header_and_forwarding_ref_size() {
        // The forwarding ref data (at FORWARDING_REF_OFFSET) plus its size
        // must fit within MIN_OBJECT_SIZE, so every object has room for
        // the forwarding pointer during collection.
        assert!(
            wasmtime_environ::copying::FORWARDING_REF_OFFSET as usize
                + core::mem::size_of::<Option<VMGcRef>>()
                <= wasmtime_environ::copying::MIN_OBJECT_SIZE as usize,
        );
    }

    #[test]
    fn semi_space_split_stays_aligned() {
        fn check(len: usize) {
            let capacity = round_down_heap_capacity(len);
            assert_eq!(
                capacity % (2 * ALIGN),
                0,
                "capacity {capacity:#x} for len {len:#x} is not a multiple of 2*ALIGN",
            );
            assert_eq!(
                (capacity / 2) % ALIGN,
                0,
                "halfway {:#x} for len {len:#x} is not a multiple of ALIGN",
                capacity / 2,
            );
        }

        for len in [
            0usize,
            usize::try_from(ALIGN).unwrap(),
            usize::try_from(2 * ALIGN).unwrap(),
            4096,
            1 << 16,
            // Largest page-aligned value below 2^32.
            0xffff_0000,
            usize::try_from(u32::MAX).unwrap(),
        ] {
            check(len);
        }

        #[cfg(target_pointer_width = "64")]
        for len in [1usize << 32, 3usize << 32] {
            check(len);
        }
    }
}
