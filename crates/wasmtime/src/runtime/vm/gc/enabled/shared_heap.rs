//! greent patch: one copying-collector GC heap shared by several stores, so
//! that GC objects can pass between threads (shared-everything-threads).
//!
//! Each store bump-allocates in a chunk it takes from the shared heap, so
//! compiled code allocates as for a heap of its own. The heap never moves or
//! grows. It is split in two semi-spaces; chunks come from the active one.
//! With a stop-the-world hook (`set_stop_the_world`), a full active space is
//! collected by copying every store's live objects into the other one while
//! the embedder keeps every other store's wasm stopped.

use crate::prelude::*;
use crate::LinearMemory;
use crate::runtime::vm::{FuncRefTable, Mmap, mmap::AlignedLength};
use crate::sync::Mutex;
use alloc::sync::Arc;
use core::ops::Range;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU64, Ordering};
use wasmtime_environ::copying::ALIGN;

/// Bytes a store takes from the shared heap at a time to bump-allocate in.
const CHUNK: u32 = 64 << 10;

/// GC heap indices are `u32`s, and index 0 is null.
const MAX_LEN: u64 = (u32::MAX & !(ALIGN - 1)) as u64;

/// The storage, allocation finger and function-reference table that every
/// store attached to one shared GC heap uses.
pub struct SharedGcHeapInner {
    mmap: Mmap<AlignedLength>,
    len: u64,
    /// The start of the part of the active semi-space no store has taken yet.
    next: AtomicU64,
    /// The end of the active semi-space.
    end: AtomicU64,
    /// The stores allocating in this heap, whose roots a collection traces.
    pub(crate) stores: Mutex<Vec<crate::vm::SendSyncPtr<crate::store::StoreOpaque>>>,
    /// Runs a collection with every other store's wasm stopped.
    stop_the_world: Mutex<Option<Arc<StopTheWorld>>>,
    /// Completed collections.
    collections: AtomicU64,
    /// GC objects hold function references as ids in this table, which every
    /// store must resolve the same way.
    pub(crate) func_refs: Arc<Mutex<FuncRefTable>>,
    /// The keys of the waitqueues in this heap.
    pub(crate) waitqueues: Arc<super::WaitqueueKeys>,
}

impl SharedGcHeapInner {
    /// Map `size` bytes (rounded up to pages, at most 4 GiB) for the heap.
    pub fn new(size: usize) -> Result<Arc<Self>> {
        let mmap = Mmap::with_at_least(size)?;
        // Two equal semi-spaces, as the copying collector lays out a heap of
        // its own (`round_down_heap_capacity`).
        let len = u64::try_from(mmap.len())?.min(MAX_LEN) & !(2 * u64::from(ALIGN) - 1);
        Ok(Arc::new(Self {
            mmap,
            len,
            next: AtomicU64::new(ALIGN.into()),
            end: AtomicU64::new(len / 2),
            stores: Default::default(),
            stop_the_world: Default::default(),
            collections: AtomicU64::new(0),
            func_refs: Default::default(),
            waitqueues: Default::default(),
        }))
    }

    /// The heap's size in bytes.
    pub fn len(&self) -> usize {
        usize::try_from(self.len).unwrap()
    }

    /// Take a chunk of at least `size` bytes (a multiple of `ALIGN`) for a
    /// store to bump-allocate in, or `None` when the heap is full.
    pub fn take_chunk(&self, size: u32) -> Option<Range<u32>> {
        debug_assert!(size.is_multiple_of(ALIGN));
        let want = u64::from(size.max(CHUNK));
        let mut start = self.next.load(Ordering::Relaxed);
        // Moves only in a collection, while no store allocates.
        let end_of_space = self.end.load(Ordering::Relaxed);
        loop {
            let left = end_of_space.saturating_sub(start);
            if left < u64::from(size) {
                return None;
            }
            let end = start + want.min(left);
            match self
                .next
                .compare_exchange_weak(start, end, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => {
                    return Some(u32::try_from(start).unwrap()..u32::try_from(end).unwrap());
                }
                Err(now) => start = now,
            }
        }
    }

    /// The two semi-spaces, the active one first.
    pub(crate) fn spaces(&self) -> (Range<u32>, Range<u32>) {
        let half = u32::try_from(self.len / 2).unwrap();
        let lower = 0..half;
        let upper = half..u32::try_from(self.len).unwrap();
        if self.end.load(Ordering::Relaxed) == u64::from(half) {
            (lower, upper)
        } else {
            (upper, lower)
        }
    }

    /// After a collection: chunks now come from `active`, past what the
    /// collection copied into it (`next`).
    pub(crate) fn activate(&self, active: Range<u32>, next: u32) {
        self.next.store(next.into(), Ordering::Relaxed);
        self.end.store(active.end.into(), Ordering::Relaxed);
        self.collections.fetch_add(1, Ordering::Relaxed);
    }

    /// Completed collections.
    pub fn collections(&self) -> u64 {
        self.collections.load(Ordering::Relaxed)
    }

    /// Set what runs a collection: it must stop every other store's wasm at a
    /// safepoint, call its argument, and let them go on.
    pub fn set_stop_the_world(&self, f: Arc<StopTheWorld>) {
        *self.stop_the_world.lock() = Some(f);
    }

    pub(crate) fn stop_the_world(&self) -> Option<Arc<StopTheWorld>> {
        self.stop_the_world.lock().clone()
    }

    pub(crate) fn register(&self, store: NonNull<crate::store::StoreOpaque>) {
        self.stores.lock().push(crate::vm::SendSyncPtr::new(store));
    }

    pub(crate) fn unregister(&self, store: NonNull<crate::store::StoreOpaque>) {
        let mut stores = self.stores.lock();
        if let Some(i) = stores.iter().position(|s| s.as_non_null() == store) {
            stores.swap_remove(i);
        }
    }

    /// The memory a store attaches as its GC heap's storage: the shared bytes,
    /// which it cannot grow.
    pub fn view(self: &Arc<Self>) -> Box<dyn LinearMemory> {
        Box::new(SharedGcHeapView(self.clone()))
    }
}

/// The embedder's stop-the-world for a shared heap: given a collection, runs it
/// while no other store attached to the heap runs wasm, then returns. Every
/// stopped store must be at a safepoint: outside wasm, or in a call out of wasm
/// (a host function or libcall, including an epoch callback), never stopped by
/// a signal in a wasm function body, which has no stack map.
pub type StopTheWorld = dyn Fn(&mut dyn FnMut()) + Send + Sync;

struct SharedGcHeapView(Arc<SharedGcHeapInner>);

// SAFETY: the bytes stay mapped, at the same address and size, as long as the
// view keeps the heap alive.
unsafe impl LinearMemory for SharedGcHeapView {
    fn byte_size(&self) -> usize {
        self.0.len()
    }

    fn byte_capacity(&self) -> usize {
        self.0.len()
    }

    fn grow_to(&mut self, _new_size: usize) -> Result<()> {
        bail!("a shared GC heap cannot grow")
    }

    fn as_ptr(&self) -> *mut u8 {
        self.0.mmap.as_mut_ptr()
    }
}
