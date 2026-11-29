//! greent patch: one copying-collector GC heap shared by several stores, so
//! that GC objects can pass between threads (shared-everything-threads).
//!
//! Each store bump-allocates in a chunk it takes from the shared heap, so
//! compiled code allocates as for a heap of its own. The heap never moves
//! or grows, and is not collected while shared.

use crate::prelude::*;
use crate::LinearMemory;
use crate::runtime::vm::{FuncRefTable, Mmap, mmap::AlignedLength};
use crate::sync::Mutex;
use alloc::sync::Arc;
use core::ops::Range;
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
    /// The start of the part no store has taken yet.
    next: AtomicU64,
    /// GC objects hold function references as ids in this table, which every
    /// store must resolve the same way.
    pub(crate) func_refs: Arc<Mutex<FuncRefTable>>,
}

impl SharedGcHeapInner {
    /// Map `size` bytes (rounded up to pages, at most 4 GiB) for the heap.
    pub fn new(size: usize) -> Result<Arc<Self>> {
        let mmap = Mmap::with_at_least(size)?;
        let len = u64::try_from(mmap.len())?.min(MAX_LEN);
        Ok(Arc::new(Self {
            mmap,
            len,
            next: AtomicU64::new(ALIGN.into()),
            func_refs: Default::default(),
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
        loop {
            let left = self.len.saturating_sub(start);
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

    /// The memory a store attaches as its GC heap's storage: the shared bytes,
    /// which it cannot grow.
    pub fn view(self: &Arc<Self>) -> Box<dyn LinearMemory> {
        Box::new(SharedGcHeapView(self.clone()))
    }
}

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
