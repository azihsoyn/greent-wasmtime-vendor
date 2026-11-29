//! greent patch: one copying-collector GC heap shared by several stores, so
//! that GC objects can pass between threads (shared-everything-threads).
//!
//! Each store bump-allocates in a chunk it takes from the shared heap, so
//! compiled code allocates as for a heap of its own. The heap never moves or
//! grows. It is split in two semi-spaces; chunks come from the active one.
//! With a stop-the-world hook (`set_stop_the_world`), a full active space is
//! collected by copying every store's live objects into the other one while
//! the embedder keeps every other store's wasm stopped.
//!
//! A generational heap (`Tunables::generational_gc`) has a young part before
//! the semi-spaces, which then are the old part. Chunks come from the young
//! part; when it is full, usually only its live objects are copied, to the end
//! of the active semi-space. What refers to them from the old part is found
//! through the card table: compiled code and the host mark the cards they
//! store references in. Large objects are allocated in the old part.
//!
//! A heap for one store (`one_store`) is the same without a stop-the-world.
//! It may be far larger than the program needs, so it is also collected as a
//! whole once its old part has grown to several times what was live.

use crate::prelude::*;
use super::copying::LARGE;
use crate::LinearMemory;
use crate::runtime::vm::{FuncRefTable, Mmap, mmap::AlignedLength};
use crate::sync::Mutex;
use alloc::sync::Arc;
use core::ops::Range;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU8, AtomicU16, AtomicU64, AtomicUsize, Ordering};
use wasmtime_environ::copying::{ALIGN, CARD_SHIFT, CARD_TABLE_SIZE, InlineTraceInfo, YOUNG_MAX};
use wasmtime_environ::{VM_GC_HEADER_SIZE as SIZE_OFFSET, VMGcKind};

/// Bytes a store takes from the shared heap at a time to bump-allocate in.
const CHUNK: u32 = 64 << 10;
/// How much of the end of the young part is given out in pieces of
/// `TAIL_PIECE`, if it is at least `TAIL_IF` long.
const TAIL: u64 = 256 << 10;
const TAIL_PIECE: u32 = 8 << 10;
const TAIL_IF: u64 = 2 << 20;

/// Which OS thread last had each chunk of the young part. A thread gets its own
/// again after a collection, as they may still be in its CPU's caches: taking
/// them from another CPU's costs a third more time on Neoverse N2.
struct YoungChunks {
    /// The thread that had the chunk last, 0 for none.
    owner: [AtomicU8; Self::MAX],
    /// Whether the chunk is taken since the last collection.
    taken: [AtomicU8; Self::MAX],
    /// For each thread, the start of the chunks that may still have one it owns.
    own: [AtomicU16; 256],
    /// No chunk from this one on is left.
    end: AtomicUsize,
}

impl YoungChunks {
    const MAX: usize = (YOUNG_MAX / CHUNK) as usize;

    fn new() -> Self {
        YoungChunks {
            owner: [const { AtomicU8::new(0) }; Self::MAX],
            taken: [const { AtomicU8::new(0) }; Self::MAX],
            own: [const { AtomicU16::new(0) }; 256],
            end: AtomicUsize::new(Self::MAX),
        }
    }

    /// This OS thread's number; threads far apart may share one.
    fn thread() -> u8 {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        std::thread_local! {
            static THREAD: u8 = (NEXT.fetch_add(1, Ordering::Relaxed) % 255 + 1) as u8;
        }
        THREAD.with(|t| *t)
    }

    fn claim(&self, chunk: usize, thread: u8) -> bool {
        if self.taken[chunk].load(Ordering::Relaxed) != 0
            || self.taken[chunk].swap(1, Ordering::Relaxed) != 0
        {
            return false;
        }
        self.owner[chunk].store(thread, Ordering::Relaxed);
        true
    }

    /// One of the first `n` chunks: this thread's first, else the last one left.
    fn take(&self, n: usize) -> Option<usize> {
        let thread = Self::thread();
        let own = &self.own[usize::from(thread)];
        for at in usize::from(own.load(Ordering::Relaxed))..n {
            if self.owner[at].load(Ordering::Relaxed) == thread && self.claim(at, thread) {
                own.store(at as u16 + 1, Ordering::Relaxed);
                return Some(at);
            }
        }
        own.store(Self::MAX as u16, Ordering::Relaxed);
        for at in (0..self.end.load(Ordering::Relaxed).min(n)).rev() {
            if self.claim(at, thread) {
                self.end.fetch_min(at, Ordering::Relaxed);
                return Some(at);
            }
        }
        None
    }

    /// After a collection, with every other thread stopped.
    fn reset(&self) {
        self.taken.iter().for_each(|t| t.store(0, Ordering::Relaxed));
        self.own.iter().for_each(|o| o.store(0, Ordering::Relaxed));
        self.end.store(Self::MAX, Ordering::Relaxed);
    }
}

/// Lets threads that a collection of a shared GC heap has stopped take part in
/// it.
#[derive(Default)]
pub struct GcHelpers {
    /// The collection to help with, on the collecting thread's stack.
    job: core::sync::atomic::AtomicPtr<GcJob<'static>>,
    /// Threads that may be using `job`.
    inside: core::sync::atomic::AtomicUsize,
}

pub(super) struct GcJob<'a>(pub(super) &'a (dyn Fn() + Sync));

impl GcHelpers {
    /// Works on the collection in progress until there is nothing left to do.
    /// False if there is none to help with (now).
    pub fn help(&self) -> bool {
        struct Inside<'a>(&'a GcHelpers);
        impl Drop for Inside<'_> {
            fn drop(&mut self) {
                self.0.inside.fetch_sub(1, Ordering::SeqCst);
            }
        }
        if self.job.load(Ordering::Relaxed).is_null() {
            return false;
        }
        self.inside.fetch_add(1, Ordering::SeqCst);
        let _inside = Inside(self);
        let job = self.job.load(Ordering::SeqCst);
        if job.is_null() {
            return false;
        }
        // SAFETY: `during` takes the job back and then waits for `inside` to
        // be 0 before the job goes away.
        unsafe { ((*job).0)() };
        true
    }

    /// Runs `f` while other threads may run `job`.
    pub(super) fn during<R>(&self, job: &(dyn Fn() + Sync), f: impl FnOnce() -> R) -> R {
        struct TakeBack<'a>(&'a GcHelpers);
        impl Drop for TakeBack<'_> {
            fn drop(&mut self) {
                self.0.job.store(core::ptr::null_mut(), Ordering::SeqCst);
                while self.0.inside.load(Ordering::SeqCst) != 0 {
                    core::hint::spin_loop();
                }
            }
        }
        let job = GcJob(job);
        let _take_back = TakeBack(self);
        self.job.store((&raw const job).cast_mut().cast(), Ordering::SeqCst);
        f()
    }
}

/// The least of the young part to use, for each store of up to 8.
const YOUNG_MIN: u64 = 8 << 20;

/// How much of the young part to use at first.
const PROBE: u64 = 4 << 20;

/// The same after a time without it. The collection then walks most of the
/// chunk of each marked card, so few should be marked until then.
const RETRY: u64 = 1 << 20;

/// Half of what to allocate in the old part after too much of the young one
/// survived. It doubles each time in a row that happens.
const DIRECT: u64 = 32 << 20;

/// `GREENT_GC_YOUNG`: how many bytes of the young part to use, whatever
/// survives. Tests set little, so that there are many collections.
fn young_fixed() -> Option<u64> {
    static N: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let n: u64 = std::env::var("GREENT_GC_YOUNG").ok()?.parse().ok()?;
        Some(n.clamp(CHUNK.into(), YOUNG_MAX.into()) & !u64::from(ALIGN - 1))
    })
}

/// A heap for one store is collected as a whole when its old part reaches
/// this, or `FULL_FACTOR` times what the last such collection left.
const FULL_MIN: u64 = 128 << 20;
const FULL_FACTOR: u64 = 4;

/// `FULL_MIN`, or less with little of the young part in use (tests).
fn full_min() -> u64 {
    young_fixed().map_or(FULL_MIN, |young| (young * 8).min(FULL_MIN))
}

/// With less free in the old part, every collection is one of the whole heap,
/// so allocate as much as there is before the next.
const NEARLY_FULL: u64 = 24 << 20;

/// Room in the old part that collecting threads may leave unused.
const SLACK: u64 = 2 << 20;

/// GC heap indices are `u32`s, and index 0 is null. The end of the heap's last
/// card is one too.
const MAX_LEN: u64 = (u32::MAX - (1 << CARD_SHIFT) + 1) as u64;

/// The storage, allocation finger and function-reference table that every
/// store attached to one shared GC heap uses.
pub struct SharedGcHeapInner {
    mmap: Mmap<AlignedLength>,
    /// Where the heap starts in `mmap`. A generational heap's tables are
    /// before it: for each card, the start of the object that covers the
    /// card's first byte, then the cards.
    start: usize,
    len: u64,
    /// The start of the part of the active semi-space no store has taken yet.
    next: AtomicU64,
    /// The end of the active semi-space.
    end: AtomicU64,
    /// The stores allocating in this heap, whose roots a collection traces.
    pub(crate) stores: Mutex<Vec<crate::vm::SendSyncPtr<crate::store::StoreOpaque>>>,
    /// Runs a collection with every other store's wasm stopped.
    stop_the_world: Mutex<Option<Arc<dyn crate::StopTheWorld>>>,
    /// Completed collections.
    collections: AtomicU64,
    /// The bytes below this are the young part, 0 if not generational. The
    /// semi-spaces, which are the old part, follow it.
    nursery: u64,
    /// How many bytes of the young part stores have taken.
    young_used: AtomicU64,
    /// Its chunks.
    chunks: YoungChunks,
    /// How much of its end, which is given out in pieces, stores have taken.
    tail: AtomicU64,
    /// Where stopped threads find a collection to help with.
    pub(crate) helpers: Arc<GcHelpers>,
    /// The end of what may be used of the young part.
    young_end: AtomicU64,
    /// How much of the young part to use: less when little of it survives, so
    /// that it stays in the caches and pauses are short.
    young_limit: AtomicU64,
    /// Too much of the young part survived: chunks come from the old part up
    /// to `direct_end`, then the young part is tried again.
    direct: core::sync::atomic::AtomicBool,
    direct_end: AtomicU64,
    /// How many times in a row that has happened.
    failed: AtomicU64,
    /// Whether the next collection must be one of the whole heap.
    want_full: core::sync::atomic::AtomicBool,
    /// Whether only one store may use the heap.
    pub(crate) one_store: bool,
    /// Collect the whole heap once the old part's finger is past this.
    full_at: AtomicU64,
    /// The size of the last large object there was no room for.
    wanted: AtomicU64,
    /// GC objects hold function references as ids in this table, which every
    /// store must resolve the same way.
    pub(crate) func_refs: Arc<Mutex<FuncRefTable>>,
    /// The keys of the waitqueues in this heap.
    pub(crate) waitqueues: Arc<super::WaitqueueKeys>,
}

impl SharedGcHeapInner {
    /// The least size of the old part's two semi-spaces.
    pub(crate) const MIN_OLD: usize = 32 << 20;
    /// The most, for a round number of MiB.
    pub(crate) const MAX_OLD: usize = ((MAX_LEN - YOUNG_MAX as u64) >> 20 << 20) as usize;

    /// Map `size` bytes (rounded up to pages, at most 4 GiB) for the heap.
    /// If `generational`, the young part is mapped besides.
    pub fn new(
        size: usize,
        dense: bool,
        generational: bool,
        one_store: bool,
    ) -> Result<Arc<Self>> {
        let (nursery, start, size) = if generational {
            // A 32-bit host has no room for the tables.
            let table = usize::try_from(CARD_TABLE_SIZE)?;
            ensure!(
                size >= Self::MIN_OLD && size as u64 + u64::from(YOUNG_MAX) <= MAX_LEN,
                "a generational GC heap of {size} bytes"
            );
            (YOUNG_MAX, table * 5, size + YOUNG_MAX as usize)
        } else {
            (0, 0, size)
        };
        let nursery = u64::from(nursery);
        let mmap = Mmap::with_at_least(start + size)?;
        if dense {
            mmap.prefer_huge_pages(true);
        }
        // Two equal semi-spaces, as the copying collector lays out a heap of
        // its own (`round_down_heap_capacity`).
        let len = u64::try_from(mmap.len() - start)?.min(MAX_LEN) & !(2 * u64::from(ALIGN) - 1);
        Ok(Arc::new(Self {
            mmap,
            start,
            len,
            next: AtomicU64::new(nursery.max(ALIGN.into())),
            end: AtomicU64::new(nursery + (len - nursery) / 2),
            nursery,
            young_used: AtomicU64::new(0),
            chunks: YoungChunks::new(),
            tail: AtomicU64::new(0),
            helpers: Default::default(),
            young_end: AtomicU64::new(young_fixed().unwrap_or(PROBE).min(size as u64 / 4)),
            young_limit: AtomicU64::new(young_fixed().unwrap_or(PROBE)),
            direct: Default::default(),
            failed: Default::default(),
            direct_end: Default::default(),
            want_full: Default::default(),
            one_store,
            full_at: AtomicU64::new(if one_store { nursery + full_min() } else { u64::MAX }),
            wanted: Default::default(),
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
        if self.nursery > 0 && !self.direct.load(Ordering::Relaxed) {
            let end = self.young_end.load(Ordering::Relaxed);
            debug_assert!(size <= CHUNK / 2);
            // The last chunks are given out in small pieces. Threads start
            // together after a collection and so run out together: one that
            // just got a whole chunk would keep the others waiting.
            let tail = match end {
                TAIL_IF.. => (end - TAIL) & !u64::from(CHUNK - 1),
                _ => end,
            };
            while let Some(chunk) = self.chunks.take(tail.div_ceil(CHUNK.into()) as usize) {
                let start = (chunk as u64 * u64::from(CHUNK)).max(ALIGN.into());
                let end = tail.min((chunk as u64 + 1) * u64::from(CHUNK));
                // The last one may be short.
                if end.saturating_sub(start) >= size.into() {
                    self.young_used.fetch_add(end - start, Ordering::Relaxed);
                    return Some(u32::try_from(start).unwrap()..u32::try_from(end).unwrap());
                }
            }
            let want = size.max(TAIL_PIECE).into();
            let piece = Self::take(&self.tail, end - tail, size, want)?;
            self.young_used.fetch_add(u64::from(piece.end - piece.start), Ordering::Relaxed);
            let tail = u32::try_from(tail).unwrap();
            return Some(tail + piece.start..tail + piece.end);
        }
        if self.nursery > 0 {
            let end = self.direct_end.load(Ordering::Relaxed);
            let chunk = Self::take(&self.next, end, size, want)?;
            // A walk to any card in it starts with its first object.
            self.note_object(chunk.start, chunk.end - chunk.start);
            return Some(chunk);
        }
        Self::take(&self.next, self.end.load(Ordering::Relaxed), size, want)
    }

    fn take(next: &AtomicU64, end_of_space: u64, size: u32, want: u64) -> Option<Range<u32>> {
        let mut start = next.load(Ordering::Relaxed);
        loop {
            let left = end_of_space.saturating_sub(start);
            if left < u64::from(size) {
                return None;
            }
            let end = start + want.min(left);
            match next.compare_exchange_weak(start, end, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => {
                    return Some(u32::try_from(start).unwrap()..u32::try_from(end).unwrap());
                }
                Err(now) => start = now,
            }
        }
    }

    /// The two semi-spaces, the active one first.
    pub(crate) fn spaces(&self) -> (Range<u32>, Range<u32>) {
        let half = u32::try_from(self.nursery + (self.len - self.nursery) / 2).unwrap();
        let lower = u32::try_from(self.nursery).unwrap()..half;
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

    /// The size of the young part, 0 if the heap is not generational.
    pub(crate) fn nursery(&self) -> u32 {
        self.nursery as u32
    }

    /// Room for an object too large for the young part.
    pub(crate) fn take_old(&self, size: u32) -> Option<u32> {
        // A collection of the young part may need this much of the old one.
        let end = self.end.load(Ordering::Relaxed);
        let end = end.saturating_sub(self.young_end.load(Ordering::Relaxed) + SLACK);
        let end = end.min(self.full_at.load(Ordering::Relaxed));
        let at = Self::take(&self.next, end, size, size.into());
        if at.is_none() {
            self.wanted.store(size.into(), Ordering::Relaxed);
            self.want_full.store(true, Ordering::Relaxed);
        }
        let at = at?.start;
        self.note_object(at, size);
        Some(at)
    }

    /// Whether to collect only the young part now, and where the old one's
    /// free part starts.
    pub(crate) fn minor(&self) -> Option<u32> {
        let next = self.next.load(Ordering::Relaxed);
        let free = self.end.load(Ordering::Relaxed) - next;
        let full = self.want_full.swap(false, Ordering::Relaxed)
            || self.nursery == 0
            || next >= self.full_at.load(Ordering::Relaxed)
            || free < 2 * (self.young_end.load(Ordering::Relaxed) + SLACK);
        (!full).then(|| u32::try_from(next).unwrap())
    }

    /// After a collection: the young part is empty. If it was one of only the
    /// young part, `survived` bytes of that went to the old one.
    pub(crate) fn reset_nursery(&self, survived: Option<u32>, stores: usize) {
        let used = self.young_used.load(Ordering::Relaxed);
        if self.one_store && survived.is_none() {
            let next = self.next.load(Ordering::Relaxed);
            let start = u64::from(self.spaces().0.start);
            let full = full_min().max((next - start) * FULL_FACTOR);
            // The allocation that asked for this collection must fit now.
            let wanted = self.wanted.swap(0, Ordering::Relaxed);
            self.full_at
                .store((start + full).max(next + wanted), Ordering::Relaxed);
        }
        let mut limit = self.young_limit.load(Ordering::Relaxed);
        let was_direct = self.direct.load(Ordering::Relaxed);
        let mut direct = false;
        match survived.map(u64::from) {
            // The young part was empty: try it again.
            _ if was_direct => limit = RETRY,
            // Copying them again costs more than new memory does.
            Some(survived) if survived * 2 > used => {
                direct = true;
                let failed = (self.failed.load(Ordering::Relaxed) + 1).min(4);
                self.failed.store(failed, Ordering::Relaxed);
                let next = self.next.load(Ordering::Relaxed);
                let end = next + (young_fixed().unwrap_or(DIRECT) << failed);
                let end = end.min(self.end.load(Ordering::Relaxed));
                // Past `full_at` only far enough to find that out.
                let full_at = self.full_at.load(Ordering::Relaxed);
                let end = end.min(full_at.max(next + u64::from(LARGE) + u64::from(CHUNK)));
                self.direct_end.store(end, Ordering::Relaxed);
            }
            Some(survived) => {
                self.failed.store(0, Ordering::Relaxed);
                if survived * 8 > used {
                    limit *= 2;
                } else if survived * 32 < used {
                    limit /= 4;
                }
                let least = YOUNG_MIN * stores.clamp(2, 8) as u64;
                limit = limit.clamp(least, self.nursery);
            }
            None => {}
        }
        self.direct.store(direct, Ordering::Relaxed);
        limit = young_fixed().unwrap_or(limit);
        self.young_limit.store(limit, Ordering::Relaxed);
        let free = self.end.load(Ordering::Relaxed) - self.next.load(Ordering::Relaxed);
        self.young_used.store(0, Ordering::Relaxed);
        self.chunks.reset();
        self.tail.store(0, Ordering::Relaxed);
        // Leaves room for large objects, and for the next collection to be
        // one of only the young part too; a nearly full heap has no such room.
        let room = free.saturating_sub(SLACK);
        let room = if room > NEARLY_FULL { room / 3 } else { room };
        let end = if direct { 0 } else { limit.min(room) };
        self.young_end.store(end, Ordering::Relaxed);
    }

    /// One byte per card of the heap: 1 if a reference to a young object may
    /// have been stored there.
    pub(crate) fn cards(&self) -> *mut u8 {
        debug_assert!(self.nursery > 0);
        // SAFETY: `new` mapped the tables before the heap.
        unsafe { self.mmap.as_mut_ptr().add(self.start - CARD_TABLE_SIZE as usize) }
    }

    /// Forget all marks.
    pub(crate) fn clear_cards(&self) {
        let cards = (self.len >> CARD_SHIFT) as usize;
        // SAFETY: the table covers the heap; every store is stopped.
        unsafe { self.cards().write_bytes(0, cards) };
    }

    /// Mark every card that `at..at + size` touches, if it is old.
    pub(crate) fn mark(&self, at: u32, size: u32) {
        if u64::from(at) < self.nursery || self.nursery == 0 || size == 0 {
            return;
        }
        let (first, last) = (at >> CARD_SHIFT, (at + size - 1) >> CARD_SHIFT);
        for card in first..=last {
            // SAFETY: in the table; other threads only store 1 too.
            unsafe {
                core::sync::atomic::AtomicU8::from_ptr(self.cards().add(card as usize))
                    .store(1, Ordering::Relaxed)
            };
        }
    }

    /// Where the object that covers the first byte of `card` starts.
    pub(crate) fn object_at(&self, card: u32) -> &core::sync::atomic::AtomicU32 {
        assert!(self.nursery > 0 && card < CARD_TABLE_SIZE);
        // SAFETY: `new` mapped the tables before the heap.
        unsafe {
            let at = self.mmap.as_mut_ptr().add(card as usize * 4);
            core::sync::atomic::AtomicU32::from_ptr(at.cast())
        }
    }

    /// An object of the old part (or a gap) is at `at..at + size`.
    #[inline]
    pub(crate) fn note_object(&self, at: u32, size: u32) {
        let first = at.div_ceil(1 << CARD_SHIFT);
        let end = (at + size).div_ceil(1 << CARD_SHIFT);
        for card in first..end {
            self.object_at(card).store(at, Ordering::Relaxed);
        }
    }

    /// Put an object without references at `gap`, which nobody uses, in the
    /// old part.
    pub(crate) fn fill(&self, gap: Range<u32>) {
        let kind = VMGcKind::StructRef.as_u32() | InlineTraceInfo::NO_GC_EDGES.encode();
        let size = gap.end - gap.start;
        assert!(size >= ALIGN && gap.start >= self.nursery() && u64::from(gap.end) <= self.len);
        // SAFETY: in bounds, aligned, and nobody else accesses it.
        unsafe {
            let at = self.mmap.as_mut_ptr().add(self.start + gap.start as usize);
            at.cast::<u32>().write(kind);
            at.add(SIZE_OFFSET as usize).cast::<u32>().write(size);
        }
        self.note_object(gap.start, size);
    }

    /// Completed collections.
    pub fn collections(&self) -> u64 {
        self.collections.load(Ordering::Relaxed)
    }

    /// Set what stops every other store's wasm at a safepoint for a
    /// collection, and lets them go on after it.
    pub fn set_stop_the_world(&self, f: Arc<dyn crate::StopTheWorld>) {
        *self.stop_the_world.lock() = Some(f);
    }

    pub(crate) fn stop_the_world(&self) -> Option<Arc<dyn crate::StopTheWorld>> {
        self.stop_the_world.lock().clone()
    }

    pub(crate) fn register(&self, store: NonNull<crate::store::StoreOpaque>) {
        self.stores.lock().push(crate::vm::SendSyncPtr::new(store));
    }

    /// `drop_chunk` runs while there is no collection, which may have to walk
    /// the store's chunk.
    pub(crate) fn unregister(
        &self,
        store: NonNull<crate::store::StoreOpaque>,
        drop_chunk: impl FnOnce(),
    ) {
        let mut stores = self.stores.lock();
        drop_chunk();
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
        // SAFETY: the heap starts there in the mapping.
        unsafe { self.0.mmap.as_mut_ptr().add(self.0.start) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn take_all(chunks: &YoungChunks, n: usize) -> Vec<usize> {
        core::iter::from_fn(|| chunks.take(n)).collect()
    }

    #[test]
    fn young_chunks_go_back_to_their_thread() {
        let chunks = YoungChunks::new();
        let here: Vec<_> = (0..3).map(|_| chunks.take(8).unwrap()).collect();
        let there = std::thread::scope(|s| s.spawn(|| take_all(&chunks, 8)).join().unwrap());
        let mut all = [&here[..], &there[..]].concat();
        all.sort();
        assert_eq!(all, (0..8).collect::<Vec<_>>());
        assert_eq!(chunks.take(8), None);

        // Its own first, then the others'.
        chunks.reset();
        let mut again = take_all(&chunks, 8);
        let mut rest = again.split_off(3);
        again.sort();
        rest.sort();
        assert_eq!(again, { let mut h = here; h.sort(); h });
        assert_eq!(rest, { let mut t = there; t.sort(); t });

        // No chunk past the limit.
        chunks.reset();
        assert!(take_all(&chunks, 2).iter().all(|c| *c < 2));
    }

    #[test]
    fn young_chunks_are_taken_once() {
        let chunks = YoungChunks::new();
        for _ in 0..50 {
            let mut all: Vec<usize> = std::thread::scope(|s| {
                let threads: Vec<_> = (0..4)
                    .map(|_| s.spawn(|| take_all(&chunks, YoungChunks::MAX)))
                    .collect();
                threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
            });
            all.sort();
            assert_eq!(all, (0..YoungChunks::MAX).collect::<Vec<_>>());
            chunks.reset();
        }
    }

    #[test]
    fn helpers_are_out_of_the_job_when_it_ends() {
        let helpers = GcHelpers::default();
        assert!(!helpers.help());
        let stop = core::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    while !stop.load(Ordering::SeqCst) {
                        helpers.help();
                    }
                });
            }
            for _ in 0..1000 {
                let running = AtomicUsize::new(0);
                let job = || {
                    running.fetch_add(1, Ordering::SeqCst);
                    running.fetch_sub(1, Ordering::SeqCst);
                };
                helpers.during(&job, || job());
                assert_eq!(running.load(Ordering::SeqCst), 0);
                assert!(helpers.job.load(Ordering::SeqCst).is_null());
            }
            stop.store(true, Ordering::SeqCst);
        });
    }
}
