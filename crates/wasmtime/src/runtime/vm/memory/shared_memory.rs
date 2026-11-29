use crate::Engine;
use crate::prelude::*;
use crate::runtime::vm::memory::{LocalMemory, MmapMemory, validate_atomic_addr};
use crate::runtime::vm::parking_spot::{ParkingSpot, Waiter};
use crate::runtime::vm::{self, Memory, ModuleRuntimeInfo, VMMemoryDefinition, WaitResult};
use std::cell::RefCell;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use wasmtime_environ::Trap;

/// For shared memory (and only for shared memory), this lock-version restricts
/// access when growing the memory or checking its size. This is to conform with
/// the [thread proposal]: "When `IsSharedArrayBuffer(...)` is true, the return
/// value should be the result of an atomic read-modify-write of the new size to
/// the internal `length` slot."
///
/// [thread proposal]:
///     https://github.com/WebAssembly/threads/blob/master/proposals/threads/Overview.md#webassemblymemoryprototypegrow
#[derive(Clone)]
pub struct SharedMemory(Arc<SharedMemoryInner>);

struct SharedMemoryInner {
    memory: RwLock<LocalMemory>,
    spot: ParkingSpot,
    ty: wasmtime_environ::Memory,
    def: LongTermVMMemoryDefinition,
    /// The single-memory module every store builds to import this memory;
    /// the same for all of them, so built once.
    bare_info: crate::sync::OnceLock<ModuleRuntimeInfo>,
}

/// greent patch: the most address space a 64-bit shared memory created
/// by [`SharedMemory::new`] reserves (1 TiB). Only the accessible part takes
/// memory; macOS and Linux leave 64 TiB or more to a process.
const MAX_SHARED_MEMORY64_RESERVATION: u64 = 1 << 40;

impl SharedMemory {
    /// Construct a new [`SharedMemory`].
    pub fn new(engine: &Engine, ty: &wasmtime_environ::Memory) -> Result<Self> {
        // greent patch: a shared memory cannot move, so it can grow only
        // within its reservation. Reserve a 64-bit one up to its maximum, at
        // most `MAX_SHARED_MEMORY64_RESERVATION`, instead of the 4 GiB a
        // 32-bit memory needs.
        let mut tunables = engine.tunables().clone();
        if ty.idx_type == wasmtime_environ::IndexType::I64 {
            let max = ty.maximum_byte_size().unwrap_or(u64::MAX);
            let want = max.min(MAX_SHARED_MEMORY64_RESERVATION);
            tunables.memory_reservation = tunables.memory_reservation.max(want);
        }
        let memory_tunables = wasmtime_environ::MemoryTunables::new(
            &tunables,
            wasmtime_environ::MemoryKind::LinearMemory,
        );
        // Note that without a limiter being passed to `limit_new` this
        // `assert_ready` should never panic.
        let (minimum_bytes, maximum_bytes) = vm::assert_ready(Memory::limit_new(ty, None))?;
        let mut mmap_memory = MmapMemory::new(ty, &memory_tunables, minimum_bytes, maximum_bytes)?;
        if engine.dense_memories() {
            crate::LinearMemory::set_dense_use(&mut mmap_memory, true);
        }
        let boxed: Box<dyn crate::LinearMemory> = try_new::<Box<_>>(mmap_memory)?;
        Self::wrap(
            engine,
            ty,
            LocalMemory::new(ty, &memory_tunables, boxed, None)?,
        )
    }

    /// Wrap an existing [Memory] with the locking provided by a [SharedMemory].
    pub fn wrap(
        engine: &Engine,
        ty: &wasmtime_environ::Memory,
        memory: LocalMemory,
    ) -> Result<Self> {
        if !engine.config().shared_memory {
            bail!(
                "shared memory support is disabled for this engine -- see `Config::shared_memory`"
            );
        }
        if !ty.shared {
            bail!("shared memory must have a `shared` memory type");
        }
        Ok(Self(try_new::<Arc<_>>(SharedMemoryInner {
            ty: *ty,
            spot: ParkingSpot::default(),
            def: LongTermVMMemoryDefinition(memory.vmmemory()),
            memory: RwLock::new(memory),
            bare_info: Default::default(),
        })?))
    }

    /// The module info of the instance that holds this memory in a store,
    /// built by `f` on first use.
    pub(crate) fn bare_info(
        &self,
        f: impl FnOnce() -> Result<ModuleRuntimeInfo>,
    ) -> Result<ModuleRuntimeInfo> {
        self.0.bare_info.get_or_try_init(f).cloned()
    }

    /// Return the memory type for this [`SharedMemory`].
    pub fn ty(&self) -> &wasmtime_environ::Memory {
        &self.0.ty
    }

    /// Convert this shared memory into a [`Memory`].
    pub fn as_memory(self) -> Memory {
        Memory::Shared(self)
    }

    /// greent patch: see `wasmtime::SharedMemory::end_dense_use`.
    pub fn end_dense_use(&self) {
        self.0.memory.write().unwrap().end_dense_use();
    }

    /// Return a pointer to the shared memory's [VMMemoryDefinition].
    pub fn vmmemory_ptr(&self) -> NonNull<VMMemoryDefinition> {
        NonNull::from(&self.0.def.0)
    }

    /// Same as `LocalMemory::grow`, except with `&self`.
    pub fn grow(&self, delta_pages: u64) -> Result<Option<(usize, usize)>, Error> {
        self.grow_with(delta_pages, None)
    }

    /// greent patch: `grow` for a store's `memory.grow`, which asks that
    /// store's limiter first, as for a memory the store owns. A synchronous
    /// limiter decides under the lock, so concurrent growths add up; an async
    /// one cannot wait under it and decides from the size before the lock, so
    /// growths racing with it can go past its limit.
    pub async fn grow_limited(
        &self,
        delta_pages: u64,
        limiter: Option<&mut crate::runtime::store::StoreResourceLimiter<'_>>,
    ) -> Result<Option<(usize, usize)>, Error> {
        match limiter {
            #[cfg(feature = "async")]
            Some(limiter @ crate::runtime::store::StoreResourceLimiter::Async(_)) => {
                let (current, desired, maximum) = {
                    let memory = self.0.memory.read().unwrap();
                    let current = memory.byte_size();
                    let page_size = usize::try_from(self.0.ty.page_size()).unwrap();
                    let desired = usize::try_from(delta_pages)
                        .unwrap_or(usize::MAX)
                        .saturating_mul(page_size)
                        .saturating_add(current);
                    let maximum = self.0.ty.maximum_byte_size().ok().and_then(|n| usize::try_from(n).ok());
                    (current, desired, maximum)
                };
                if delta_pages != 0 && !limiter.memory_growing(current, desired, maximum).await? {
                    return Ok(None);
                }
                self.grow_with(delta_pages, None)
            }
            limiter => self.grow_with(delta_pages, limiter),
        }
    }

    /// `limiter` must be synchronous: it is called under the lock.
    fn grow_with(
        &self,
        delta_pages: u64,
        limiter: Option<&mut crate::runtime::store::StoreResourceLimiter<'_>>,
    ) -> Result<Option<(usize, usize)>, Error> {
        let mut memory = self.0.memory.write().unwrap();
        // A synchronous limiter (or none) has no await point, so it should be
        // safe to assert that it's ready.
        let result = vm::assert_ready(memory.grow(delta_pages, limiter))?;
        if let Some((_old_size_in_bytes, new_size_in_bytes)) = result {
            // Store the new size to the `VMMemoryDefinition` for JIT-generated
            // code (and runtime functions) to access. No other code can be
            // growing this memory due to the write lock, but code in other
            // threads could have access to this shared memory and we want them
            // to see the most consistent version of the `current_length`; a
            // weaker consistency is possible if we accept them seeing an older,
            // smaller memory size (assumption: memory only grows) but presently
            // we are aiming for accuracy.
            //
            // Note that it could be possible to access a memory address that is
            // now-valid due to changes to the page flags in `grow` above but
            // beyond the `memory.size` that we are about to assign to. In these
            // and similar cases, discussion in the thread proposal concluded
            // that: "multiple accesses in one thread racing with another
            // thread's `memory.grow` that are in-bounds only after the grow
            // commits may independently succeed or trap" (see
            // https://github.com/WebAssembly/threads/issues/26#issuecomment-433930711).
            // In other words, some non-determinism is acceptable when using
            // `memory.size` on work being done by `memory.grow`.
            self.0
                .def
                .0
                .current_length
                .store(new_size_in_bytes, Ordering::SeqCst);
        }
        Ok(result)
    }

    /// greent patch: the host address of the `size`-byte atomic at
    /// `addr_index`, checked as `memory.atomic.wait*` and `notify` check it.
    pub fn atomic_addr(&self, addr_index: u64, size: u64) -> Result<*mut u8, Trap> {
        validate_atomic_addr(&self.0.def.0, addr_index, size, size)
    }

    /// Implementation of `memory.atomic.notify` for this shared memory.
    pub fn atomic_notify(&self, addr_index: u64, count: u32) -> Result<u32, Trap> {
        let ptr = validate_atomic_addr(&self.0.def.0, addr_index, 4, 4)?;
        log::trace!("memory.atomic.notify(addr={addr_index:#x}, count={count})");
        let ptr = unsafe { &*ptr };
        Ok(self.0.spot.notify(ptr, count))
    }

    /// Implementation of `memory.atomic.wait32` for this shared memory.
    pub fn atomic_wait32(
        &self,
        addr_index: u64,
        expected: u32,
        timeout: Option<Duration>,
    ) -> Result<WaitResult, Trap> {
        let addr = validate_atomic_addr(&self.0.def.0, addr_index, 4, 4)?;
        log::trace!(
            "memory.atomic.wait32(addr={addr_index:#x}, expected={expected}, timeout={timeout:?})"
        );

        // SAFETY: `addr_index` was validated by `validate_atomic_addr` above.
        assert!(std::mem::size_of::<AtomicU32>() == 4);
        assert!(std::mem::align_of::<AtomicU32>() <= 4);
        let atomic = unsafe { AtomicU32::from_ptr(addr.cast()) };
        // Wasm linear memory is always little-endian, but `AtomicU32` uses the
        // host's native endianness.
        let expected = expected.to_le();

        // Note that `checked_add` is used such that when `timeout` is too large
        // it'll cause there to be no timeout at all if we can't represent the
        // deadline. That effectively maps to the requested timeout since if we
        // can't represent the deadline we'll be here awhile.
        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));

        WAITER.with(|waiter| {
            let mut waiter = waiter.borrow_mut();
            Ok(self.0.spot.wait32(atomic, expected, deadline, &mut waiter))
        })
    }

    /// Implementation of `memory.atomic.wait64` for this shared memory.
    pub fn atomic_wait64(
        &self,
        addr_index: u64,
        expected: u64,
        timeout: Option<Duration>,
    ) -> Result<WaitResult, Trap> {
        let addr = validate_atomic_addr(&self.0.def.0, addr_index, 8, 8)?;
        log::trace!(
            "memory.atomic.wait64(addr={addr_index:#x}, expected={expected}, timeout={timeout:?})"
        );

        // SAFETY: `addr_index` was validated by `validate_atomic_addr` above.
        assert!(std::mem::size_of::<AtomicU64>() == 8);
        assert!(std::mem::align_of::<AtomicU64>() <= 8);
        let atomic = unsafe { AtomicU64::from_ptr(addr.cast()) };
        // Wasm linear memory is always little-endian, but `AtomicU64` uses the
        // host's native endianness.
        let expected = expected.to_le();

        // See `atomic_wait32` for why this is using `checked_add`.
        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));

        WAITER.with(|waiter| {
            let mut waiter = waiter.borrow_mut();
            Ok(self.0.spot.wait64(atomic, expected, deadline, &mut waiter))
        })
    }

    pub(crate) fn byte_size(&self) -> usize {
        self.0.memory.read().unwrap().byte_size()
    }

    pub(crate) fn needs_init(&self) -> bool {
        self.0.memory.read().unwrap().needs_init()
    }

    pub(crate) fn wasm_accessible(&self) -> Range<usize> {
        self.0.memory.read().unwrap().wasm_accessible()
    }
}

thread_local! {
    /// Structure used in conjunction with `ParkingSpot` to block the current
    /// thread if necessary. Note that this is lazily initialized.
    static WAITER: RefCell<Waiter> = const { RefCell::new(Waiter::new()) };
}

/// Shared memory needs some representation of a `VMMemoryDefinition` for
/// JIT-generated code to access. This structure owns the base pointer and
/// length to the actual memory and we share this definition across threads by:
/// - never changing the base pointer; according to the specification, shared
///   memory must be created with a known maximum size so it can be allocated
///   once and never moved
/// - carefully changing the length, using atomic accesses in both the runtime
///   and JIT-generated code.
struct LongTermVMMemoryDefinition(VMMemoryDefinition);
unsafe impl Send for LongTermVMMemoryDefinition {}
unsafe impl Sync for LongTermVMMemoryDefinition {}
