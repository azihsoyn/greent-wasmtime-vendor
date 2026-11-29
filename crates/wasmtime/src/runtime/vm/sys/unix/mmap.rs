use crate::prelude::*;
use crate::runtime::vm::{HostAlignedByteCount, SendSyncPtr};
use rustix::mm::{MprotectFlags, mprotect};
use std::ops::Range;
use std::ptr::{self, NonNull};

// greent patch: an address the next reservation on this thread asks for (a
// hint, not MAP_FIXED: the kernel may place it elsewhere), or 0.
#[cfg(feature = "std")]
std::thread_local! {
    static RESERVE_HINT: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// greent patch: see `SharedMemory::new_with_address_hint`.
pub fn set_reserve_hint(addr: usize) {
    #[cfg(feature = "std")]
    RESERVE_HINT.with(|h| h.set(addr));
    #[cfg(not(feature = "std"))]
    let _ = addr;
}

/// greent patch: reserved addresses for the code of `Module::new_quick` and of
/// its parts, which jump to each other.
#[cfg(feature = "std")]
#[derive(Debug, Default)]
pub struct Room(Range<usize>);

#[cfg(feature = "std")]
impl Room {
    /// An Arm branch reaches 128 MiB.
    const SIZE: usize = 96 << 20;

    pub fn new() -> Result<Room> {
        // SAFETY: a new mapping, which takes no memory.
        let ptr = unsafe {
            rustix::mm::mmap_anonymous(
                ptr::null_mut(),
                Self::SIZE,
                rustix::mm::ProtFlags::empty(),
                rustix::mm::MapFlags::PRIVATE | MMAP_NORESERVE_FLAG,
            )?
        };
        Ok(Room(ptr.addr()..ptr.addr() + Self::SIZE))
    }

    /// Calls `f`, in which this thread's `Mmap::new` take their addresses here.
    pub fn with<R>(&mut self, f: impl FnOnce() -> R) -> R {
        ROOM.set(core::mem::take(&mut self.0));
        let result = f();
        self.0 = ROOM.take();
        result
    }
}

#[cfg(feature = "std")]
impl Drop for Room {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            // SAFETY: what is left was given to nobody.
            unsafe {
                let _ = rustix::mm::munmap(self.0.start as *mut _, self.0.len());
            }
        }
    }
}

#[cfg(feature = "std")]
std::thread_local! {
    static ROOM: core::cell::Cell<Range<usize>> = const { core::cell::Cell::new(0..0) };
}

fn take_reserve_hint() -> usize {
    #[cfg(feature = "std")]
    return RESERVE_HINT.with(|h| h.replace(0));
    #[cfg(not(feature = "std"))]
    0
}
#[cfg(feature = "std")]
use std::{fs::File, path::Path};

/// Open a file so that it can be mmap'd for executing.
#[cfg(feature = "std")]
pub fn open_file_for_mmap(path: &Path) -> Result<File> {
    File::open(path).context("failed to open file")
}

#[derive(Debug)]
pub struct Mmap {
    memory: SendSyncPtr<[u8]>,
}

cfg_select! {
    any(target_os = "illumos", target_os = "linux") => {
        // On illumos, by default, mmap reserves what it calls "swap space" ahead of time, so that
        // memory accesses a`re guaranteed not to fail once mmap succeeds. NORESERVE is for cases
        // where that memory is never meant to be accessed -- e.g. memory that's used as guard
        // pages.
        //
        // This is less crucial on Linux because Linux tends to overcommit memory by default, but is
        // still a good idea to pass in for large allocations that don't need to be backed by
        // physical memory.
        pub(super) const MMAP_NORESERVE_FLAG: rustix::mm::MapFlags =
            rustix::mm::MapFlags::NORESERVE;
    }
    _ => {
        pub(super) const MMAP_NORESERVE_FLAG: rustix::mm::MapFlags = rustix::mm::MapFlags::empty();
    }
}

impl Mmap {
    pub fn new_empty() -> Mmap {
        Mmap {
            memory: crate::vm::sys::empty_mmap(),
        }
    }

    pub fn new(size: HostAlignedByteCount) -> Result<Self> {
        // greent patch: see `Room`.
        #[cfg(feature = "std")]
        let (addr, flags) = {
            let room = ROOM.take();
            let fits = !room.is_empty() && room.len() >= size.byte_count();
            let start = room.start;
            let given = if fits { size.byte_count() } else { 0 };
            ROOM.set(start + given..room.end);
            if fits {
                (start, rustix::mm::MapFlags::FIXED)
            } else {
                (0, rustix::mm::MapFlags::empty())
            }
        };
        #[cfg(not(feature = "std"))]
        let (addr, flags) = (0usize, rustix::mm::MapFlags::empty());
        let ptr = unsafe {
            rustix::mm::mmap_anonymous(
                addr as *mut core::ffi::c_void,
                size.byte_count(),
                rustix::mm::ProtFlags::READ | rustix::mm::ProtFlags::WRITE,
                rustix::mm::MapFlags::PRIVATE | MMAP_NORESERVE_FLAG | flags,
            )?
        };
        let memory = std::ptr::slice_from_raw_parts_mut(ptr.cast(), size.byte_count());
        let memory = SendSyncPtr::new(NonNull::new(memory).unwrap());
        Ok(Mmap { memory })
    }

    pub fn reserve(size: HostAlignedByteCount) -> Result<Self> {
        let hint = take_reserve_hint();
        let ptr = unsafe {
            rustix::mm::mmap_anonymous(
                hint as *mut core::ffi::c_void,
                size.byte_count(),
                rustix::mm::ProtFlags::empty(),
                // Astute readers might be wondering why a function called "reserve" passes in a
                // NORESERVE flag. That's because "reserve" in this context means one of two
                // different things.
                //
                // * This method is used to allocate virtual memory that starts off in a state where
                //   it cannot be accessed (i.e. causes a segfault if accessed).
                // * NORESERVE is meant for virtual memory space for which backing physical/swap
                //   pages are reserved on first access.
                //
                // Virtual memory that cannot be accessed should not have a backing store reserved
                // for it. Hence, passing in NORESERVE is correct here.
                rustix::mm::MapFlags::PRIVATE | MMAP_NORESERVE_FLAG,
            )?
        };

        let memory = std::ptr::slice_from_raw_parts_mut(ptr.cast(), size.byte_count());
        let memory = SendSyncPtr::new(NonNull::new(memory).unwrap());
        Ok(Mmap { memory })
    }

    #[cfg(feature = "std")]
    pub fn from_file(file: &File) -> Result<Self> {
        let len = file
            .metadata()
            .context("failed to get file metadata")?
            .len();
        let len = usize::try_from(len).map_err(|_| crate::format_err!("file too large to map"))?;
        let ptr = unsafe {
            rustix::mm::mmap(
                ptr::null_mut(),
                len,
                rustix::mm::ProtFlags::READ | rustix::mm::ProtFlags::WRITE,
                rustix::mm::MapFlags::PRIVATE,
                &file,
                0,
            )
            .with_context(|| format!("mmap failed to allocate {len:#x} bytes"))?
        };
        let memory = std::ptr::slice_from_raw_parts_mut(ptr.cast(), len);
        let memory = SendSyncPtr::new(NonNull::new(memory).unwrap());

        Ok(Mmap { memory })
    }

    pub unsafe fn make_accessible(
        &self,
        start: HostAlignedByteCount,
        len: HostAlignedByteCount,
    ) -> Result<()> {
        let ptr = self.memory.as_ptr();
        unsafe {
            mprotect(
                ptr.byte_add(start.byte_count()).cast(),
                len.byte_count(),
                MprotectFlags::READ | MprotectFlags::WRITE,
            )?;
        }

        Ok(())
    }

    #[inline]
    pub fn as_send_sync_ptr(&self) -> SendSyncPtr<u8> {
        self.memory.cast()
    }

    #[inline]
    pub fn len(&self) -> usize {
        // Note: while the start of memory is host page-aligned, the length might
        // not be, and in particular is not aligned for file-backed mmaps. Be
        // careful!
        self.memory.as_ptr().len()
    }

    pub unsafe fn make_executable(
        &self,
        range: Range<usize>,
        enable_branch_protection: bool,
    ) -> Result<()> {
        let base = unsafe { self.memory.as_ptr().byte_add(range.start).cast() };
        let len = range.end - range.start;

        if !cfg!(feature = "std") {
            bail!(
                "with the `std` feature disabled at compile time \
                 there must be a custom implementation of publishing \
                 code memory, otherwise it's unknown how to do icache \
                 management"
            );
        }

        // Clear the newly allocated code from cache if the processor requires
        // it
        //
        // Do this before marking the memory as R+X, technically we should be
        // able to do it after but there are some CPU's that have had errata
        // about doing this with read only memory.
        #[cfg(feature = "std")]
        unsafe {
            wasmtime_jit_icache_coherence::clear_cache(base, len).context("failed cache clear")?;
        }

        let flags = MprotectFlags::READ | MprotectFlags::EXEC;
        let flags = if enable_branch_protection {
            #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
            if std::arch::is_aarch64_feature_detected!("bti") {
                MprotectFlags::from_bits_retain(flags.bits() | /* PROT_BTI */ 0x10)
            } else {
                flags
            }

            #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
            flags
        } else {
            flags
        };

        unsafe {
            mprotect(base, len, flags)?;
        }

        // Flush any in-flight instructions from the pipeline
        #[cfg(feature = "std")]
        wasmtime_jit_icache_coherence::pipeline_flush_mt().context("Failed pipeline flush")?;

        Ok(())
    }

    unsafe fn change_protections(
        &self,
        range: Range<usize>,
        permissions: MprotectFlags,
    ) -> Result<()> {
        let base = unsafe { self.memory.as_ptr().byte_add(range.start).cast() };
        let len = range.end - range.start;

        unsafe {
            mprotect(base, len, permissions)?;
        }

        Ok(())
    }

    pub unsafe fn make_readonly(&self, range: Range<usize>) -> Result<()> {
        unsafe { self.change_protections(range, MprotectFlags::READ) }
    }

    pub unsafe fn make_readwrite(&self, range: Range<usize>) -> Result<()> {
        unsafe { self.change_protections(range, MprotectFlags::READ | MprotectFlags::WRITE) }
    }

    pub unsafe fn make_inaccessible(&self, range: Range<usize>) -> Result<()> {
        unsafe { self.change_protections(range, MprotectFlags::empty()) }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        unsafe {
            let ptr = self.memory.as_ptr().cast();
            let len = self.memory.as_ptr().len();
            if len == 0 {
                return;
            }
            rustix::mm::munmap(ptr, len).expect("munmap failed");
        }
    }
}
