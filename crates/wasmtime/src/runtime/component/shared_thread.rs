//! greent patch: threads of shared-everything-threads' `shared` spawns
//! (`thread.spawn-ref shared`, `thread.spawn-indirect shared`) that run in
//! parallel, each in a store of its own.
//!
//! A shared function can only reach shared state: shared memories, globals
//! and tables of its core instance, `thread_local` globals, and the `shared`
//! builtins. So another store can run it on another OS thread by sharing the
//! core instance (`Config::pinned_store_context`, `Store::adopt_shared_module`),
//! without touching the component instance's store. The embedder provides
//! the threads with a [`SharedThreadSpawner`]; without one, or for a core
//! instance that cannot be shared, a `shared` spawn makes a cooperative
//! thread of the caller's store as one without `shared` does.

use crate::prelude::*;
use crate::runtime::vm::{SendSyncPtr, VMFuncRef};
use crate::store::StoreOpaque;
use crate::{Module, Store, ThreadTemplate, TypedFunc};
use alloc::sync::Arc;
use core::ptr::NonNull;

/// Starts the threads of `shared` spawns; see [`Store::set_shared_thread_spawner`].
pub trait SharedThreadSpawner: Send + Sync + 'static {
    /// Runs `thread` in parallel with its spawner, in a new store of the same
    /// engine (see [`SharedThread::prepare`]), and returns its thread index,
    /// which must be positive.
    ///
    /// Called from wasm, by the spawning thread's store, which may itself be
    /// one of these threads' stores.
    fn spawn(&self, thread: SharedThread) -> Result<u32>;

    /// What `thread.available-parallelism shared` returns: how many threads
    /// can run in parallel. It must not change during a component instance's
    /// life.
    fn available_parallelism(&self) -> u32;
}

/// A core instance that other stores may run (see the module docs), as it
/// was right after its instantiation.
pub(crate) struct SharedInstanceStart {
    module: Module,
    template: ThreadTemplate,
}

/// The thread of a `shared` spawn: a shared function of a component's core
/// instance and the `i32` to call it with.
pub struct SharedThread {
    func_ref: SendSyncPtr<VMFuncRef>,
    context: i32,
    start: Arc<SharedInstanceStart>,
}

impl SharedThread {
    /// The thread of calling `func_ref` with `context`, if the core instance
    /// that defines the function can be shared.
    ///
    /// # Safety
    ///
    /// `func_ref` must be a valid function reference of a store of this
    /// engine.
    pub(crate) unsafe fn new(func_ref: NonNull<VMFuncRef>, context: i32) -> Option<SharedThread> {
        // SAFETY: per this function's contract.
        let vmctx = unsafe { func_ref.as_ref().vmctx.as_non_null() };
        // Only wasm functions have a core instance; host functions have
        // another kind of context.
        // SAFETY: every context starts with its magic.
        if unsafe { vmctx.as_ref().magic } != wasmtime_environ::VMCONTEXT_MAGIC {
            return None;
        }
        // SAFETY: a core context belongs to a live instance.
        let instance = unsafe {
            crate::runtime::vm::Instance::from_vmctx(vmctx.cast()).as_ref()
        };
        let start = instance.shared_thread_start()?.clone();
        Some(SharedThread {
            func_ref: SendSyncPtr::new(func_ref),
            context,
            start,
        })
    }

    /// Makes `store` (new, of the same engine, with no instance) able to run
    /// this thread, and returns the function and the argument to call it with
    /// (`TypedFunc::call`; the function cannot call the host).
    ///
    /// # Safety
    ///
    /// The store of the component instance that spawned the thread must
    /// outlive every call into the function.
    pub unsafe fn prepare<T>(self, store: &mut Store<T>) -> Result<(TypedFunc<i32, ()>, i32)> {
        store.adopt_shared_module(&self.start.module, Some(&self.start.template))?;
        // SAFETY: the reference is a function of the instance this store
        // adopted, which outlives it per this function's contract.
        let func = unsafe { crate::Func::from_raw(&mut *store, self.func_ref.as_ptr().cast()) }
            .ok_or_else(|| format_err!("a shared thread's function is null"))?;
        Ok((func.typed::<i32, ()>(&*store)?, self.context))
    }
}

/// Whether other stores can see this store's GC objects: a GC heap per store
/// cannot be shared.
fn has_shared_gc_heap(store: &StoreOpaque) -> bool {
    #[cfg(feature = "gc-copying")]
    return store.has_shared_gc_heap();
    #[cfg(not(feature = "gc-copying"))]
    {
        let _ = store;
        false
    }
}

/// After instantiating `instance` (of `module`) for a component: keep what
/// other stores need to run it, if the engine shares instances
/// (`Config::pinned_store_context`) and this one can be shared.
pub(crate) fn capture(
    store: &mut StoreOpaque,
    _component: &crate::component::Component,
    instance: crate::Instance,
    module: &Module,
) -> Result<()> {
    if !store.engine().tunables().pinned_store_context
        || (module.needs_gc_heap() && !has_shared_gc_heap(store))
        || module.check_shareable_instance().is_err()
    {
        return Ok(());
    }
    let template = instance.thread_template_opaque(store)?;
    let start = Arc::new(SharedInstanceStart {
        module: module.clone(),
        template,
    });
    instance.id.get(store).set_shared_thread_start(start);
    Ok(())
}
