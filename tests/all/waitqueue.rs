//! greent patch: waitqueues (shared-everything-threads) give their keys back
//! once nothing refers to them.

use wasmtime::*;

const WAT: &str = r#"
(module
  (global $kept (mut (ref null (shared waitqueue))) (ref.null (shared waitqueue)))
  (func (export "make") (param $n i32)
    (loop $l
      (drop (waitqueue.new))
      (local.set $n (i32.sub (local.get $n) (i32.const 1)))
      (br_if $l (local.get $n))))
  (func (export "keep")
    (global.set $kept (waitqueue.new)))
  (func (export "notify-kept") (result i32)
    (waitqueue.notify (global.get $kept) (i32.const 1))))
"#;

// Every check in one test: the key count is process-wide, and tests in this
// binary run in parallel.
#[test]
fn dead_waitqueues_give_back_their_keys() -> Result<()> {
    let before = waitqueue_keys_in_use();
    for collector in [
        Collector::Copying,
        Collector::DeferredReferenceCounting,
        Collector::Null,
    ] {
        let mut config = Config::new();
        config
            .wasm_gc(true)
            .wasm_threads(true)
            .wasm_shared_everything_threads(true)
            .collector(collector);
        let engine = Engine::new(&config)?;
        let module = Module::new(&engine, WAT)?;
        let mut store = Store::new(&engine, ());
        let instance = Instance::new(&mut store, &module, &[])?;
        let make = instance.get_typed_func::<i32, ()>(&mut store, "make")?;
        let keep = instance.get_typed_func::<(), ()>(&mut store, "keep")?;
        let notify_kept = instance.get_typed_func::<(), i32>(&mut store, "notify-kept")?;

        keep.call(&mut store, ())?;
        make.call(&mut store, 10_000)?;
        store.gc(None)?;
        let in_use = waitqueue_keys_in_use() - before;
        match collector {
            // Only the queue in the global is left.
            Collector::Copying | Collector::DeferredReferenceCounting => {
                assert_eq!(in_use, 1, "{collector:?}")
            }
            // The null collector frees nothing while the store lives.
            _ => assert_eq!(in_use, 10_001, "{collector:?}"),
        }

        // The queue kept still works after the collection (which may have
        // moved it).
        assert_eq!(notify_kept.call(&mut store, ())?, 0, "{collector:?}");

        // Keys given back are handed out again.
        make.call(&mut store, 10_000)?;
        store.gc(None)?;
        if collector != Collector::Null {
            assert_eq!(waitqueue_keys_in_use() - before, 1, "{collector:?}");
        }

        drop(store);
        assert_eq!(waitqueue_keys_in_use(), before, "{collector:?}");
    }
    Ok(())
}
