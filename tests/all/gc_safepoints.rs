//! greent patch: GC safepoint sites (`Config::gc_safepoint_sites`) are NOPs
//! until `Module::set_gc_safepoints` patches them in, which it may do while
//! other threads run the code.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use wasmtime::*;

const WAT: &str = r#"
(module
  (type $box (struct (field i64)))
  (func $add (param $s (ref $box)) (param $i i64) (result i64)
    (i64.add (struct.get $box 0 (local.get $s)) (local.get $i)))
  (func (export "sum") (param $n i64) (result i64)
    (local $s (ref $box)) (local $i i64) (local $acc i64)
    (local.set $s (struct.new $box (i64.const 3)))
    (loop $l
      ;; The struct stays live across the loop header's safepoint site.
      (local.set $acc (i64.add (local.get $acc) (call $add (local.get $s) (local.get $i))))
      (local.set $i (i64.add (local.get $i) (i64.const 1)))
      (br_if $l (i64.lt_u (local.get $i) (local.get $n))))
    (local.get $acc)))
"#;

fn new_engine(sites: bool) -> Result<Engine> {
    let mut config = Config::new();
    config
        .wasm_gc(true)
        .collector(Collector::Copying)
        .epoch_interruption(true)
        .async_preemption(true)
        .pinned_store_context(sites)
        .gc_safepoint_sites(sites);
    Engine::new(&config)
}

fn run(engine: &Engine, module: &Module, n: u64, calls: Arc<AtomicU64>) -> Result<u64> {
    let mut store = Store::new(engine, ());
    store.set_epoch_deadline(1);
    store.epoch_deadline_callback(move |_| {
        calls.fetch_add(1, Ordering::Relaxed);
        Ok(UpdateDeadline::Continue(1))
    });
    let instance = Instance::new(&mut store, module, &[])?;
    let sum = instance.get_typed_func::<u64, u64>(&mut store, "sum")?;
    sum.call(&mut store, n)
}

fn expected(n: u64) -> u64 {
    (0..n).map(|i| i + 3).sum()
}

#[test]
fn sites_are_nops_until_patched() -> Result<()> {
    let engine = new_engine(true)?;
    let module = Module::new(&engine, WAT)?;
    assert!(module.has_gc_safepoints());
    let calls = Arc::new(AtomicU64::new(0));
    assert_eq!(run(&engine, &module, 1000, calls.clone())?, expected(1000));
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    module.set_gc_safepoints(true)?;
    assert_eq!(run(&engine, &module, 1000, calls.clone())?, expected(1000));
    // Each call's entry and each loop iteration.
    assert!(calls.load(Ordering::Relaxed) >= 1000);

    module.set_gc_safepoints(false)?;
    let before = calls.load(Ordering::Relaxed);
    assert_eq!(run(&engine, &module, 1000, calls.clone())?, expected(1000));
    assert_eq!(calls.load(Ordering::Relaxed), before);

    assert!(!Module::new(&new_engine(false)?, WAT)?.has_gc_safepoints());
    Ok(())
}

// A thread that runs the code while it is writable faults, and the trap handler
// makes it retry.
#[test]
fn patching_while_other_threads_run_the_code() -> Result<()> {
    let engine = new_engine(true)?;
    let module = Module::new(&engine, WAT)?;
    let calls = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let n = 20_000_000;
    let threads: Vec<_> = (0..3)
        .map(|_| {
            let (engine, module, calls, done) =
                (engine.clone(), module.clone(), calls.clone(), done.clone());
            std::thread::spawn(move || {
                let mut sums = 0;
                while !done.load(Ordering::Relaxed) {
                    assert_eq!(run(&engine, &module, n, calls.clone()).unwrap(), expected(n));
                    sums += 1;
                }
                sums
            })
        })
        .collect();
    let mut patches = 0;
    while calls.load(Ordering::Relaxed) == 0 || patches < 400 {
        module.set_gc_safepoints(patches % 2 == 0)?;
        patches += 1;
        std::thread::sleep(std::time::Duration::from_micros(500));
    }
    module.set_gc_safepoints(false)?;
    done.store(true, Ordering::Relaxed);
    for thread in threads {
        assert!(thread.join().unwrap() > 0);
    }
    assert!(calls.load(Ordering::Relaxed) > 0);
    Ok(())
}
