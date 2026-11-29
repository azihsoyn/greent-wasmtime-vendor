;;! component_model_async = true
;;! component_model_threading = true
;;! shared_everything_threads = true
;;! threads = true
;;! function_references = true
;;! gc = true

;; greent: shared-everything-threads' `thread.spawn-indirect` and
;; `thread.spawn-ref` make the new thread ready (no `thread.resume-later`), and
;; `thread.available-parallelism` is 1 while spawned threads share their
;; caller's store. `run` spawns 3 threads each way; each adds its context to a
;; shared global, and `run` yields until all 6 have. Spawning a null
;; reference traps.
(component
  (core module $Table
    (table (export "t") shared 1 (ref null (shared func))))
  (core instance $table (instantiate $Table))
  (core module $Core
    (type $start (shared (func (param i32))))
    ;; wasmparser gives the builtins shared types.
    (type $spawn-indirect-ty (shared (func (param i32 i32) (result i32))))
    (type $spawn-ref-ty (shared (func (param (ref null $start)) (param i32) (result i32))))
    (type $available-parallelism-ty (shared (func (result i32))))
    (import "" "spawn-indirect" (func $spawn-indirect (type $spawn-indirect-ty)))
    (import "" "spawn-ref" (func $spawn-ref (type $spawn-ref-ty)))
    (import "" "available-parallelism" (func $available-parallelism (type $available-parallelism-ty)))
    (import "" "yield" (func $yield (result i32)))
    (import "" "t" (table $t shared 1 (ref null (shared func))))

    (global $sum (shared mut i32) (i32.const 0))
    (global $done (shared mut i32) (i32.const 0))

    (func $worker (type $start)
      (drop (i32.atomic.rmw.add (i32.const 0) (local.get 0)))
      (drop (global.atomic.rmw.add seqcst $sum (local.get 0)))
      (drop (global.atomic.rmw.add seqcst $done (i32.const 1))))
    (elem (table $t) (i32.const 0) (ref null (shared func)) (ref.func $worker))
    (memory 1 1 shared)

    (func (export "spawn-null") (result i32)
      (call $spawn-ref (ref.null $start) (i32.const 0)))

    (func (export "run") (result i32)
      (local $i i32)
      (if (i32.ne (call $available-parallelism) (i32.const 1)) (then unreachable))
      (loop $spawn
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (if (i32.le_s (call $spawn-indirect (i32.const 0) (local.get $i)) (i32.const 0))
          (then unreachable))
        (if (i32.le_s (call $spawn-ref (ref.func $worker) (i32.mul (local.get $i) (i32.const 10)))
              (i32.const 0))
          (then unreachable))
        (br_if $spawn (i32.lt_u (local.get $i) (i32.const 3))))
      (loop $wait
        (if (i32.lt_u (global.atomic.get seqcst $done) (i32.const 6))
          (then (drop (call $yield)) (br $wait))))
      (if (i32.ne (i32.load (i32.const 0)) (i32.const 66)) (then unreachable))
      (global.atomic.get seqcst $sum))
  )
  (core type $start-ty (shared (func (param i32))))
  (alias core export $table "t" (core table $t))
  (core func $spawn-indirect (canon thread.spawn-indirect $start-ty (core table $t)))
  (core func $spawn-ref (canon thread.spawn-ref $start-ty))
  (core func $available-parallelism (canon thread.available-parallelism))
  (core func $yield (canon thread.yield))
  (core instance $core (instantiate $Core (with "" (instance
    (export "spawn-indirect" (func $spawn-indirect))
    (export "spawn-ref" (func $spawn-ref))
    (export "available-parallelism" (func $available-parallelism))
    (export "yield" (func $yield))
    (export "t" (table $t))
  ))))
  (func (export "run") (result u32)
    (canon lift (core func $core "run")))
  (func (export "spawn-null") (result u32)
    (canon lift (core func $core "spawn-null")))
)
(assert_return (invoke "run") (u32.const 66))
(assert_trap (invoke "spawn-null") "uninitialized")
