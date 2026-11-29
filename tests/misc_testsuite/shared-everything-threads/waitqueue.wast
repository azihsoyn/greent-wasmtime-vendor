;;! shared_everything_threads = true
;;! gc = true
;;! threads = true
;;! reference_types = true
;;! multi_memory = true
;;! bulk_memory = true

;; greent: waiter queues within one thread. A wait whose value matches only
;; returns by timing out; cross-thread wakeups are tested by greent's embed
;; tests.

(module
  (type $s (shared (struct (field $i (mut i32)) (field $l (mut i64)) (field $r (mut (ref null (shared eq)))))))
  (type $a (shared (array (mut i32))))
  (type $u (struct (field (mut i32))))

  (global $q (shared (ref (shared waitqueue))) (waitqueue.new))
  (global $g32 (shared mut i32) (i32.const 5))
  (global $g64 (shared mut i64) (i64.const 5))
  (global $gref (shared mut (ref null (shared eq))) (ref.null (shared eq)))
  (global $unshared (mut i32) (i32.const 0))
  (table $t shared 1 (ref null (shared eq)))
  (memory $m 1 1 shared)
  (memory $um 1 1)

  (func (export "notify-none") (result i32)
    (waitqueue.notify (global.get $q) (i32.const 10)))
  (func (export "notify-null") (result i32)
    (waitqueue.notify (ref.null (shared waitqueue)) (i32.const 1)))
  (func (export "wait-null") (result i32)
    (global.wait $g32 (ref.null (shared waitqueue)) (i32.const 5) (i64.const 0)))

  (func (export "global32") (param i32 i64) (result i32)
    (global.wait $g32 (global.get $q) (local.get 0) (local.get 1)))
  (func (export "global64") (param i64 i64) (result i32)
    (global.wait $g64 (global.get $q) (local.get 0) (local.get 1)))
  (func (export "global-ref-null") (param i64) (result i32)
    (global.wait $gref (global.get $q) (ref.null (shared eq)) (local.get 0)))
  (func (export "global-ref-i31") (param i32 i64) (result i32)
    (global.atomic.set seqcst $gref (ref.i31_shared (i32.const 7)))
    (global.wait $gref (global.get $q) (ref.i31_shared (local.get 0)) (local.get 1)))
  (func (export "global-unshared") (result i32)
    (global.wait $unshared (global.get $q) (i32.const 0) (i64.const 0)))

  (func (export "table") (param i64) (result i32)
    (table.wait $t (global.get $q) (i32.const 0) (ref.null (shared eq)) (local.get 0)))
  (func (export "table-oob") (result i32)
    (table.wait $t (global.get $q) (i32.const 1) (ref.null (shared eq)) (i64.const 0)))

  (func (export "memory32") (param i32 i32 i64) (result i32)
    (i32.store $m (i32.const 8) (i32.const 3))
    (memory.wait32 $m (global.get $q) (local.get 0) (local.get 1) (local.get 2)))
  (func (export "memory64") (param i32 i64 i64) (result i32)
    (i64.store $m (i32.const 16) (i64.const 3))
    (memory.wait64 $m (global.get $q) (local.get 0) (local.get 1) (local.get 2)))
  (func (export "memory-unshared") (result i32)
    (memory.wait32 $um (global.get $q) (i32.const 0) (i32.const 0) (i64.const 0)))

  (func (export "struct") (param i32 i64 i64) (result i32 i32 i32)
    (local $s (ref $s))
    (local.set $s (struct.new $s (i32.const 1) (i64.const 2) (ref.null (shared eq))))
    (struct.wait $s $i (local.get $s) (global.get $q) (local.get 0) (local.get 2))
    (struct.wait $s $l (local.get $s) (global.get $q) (local.get 1) (local.get 2))
    (struct.wait $s $r (local.get $s) (global.get $q) (ref.i31_shared (i32.const 0)) (local.get 2)))
  (func (export "struct-null") (result i32)
    (struct.wait $s $i (ref.null $s) (global.get $q) (i32.const 0) (i64.const 0)))

  (func (export "array") (param i32 i32 i64) (result i32)
    (array.wait $a (array.new $a (i32.const 2) (i32.const 4)) (global.get $q)
      (local.get 0) (local.get 1) (local.get 2)))
)

(assert_return (invoke "notify-none") (i32.const 0))
(assert_trap (invoke "notify-null") "null reference")
(assert_trap (invoke "wait-null") "null reference")

;; 1: the value differs; 2: it matches and the timeout passes.
(assert_return (invoke "global32" (i32.const 4) (i64.const -1)) (i32.const 1))
(assert_return (invoke "global32" (i32.const 5) (i64.const 0)) (i32.const 2))
(assert_return (invoke "global32" (i32.const 5) (i64.const 1000)) (i32.const 2))
(assert_return (invoke "global64" (i64.const 6) (i64.const -1)) (i32.const 1))
(assert_return (invoke "global64" (i64.const 5) (i64.const 0)) (i32.const 2))
(assert_return (invoke "global-ref-null" (i64.const 0)) (i32.const 2))
(assert_return (invoke "global-ref-i31" (i32.const 6) (i64.const -1)) (i32.const 1))
(assert_return (invoke "global-ref-i31" (i32.const 7) (i64.const 0)) (i32.const 2))
(assert_trap (invoke "global-unshared") "atomic wait on non-shared memory")

(assert_return (invoke "table" (i64.const 0)) (i32.const 2))
(assert_trap (invoke "table-oob") "out of bounds table access")

(assert_return (invoke "memory32" (i32.const 8) (i32.const 2) (i64.const -1)) (i32.const 1))
(assert_return (invoke "memory32" (i32.const 8) (i32.const 3) (i64.const 0)) (i32.const 2))
(assert_trap (invoke "memory32" (i32.const 9) (i32.const 3) (i64.const 0)) "unaligned atomic")
(assert_trap (invoke "memory32" (i32.const 65536) (i32.const 3) (i64.const 0)) "out of bounds memory access")
(assert_return (invoke "memory64" (i32.const 16) (i64.const 2) (i64.const -1)) (i32.const 1))
(assert_return (invoke "memory64" (i32.const 16) (i64.const 3) (i64.const 0)) (i32.const 2))
(assert_trap (invoke "memory64" (i32.const 12) (i64.const 3) (i64.const 0)) "unaligned atomic")
(assert_trap (invoke "memory-unshared") "atomic wait on non-shared memory")

(assert_return (invoke "struct" (i32.const 0) (i64.const 0) (i64.const 0)) (i32.const 1) (i32.const 1) (i32.const 1))
(assert_return (invoke "struct" (i32.const 1) (i64.const 2) (i64.const 0)) (i32.const 2) (i32.const 2) (i32.const 1))
(assert_trap (invoke "struct-null") "null reference")

(assert_return (invoke "array" (i32.const 3) (i32.const 1) (i64.const -1)) (i32.const 1))
(assert_return (invoke "array" (i32.const 3) (i32.const 2) (i64.const 0)) (i32.const 2))
(assert_trap (invoke "array" (i32.const 4) (i32.const 2) (i64.const 0)) "out of bounds array access")

;; A wait on an unshared struct traps; validation only needs the field to be
;; a waitable type.
(module
  (type $u (struct (field (mut i32))))
  (global $q (shared (ref (shared waitqueue))) (waitqueue.new))
  (func (export "unshared-struct") (result i32)
    (struct.wait $u 0 (struct.new $u (i32.const 0)) (global.get $q) (i32.const 0) (i64.const 0)))
)
(assert_trap (invoke "unshared-struct") "atomic wait on non-shared memory")

;; Waiter queues in tables and element segments.
(module
  (table $qs shared 2 (ref null (shared waitqueue)))
  (elem $e shared (ref null (shared waitqueue)) (item (waitqueue.new)) (item (ref.null (shared waitqueue))))
  (func (export "init") (result i32 i32)
    (table.init $qs $e (i32.const 0) (i32.const 0) (i32.const 2))
    (ref.is_null (table.get $qs (i32.const 0)))
    (ref.is_null (table.get $qs (i32.const 1))))
  (func (export "notify") (result i32)
    (waitqueue.notify (table.get $qs (i32.const 0)) (i32.const 1)))
)
(assert_return (invoke "init") (i32.const 0) (i32.const 1))
(assert_return (invoke "notify") (i32.const 0))

;; Shared functions may only refer to shared data segments; the check happens
;; at compilation, after the data section.
(module
  (memory $m 1 1 shared)
  (data $d shared "\2a")
  (func (export "load") (type $f) (result i32)
    (memory.init $m $d (i32.const 0) (i32.const 0) (i32.const 1))
    (i32.load8_u $m (i32.const 0)))
  (type $f (shared (func (result i32))))
)
(assert_return (invoke "load") (i32.const 42))

(assert_invalid
  (module
    (type $f (shared (func)))
    (memory $m 1 1 shared)
    (func (type $f) (data.drop $d))
    (data $d "x"))
  "shared functions cannot access unshared data segment")
