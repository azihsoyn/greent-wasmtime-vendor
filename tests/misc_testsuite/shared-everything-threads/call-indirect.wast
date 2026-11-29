;;! shared_everything_threads = true
;;! gc = true
;;! threads = true
;;! reference_types = true
;;! bulk_memory = true
;;! tail_call = true

;; greent: `call_indirect` through a shared table of functions, from shared
;; and unshared functions, with the signature check and the bounds check.

(module
  (type $one (shared (func (result i32))))
  (type $add (shared (func (param i32 i32) (result i32))))
  (type $plain (func (result i32)))
  (table $t shared 4 (ref null (shared func)))
  (table $c shared 2 (ref (shared func)) (ref.func $seven))
  (func $seven (type $one) (i32.const 7))
  (func $sum (type $add) (i32.add (local.get 0) (local.get 1)))
  (elem (table $t) (i32.const 0) (ref null (shared func)) (ref.func $seven) (ref.func $sum))
  (elem declare func $seven)

  (func (export "shared-one") (type $add)
    (call_indirect $t (type $one) (local.get 0)))
  (func (export "shared-add") (param i32 i32 i32) (result i32)
    (call_indirect $t (type $add) (local.get 0) (local.get 1) (local.get 2)))
  (func (export "plain-one") (param i32) (result i32)
    (call_indirect $t (type $one) (local.get 0)))
  (func (export "grown") (param i32) (result i32)
    (drop (table.grow $c (ref.func $seven) (i32.const 1)))
    (call_indirect $c (type $one) (local.get 0)))
  (func (export "tail") (param i32) (result i32)
    (return_call_indirect $t (type $one) (local.get 0))))

(assert_return (invoke "shared-one" (i32.const 0) (i32.const 0)) (i32.const 7))
(assert_return (invoke "plain-one" (i32.const 0)) (i32.const 7))
(assert_return (invoke "shared-add" (i32.const 2) (i32.const 3) (i32.const 1)) (i32.const 5))
(assert_return (invoke "tail" (i32.const 0)) (i32.const 7))
(assert_trap (invoke "plain-one" (i32.const 1)) "indirect call type mismatch")
(assert_trap (invoke "plain-one" (i32.const 2)) "uninitialized element")
(assert_trap (invoke "plain-one" (i32.const 4)) "undefined element")
(assert_return (invoke "grown" (i32.const 2)) (i32.const 7))
(assert_trap (invoke "grown" (i32.const 4)) "undefined element")

;; The table's element type must still be a function reference.
(assert_invalid
  (module
    (type $one (shared (func (result i32))))
    (table shared 1 (ref null (shared any)))
    (func (result i32) (call_indirect (type $one) (i32.const 0))))
  "indirect calls must go through a table with type <= funcref")
