;;! gc = true
;;! exceptions = true

;; Small recursive functions, whose calls of themselves may be inlined once.
(module
  (type $list (struct (field i32) (field (ref null $list))))
  (tag $e (param i32))

  (func $fib (export "fib") (param i32) (result i32)
    (if (result i32) (i32.lt_s (local.get 0) (i32.const 2))
      (then (local.get 0))
      (else (i32.add
        (call $fib (i32.sub (local.get 0) (i32.const 1)))
        (call $fib (i32.sub (local.get 0) (i32.const 2)))))))

  ;; References that live across the calls, with an allocation at each level.
  (func $build (param i32) (result (ref null $list))
    (if (result (ref null $list)) (i32.eqz (local.get 0))
      (then (ref.null $list))
      (else (struct.new $list (local.get 0) (call $build (i32.sub (local.get 0) (i32.const 1)))))))
  (func $sum (param (ref null $list)) (result i32)
    (if (result i32) (ref.is_null (local.get 0))
      (then (i32.const 0))
      (else (i32.add
        (struct.get $list 0 (local.get 0))
        (call $sum (struct.get $list 1 (local.get 0)))))))
  (func (export "list") (param i32) (result i32) (call $sum (call $build (local.get 0))))

  ;; An exception thrown at the bottom, caught by a chosen level.
  (func $deep (param $n i32) (param $catch i32) (result i32)
    (if (i32.eqz (local.get $n)) (then (throw $e (i32.const 100))))
    (if (result i32) (i32.eq (local.get $n) (local.get $catch))
      (then
        (i32.add (local.get $n)
          (block $h (result i32)
            (try_table (result i32) (catch $e $h)
              (call $deep (i32.sub (local.get $n) (i32.const 1)) (local.get $catch))))))
      (else
        (i32.add (i32.const 1000)
          (call $deep (i32.sub (local.get $n) (i32.const 1)) (local.get $catch))))))
  (func (export "deep") (param i32 i32) (result i32) (call $deep (local.get 0) (local.get 1)))

  (func $forever (export "forever") (param i32) (result i32)
    (i32.add (i32.const 1) (call $forever (i32.add (local.get 0) (i32.const 1)))))
)

(assert_return (invoke "fib" (i32.const 0)) (i32.const 0))
(assert_return (invoke "fib" (i32.const 1)) (i32.const 1))
(assert_return (invoke "fib" (i32.const 2)) (i32.const 1))
(assert_return (invoke "fib" (i32.const 3)) (i32.const 2))
(assert_return (invoke "fib" (i32.const 20)) (i32.const 6765))
(assert_return (invoke "list" (i32.const 1)) (i32.const 1))
(assert_return (invoke "list" (i32.const 1000)) (i32.const 500500))
(assert_return (invoke "deep" (i32.const 5) (i32.const 5)) (i32.const 105))
(assert_return (invoke "deep" (i32.const 5) (i32.const 2)) (i32.const 3102))
(assert_return (invoke "deep" (i32.const 6) (i32.const 1)) (i32.const 5101))
(assert_exhaustion (invoke "forever" (i32.const 0)) "call stack exhausted")
