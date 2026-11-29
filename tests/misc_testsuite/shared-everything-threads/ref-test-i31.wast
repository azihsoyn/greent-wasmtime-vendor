;;! shared_everything_threads = true
;;! gc = true
;;! reference_types = true

;; greent: a shared `i31` is a `(shared eq)`, and neither a struct nor an array.

(module
  (type $s (shared (struct (field i32))))

  (func $i31 (result (ref null (shared any))) (ref.i31_shared (i32.const 1)))
  (func $struct (result (ref null (shared any))) (struct.new $s (i32.const 1)))

  (func (export "i31") (result i32 i32 i32 i32 i32 i32)
    (ref.test (ref (shared any)) (call $i31))
    (ref.test (ref (shared eq)) (call $i31))
    (ref.test (ref (shared i31)) (call $i31))
    (ref.test (ref (shared struct)) (call $i31))
    (ref.test (ref (shared array)) (call $i31))
    (ref.test (ref $s) (call $i31)))

  (func (export "i31-nullable") (result i32 i32)
    (ref.test (ref null (shared eq)) (call $i31))
    (ref.test (ref null (shared struct)) (call $i31)))

  (func (export "struct") (result i32 i32)
    (ref.test (ref (shared eq)) (call $struct))
    (ref.test (ref (shared i31)) (call $struct)))

  (func (export "cast-eq") (result i32)
    (i31.get_u (ref.cast (ref (shared i31)) (ref.cast (ref (shared eq)) (call $i31)))))

  (func (export "cast-struct")
    (drop (ref.cast (ref (shared struct)) (call $i31))))

  (func (export "br-on-cast") (result i32)
    (block $eq (result (ref (shared eq)))
      (br_on_cast $eq (ref null (shared any)) (ref (shared eq)) (call $i31))
      (return (i32.const 0)))
    (drop)
    (i32.const 1)))

(assert_return (invoke "i31")
  (i32.const 1) (i32.const 1) (i32.const 1) (i32.const 0) (i32.const 0) (i32.const 0))
(assert_return (invoke "i31-nullable") (i32.const 1) (i32.const 0))
(assert_return (invoke "struct") (i32.const 1) (i32.const 0))
(assert_return (invoke "cast-eq") (i32.const 1))
(assert_trap (invoke "cast-struct") "cast failure")
(assert_return (invoke "br-on-cast") (i32.const 1))
