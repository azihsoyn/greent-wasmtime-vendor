;;! shared_everything_threads = true
;;! gc = true
;;! bulk_memory = true
;;! reference_types = true

;; greent: fields and elements of the abstract shared function types.

(module
  (type $f (shared (func (result i32))))
  (type $s (shared (struct
    (field (mut (ref null (shared func))))
    (field (mut (ref null (shared nofunc)))))))
  (type $a (shared (array (mut (ref null (shared func))))))

  (func $seven (type $f) (i32.const 7))
  (elem declare func $seven)

  (func (export "null") (result i32 i32 i32)
    (ref.is_null (struct.get $s 0 (struct.new_default $s)))
    (ref.is_null (struct.get $s 1 (struct.new_default $s)))
    (ref.is_null (array.get $a (array.new_default $a (i32.const 2)) (i32.const 1))))

  (func (export "call-field") (result i32)
    (call_ref $f (ref.cast (ref $f)
      (struct.get $s 0 (struct.new $s (ref.func $seven) (ref.null (shared nofunc)))))))

  (func (export "call-element") (result i32)
    (call_ref $f (ref.cast (ref $f)
      (array.get $a (array.new $a (ref.func $seven) (i32.const 2)) (i32.const 1))))))

(assert_return (invoke "null") (i32.const 1) (i32.const 1) (i32.const 1))
(assert_return (invoke "call-field") (i32.const 7))
(assert_return (invoke "call-element") (i32.const 7))
