;;! shared_everything_threads = true
;;! gc = true
;;! threads = true
;;! reference_types = true

;; greent: the values the global, table, struct and array atomics return and
;; leave, which the proposal's tests do not check.

(module
  (global $g32 (shared mut i32) (i32.const 10))
  (global $g64 (shared mut i64) (i64.const 10))

  (func (export "g32-rmw") (result i32 i32 i32 i32 i32 i32 i32 i32)
    (global.atomic.rmw.add seqcst $g32 (i32.const 5))      ;; 10 -> 15
    (global.atomic.rmw.sub acqrel $g32 (i32.const 3))      ;; 15 -> 12
    (global.atomic.rmw.and seqcst $g32 (i32.const 6))      ;; 12 -> 4
    (global.atomic.rmw.or seqcst $g32 (i32.const 3))       ;; 4 -> 7
    (global.atomic.rmw.xor seqcst $g32 (i32.const 5))      ;; 7 -> 2
    (global.atomic.rmw.xchg seqcst $g32 (i32.const 9))     ;; 2 -> 9
    (global.atomic.rmw.cmpxchg seqcst $g32 (i32.const 1) (i32.const 0)) ;; 9, no change
    (global.atomic.rmw.cmpxchg seqcst $g32 (i32.const 9) (i32.const 8))) ;; 9 -> 8
  (func (export "g32") (result i32) (global.atomic.get seqcst $g32))

  (func (export "g64-rmw") (result i64 i64 i64)
    (global.atomic.set seqcst $g64 (i64.const 0x1_0000_0000))
    (global.atomic.rmw.add seqcst $g64 (i64.const 1))      ;; 0x1_0000_0000 -> +1
    (global.atomic.rmw.cmpxchg acqrel $g64 (i64.const 0x1_0000_0001) (i64.const -1))
    (global.atomic.get acqrel $g64))

  (global $gref (shared mut (ref null (shared eq))) (ref.null (shared eq)))
  (func (export "gref") (result i32 i32 i32 i32)
    (ref.is_null
      (global.atomic.rmw.xchg seqcst $gref (ref.i31_shared (i32.const 1))))
    (i31.get_s (ref.cast (ref (shared i31))
      (global.atomic.rmw.cmpxchg seqcst $gref (ref.i31_shared (i32.const 1)) (ref.i31_shared (i32.const 2)))))
    (i31.get_s (ref.cast (ref (shared i31))
      (global.atomic.rmw.cmpxchg seqcst $gref (ref.i31_shared (i32.const 7)) (ref.i31_shared (i32.const 3)))))
    (i31.get_s (ref.cast (ref (shared i31)) (global.atomic.get seqcst $gref))))
)

(assert_return (invoke "g32-rmw")
  (i32.const 10) (i32.const 15) (i32.const 12) (i32.const 4)
  (i32.const 7) (i32.const 2) (i32.const 9) (i32.const 9))
(assert_return (invoke "g32") (i32.const 8))
(assert_return (invoke "g64-rmw") (i64.const 0x1_0000_0000) (i64.const 0x1_0000_0001) (i64.const -1))
(assert_return (invoke "gref") (i32.const 1) (i32.const 1) (i32.const 2) (i32.const 2))

(module
  (table $t shared 2 (ref null (shared eq)))
  (func (export "table") (result i32 i32 i32 i32 i32)
    (table.atomic.set seqcst $t (i32.const 1) (ref.i31_shared (i32.const 3)))
    (i31.get_s (ref.cast (ref (shared i31)) (table.atomic.get seqcst $t (i32.const 1))))
    (i31.get_s (ref.cast (ref (shared i31))
      (table.atomic.rmw.xchg seqcst $t (i32.const 1) (ref.i31_shared (i32.const 4)))))
    (i31.get_s (ref.cast (ref (shared i31))
      (table.atomic.rmw.cmpxchg seqcst $t (i32.const 1) (ref.i31_shared (i32.const 4)) (ref.i31_shared (i32.const 5)))))
    (i31.get_s (ref.cast (ref (shared i31))
      (table.atomic.rmw.cmpxchg acqrel $t (i32.const 1) (ref.i31_shared (i32.const 9)) (ref.i31_shared (i32.const 6)))))
    (i31.get_s (ref.cast (ref (shared i31)) (table.atomic.get acqrel $t (i32.const 1)))))
  (func (export "table-null") (result i32)
    (ref.is_null (table.atomic.get seqcst $t (i32.const 0))))
  (func (export "table-oob")
    (drop (table.atomic.get seqcst $t (i32.const 2))))
)

(assert_return (invoke "table") (i32.const 3) (i32.const 3) (i32.const 4) (i32.const 5) (i32.const 5))
(assert_return (invoke "table-null") (i32.const 1))
(assert_trap (invoke "table-oob") "out of bounds table access")

(module
  (type $s (shared (struct
    (field $i8 (mut i8))
    (field $i16 (mut i16))
    (field $i32 (mut i32))
    (field $i64 (mut i64))
    (field $eq (mut (ref null (shared eq)))))))
  (type $a32 (shared (array (mut i32))))
  (type $a8 (shared (array (mut i8))))
  (type $a64 (shared (array (mut i64))))

  (func $new (result (ref $s))
    (struct.new $s (i32.const -1) (i32.const -2) (i32.const 10) (i64.const 20) (ref.null (shared eq))))

  (func (export "struct-packed") (result i32 i32 i32 i32 i32 i32)
    (local $s (ref $s))
    (local.set $s (call $new))
    (struct.atomic.get_s seqcst $s $i8 (local.get $s))
    (struct.atomic.get_u seqcst $s $i8 (local.get $s))
    (struct.atomic.get_s acqrel $s $i16 (local.get $s))
    (struct.atomic.get_u acqrel $s $i16 (local.get $s))
    (struct.atomic.set seqcst $s $i8 (local.get $s) (i32.const 0x1ff))
    (struct.atomic.get_u seqcst $s $i8 (local.get $s))
    (struct.atomic.set seqcst $s $i16 (local.get $s) (i32.const 0x18000))
    (struct.atomic.get_s seqcst $s $i16 (local.get $s)))

  (func (export "struct-rmw") (result i32 i32 i32 i32 i64 i64 i32)
    (local $s (ref $s))
    (local.set $s (call $new))
    (struct.atomic.rmw.add seqcst $s $i32 (local.get $s) (i32.const 5))   ;; 10 -> 15
    (struct.atomic.rmw.xchg seqcst $s $i32 (local.get $s) (i32.const 3))  ;; 15 -> 3
    (struct.atomic.rmw.cmpxchg seqcst $s $i32 (local.get $s) (i32.const 3) (i32.const 4)) ;; 3 -> 4
    (struct.atomic.rmw.cmpxchg acqrel $s $i32 (local.get $s) (i32.const 0) (i32.const 9)) ;; 4, no change
    (struct.atomic.rmw.sub seqcst $s $i64 (local.get $s) (i64.const 1))   ;; 20 -> 19
    (struct.atomic.get seqcst $s $i64 (local.get $s))
    (struct.atomic.get seqcst $s $i32 (local.get $s)))

  (func (export "struct-ref") (result i32 i32 i32)
    (local $s (ref $s))
    (local.set $s (call $new))
    (struct.atomic.set seqcst $s $eq (local.get $s) (ref.i31_shared (i32.const 1)))
    (i31.get_s (ref.cast (ref (shared i31))
      (struct.atomic.rmw.xchg seqcst $s $eq (local.get $s) (ref.i31_shared (i32.const 2)))))
    (i31.get_s (ref.cast (ref (shared i31))
      (struct.atomic.rmw.cmpxchg seqcst $s $eq (local.get $s) (ref.i31_shared (i32.const 2)) (ref.i31_shared (i32.const 3)))))
    (i31.get_s (ref.cast (ref (shared i31)) (struct.atomic.get seqcst $s $eq (local.get $s)))))

  (func (export "struct-null") (result i32)
    (struct.atomic.get seqcst $s $i32 (ref.null $s)))

  (func (export "array") (result i32 i32 i32 i32 i32 i64 i64)
    (local $a (ref $a32)) (local $b (ref $a8)) (local $c (ref $a64))
    (local.set $a (array.new $a32 (i32.const 7) (i32.const 3)))
    (local.set $b (array.new $a8 (i32.const -1) (i32.const 4)))
    (local.set $c (array.new $a64 (i64.const 5) (i32.const 2)))
    (array.atomic.set seqcst $a32 (local.get $a) (i32.const 2) (i32.const 100))
    (array.atomic.rmw.add seqcst $a32 (local.get $a) (i32.const 2) (i32.const 1))  ;; 100 -> 101
    (array.atomic.rmw.or acqrel $a32 (local.get $a) (i32.const 0) (i32.const 8))   ;; 7 -> 15
    (array.atomic.get seqcst $a32 (local.get $a) (i32.const 0))
    (array.atomic.get_s seqcst $a8 (local.get $b) (i32.const 3))
    (array.atomic.get_u seqcst $a8 (local.get $b) (i32.const 3))
    (array.atomic.rmw.xchg seqcst $a64 (local.get $c) (i32.const 1) (i64.const -7))
    (array.atomic.get seqcst $a64 (local.get $c) (i32.const 1)))

  (func (export "array-oob") (result i32)
    (array.atomic.get seqcst $a32 (array.new $a32 (i32.const 0) (i32.const 3)) (i32.const 3)))
)

(assert_return (invoke "struct-packed")
  (i32.const -1) (i32.const 255) (i32.const -2) (i32.const 0xfffe) (i32.const 255) (i32.const -32768))
(assert_return (invoke "struct-rmw")
  (i32.const 10) (i32.const 15) (i32.const 3) (i32.const 4) (i64.const 20) (i64.const 19) (i32.const 4))
(assert_return (invoke "struct-ref") (i32.const 1) (i32.const 2) (i32.const 3))
(assert_trap (invoke "struct-null") "null reference")
(assert_return (invoke "array")
  (i32.const 100) (i32.const 7) (i32.const 15) (i32.const -1) (i32.const 255) (i64.const 5) (i64.const -7))
(assert_trap (invoke "array-oob") "out of bounds array access")
