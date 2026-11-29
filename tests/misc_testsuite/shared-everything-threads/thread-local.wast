;;! shared_everything_threads = true
;;! gc = true
;;! threads = true
;;! reference_types = true

;; greent: `thread_local` globals. With one thread per instance they behave as
;; ordinary globals, readable and writable from shared functions.

(module
  (type $f (shared (func (result i32))))
  (global $tl (thread_local mut i32) (i32.const 0))
  (global $tr (thread_local mut (ref null (shared any))) (ref.null (shared any)))
  (func (export "bump") (type $f)
    (global.set $tl (i32.add (global.get $tl) (i32.const 1)))
    (global.get $tl))
  (func (export "ref") (type $f)
    (global.set $tr (ref.i31_shared (i32.const 9)))
    (i31.get_s (ref.cast (ref (shared i31)) (global.get $tr))))
  (export "tl" (global $tl))
)
(assert_return (invoke "bump") (i32.const 1))
(assert_return (invoke "bump") (i32.const 2))
(assert_return (invoke "ref") (i32.const 9))

;; An import must agree on `thread_local`.
(register "m")
(module (import "m" "tl" (global (thread_local mut i32))))
(assert_unlinkable
  (module (import "m" "tl" (global (mut i32))))
  "incompatible import type")
