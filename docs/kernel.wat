;; The two hot loops of the transformer. Row lengths must be a multiple of 16.
;; Rebuild: npx --package=wabt wat2wasm kernel.wat -o kernel.wasm, then base64 it into engine.js.
(module
  (memory (export "memory") 1)

  ;; out[r] = dot(matrix[r], vector)
  (func (export "multiply")
    (param $out i32) (param $matrix i32) (param $vector i32) (param $rows i32) (param $columns i32)
    (local $v i32) (local $end i32)
    (local $a v128) (local $b v128) (local $c v128) (local $d v128)
    (local.set $end (i32.add (local.get $vector) (i32.shl (local.get $columns) (i32.const 2))))
    (loop $row
      (local.set $v (local.get $vector))
      (local.set $a (v128.const f32x4 0 0 0 0))
      (local.set $b (v128.const f32x4 0 0 0 0))
      (local.set $c (v128.const f32x4 0 0 0 0))
      (local.set $d (v128.const f32x4 0 0 0 0))
      (loop $column
        (local.set $a (f32x4.add (local.get $a) (f32x4.mul (v128.load (local.get $matrix)) (v128.load (local.get $v)))))
        (local.set $b (f32x4.add (local.get $b) (f32x4.mul (v128.load offset=16 (local.get $matrix)) (v128.load offset=16 (local.get $v)))))
        (local.set $c (f32x4.add (local.get $c) (f32x4.mul (v128.load offset=32 (local.get $matrix)) (v128.load offset=32 (local.get $v)))))
        (local.set $d (f32x4.add (local.get $d) (f32x4.mul (v128.load offset=48 (local.get $matrix)) (v128.load offset=48 (local.get $v)))))
        (local.set $matrix (i32.add (local.get $matrix) (i32.const 64)))
        (local.set $v (i32.add (local.get $v) (i32.const 64)))
        (br_if $column (i32.lt_u (local.get $v) (local.get $end))))
      (local.set $a (f32x4.add (f32x4.add (local.get $a) (local.get $b)) (f32x4.add (local.get $c) (local.get $d))))
      (f32.store (local.get $out)
        (f32.add
          (f32.add (f32x4.extract_lane 0 (local.get $a)) (f32x4.extract_lane 1 (local.get $a)))
          (f32.add (f32x4.extract_lane 2 (local.get $a)) (f32x4.extract_lane 3 (local.get $a)))))
      (local.set $out (i32.add (local.get $out) (i32.const 4)))
      (br_if $row (local.tee $rows (i32.sub (local.get $rows) (i32.const 1))))))

  ;; out += sum over r of weights[r] * matrix[r]
  (func (export "blend")
    (param $out i32) (param $matrix i32) (param $weights i32) (param $rows i32) (param $columns i32)
    (local $o i32) (local $end i32) (local $w v128)
    (local.set $end (i32.add (local.get $out) (i32.shl (local.get $columns) (i32.const 2))))
    (loop $row
      (local.set $o (local.get $out))
      (local.set $w (v128.load32_splat (local.get $weights)))
      (loop $column
        (v128.store (local.get $o)
          (f32x4.add (v128.load (local.get $o)) (f32x4.mul (local.get $w) (v128.load (local.get $matrix)))))
        (local.set $matrix (i32.add (local.get $matrix) (i32.const 16)))
        (local.set $o (i32.add (local.get $o) (i32.const 16)))
        (br_if $column (i32.lt_u (local.get $o) (local.get $end))))
      (local.set $weights (i32.add (local.get $weights) (i32.const 4)))
      (br_if $row (local.tee $rows (i32.sub (local.get $rows) (i32.const 1)))))))
