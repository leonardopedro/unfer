(* The Why3-side subject for the loop's Float64 candidate. The OCaml spelling of
   Float64 multiplication is `*.`; the front end types the operator by its
   operands, so this and the candidate's `x * y` are the same `MulF64`. *)
let gate (x : float) (y : float) : float = x *. y
