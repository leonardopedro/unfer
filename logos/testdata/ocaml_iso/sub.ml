(* The declared mismatch: `x - y` against an AustralVM `y - x`. The pair is
   never packaged; it exists so a batch cannot pass by always saying "same". *)
let sub (x: int) (y: int) : int = x - y
