(* OCaml-DN positive control: the shape `why3 extract -D unfer_ocaml.drv`
   emits for a two-argument integer function with an A1 no-wrap contract. *)
let add (x: int) (y: int) : int = x + y
