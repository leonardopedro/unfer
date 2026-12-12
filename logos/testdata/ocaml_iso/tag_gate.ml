(* The tag-side anchor of the OCaml-DN fragment.

   `authorize_gate.ml` branches on a `bool` (the `Ite` agent) and folds an
   `int list`. This module instead *destructures*: a record projection and a
   finite-tag variant split, both lowered to the net's `Match` agent. The
   unused record field is the point — it has to reach an `Era` rather than a
   dangling wire, which is what a projection of two fields keeps one of. *)

type tag_buffer = {
  size: int;
  width: int;
  }

type tag_verdict =
  | Pass
  | Fail of int

(* Projects `size`; `width` is erased. *)
let buffer_size (buf: tag_buffer) : int =
  buf.size

(* Splits on the constructor tag: `Pass` is tag 0, `Fail` is tag 1. *)
let verdict_code (v: tag_verdict) (fallback: int) : int =
  match v with
  | Pass -> fallback
  | Fail code -> code
