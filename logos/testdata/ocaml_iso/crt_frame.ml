let crt_rounding_ok (quant_int: int) (den: int) (scale: int) (range: int) :
  bool = (((2 * scale) * quant_int) + den) < (range * den)

let crt_divisibility_ok (den: int) (quotient: int) (scale: int) : bool =
  (den * quotient) = scale

let crt_rank_budget_ok (rank: int) (f0: int) (scale: int) : bool =
  rank <= (f0 * scale)

let crt_verdict (den: int) (quotient: int) (scale: int) : int =
  if (den * quotient) = scale then 0 else 1

