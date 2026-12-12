let crt_rounding_ok (quant_int: int) (den: int) (scale: int) (range: int) :
  bool =
  0 < den && 0 < scale && 0 <= quant_int && (((2 * scale) * quant_int) + den) < (range * den)

let crt_divisibility_ok (den: int) (quotient: int) (scale: int) : bool =
  0 < den && 0 <= quotient && (den * quotient) = scale

let crt_rank_budget_ok (rank: int) (f0: int) (scale: int) : bool =
  0 < rank && 0 < f0 && 0 < scale && rank <= (f0 * scale)

let crt_verdict (den: int) (quotient: int) (scale: int) : int =
  if (den * quotient) = scale then 0 else 1

