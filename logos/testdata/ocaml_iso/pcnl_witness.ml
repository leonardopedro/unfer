let simplex_ok (d: int) (a: int) : bool = 0 < d && 0 <= a && a <= d

let pinsker_gate (d: int) (a: int) (a2: int) (kl_num: int) (kl_den: int) :
  bool =
  (0 < d && (0 <= a && a <= d) && 0 <= a2 && a2 <= d) && (0 < kl_num && 0 < kl_den) && kl_den * (2 * ((a - a2) * (a - a2))) <= d * d * kl_num

