let gram_decide (a: int) (b: int) (d: int) (bound: int) : bool =
  if a = 0 && b = 0 && d = 0
  then 0 <= bound
  else
    begin
      if 0 < a && 0 < a * d - b * b
      then 1 < bound
      else (0 <= a * d - b * b && (0 < a || b = 0 && 0 < d)) && 0 < bound end

