let count (n : int64) : int64 =
  let acc = ref n in
  while !acc > 0 do
    acc := !acc - 1
  done;
  !acc
