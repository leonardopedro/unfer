let rec mem (x: int) (l: (int) list) : bool =
  match l with
  | [] -> false
  | y :: r -> x = y || mem x r

let rec authorize (grants: (int) list) (required: (int) list) : bool =
  match required with
  | [] -> true
  | x :: rest -> mem x grants && authorize grants rest

let gate_verdict (grants: (int) list) (required: (int) list) : int =
  if authorize grants required then 0 else 1

