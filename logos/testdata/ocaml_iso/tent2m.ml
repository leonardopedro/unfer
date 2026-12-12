let tent_mehler_ok (m: int) : bool =
  8 <= m && (m - 6) * m * m * m * m * m <= (m - 1) * (m - 1) * (m - 1) * (m - 1) * (m - 1) * (m - 1)

