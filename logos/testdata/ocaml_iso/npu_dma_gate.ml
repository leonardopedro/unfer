let max_npu_sram : int = 262144

type npu_buffer = {
  size: int;
  offset: int;
  }

let dma_ok (buf: npu_buffer) (bytes: int) : bool =
  buf.offset <= max_npu_sram && bytes <= (max_npu_sram - buf.offset)

let dma_verdict (offset1: int) (bytes: int) : int =
  if offset1 <= max_npu_sram && bytes <= (max_npu_sram - offset1)
  then 0
  else 1

