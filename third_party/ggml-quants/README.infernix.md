# GGML block layouts and codebooks

src/ggml-common.h is copied from the read-only NInfer reference, commit
7c80f1553e41c207eff762073f74822accdc832b, with newline normalization only.
Its upstream llama.cpp commit is a25c9865fe03c954c93fd755b5d79ae86ba99750.
The original MIT license and source notices are retained.

src/ops/linear/gguf/blocks_cpu.cpp adapts scalar block decoding from that
reference's third_party/ggml-quants/src/ggml-cuda/dequantize.cuh. It replaces
CUDA half conversion, thread indexing and IQ1 GPU codebook packing with CPU
FP32 arithmetic and the corresponding signed CPU codebooks. Q8_0, IQ4_NL
and MXFP4 use direct scalar decoding of the same block layouts.

src/ops/linear/gguf/blocks_cuda.cuh adapts the same reference's CUDA lane decoders
without a ggml runtime. gguf_dispatch.cu consumes these original packed weights in
native Linear, FP32 projection and embedding operations. CPU and CUDA lane decoding
are independently qualified bit-exactly against gguf-py, including actual-file
samples; consumer products have separate FP64 oracles and BF16 storage checks.

This import does not include a GGUF model loader, graph interpreter or ggml runtime.
