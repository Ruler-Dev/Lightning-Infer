# Third-party notices: Infernix Windows release

Infernix is licensed under the Apache License 2.0 (`LICENSE`). The release package also contains or
is built from the components below. Each one's licence text is in the `licenses` folder of the
package, under the file name given here.

## Compiled into the executables

| Component | Origin | Licence | File in `licenses` |
|---|---|---|---|
| NInfer | [Neroued/ninfer](https://github.com/Neroued/ninfer), the engine Infernix is based on | Apache-2.0 | `Infernix-LICENSE.txt` |
| XGrammar (adapted) | [mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar) | Apache-2.0 | `xgrammar-LICENSE.txt`, `xgrammar-NOTICE.txt` |
| DLPack headers (via XGrammar) | [dmlc/dlpack](https://github.com/dmlc/dlpack) | Apache-2.0 | `dlpack-LICENSE.txt` |
| PicoJSON (via XGrammar) | [kazuho/picojson](https://github.com/kazuho/picojson) | BSD-2-Clause | `picojson-LICENSE.txt` |
| Jinja template engine (adapted) | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT; Unicode data under the Unicode licence | `llama-jinja-LICENSE.txt`, `llama-jinja-UNICODE-LICENSE.txt` |
| cpp-httplib | [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) | MIT | `cpp-httplib-LICENSE.txt` |
| JSON for Modern C++ | [nlohmann/json](https://github.com/nlohmann/json) | MIT | `nlohmann-json-LICENSE.txt` |
| spdlog, with its bundled {fmt} | [gabime/spdlog](https://github.com/gabime/spdlog), [fmtlib/fmt](https://github.com/fmtlib/fmt) | MIT | `spdlog-LICENSE.txt`, `fmt-LICENSE.txt` |
| utf8proc | [JuliaStrings/utf8proc](https://github.com/JuliaStrings/utf8proc) | MIT; Unicode data under the Unicode licence | `utf8proc-LICENSE.txt` |
| CUDA runtime (`cudart_static`) | NVIDIA CUDA Toolkit 13 | NVIDIA CUDA Toolkit EULA (the runtime is a redistributable component) | — |

## Shipped as separate DLLs

| DLLs | Component | Licence | File in `licenses` |
|---|---|---|---|
| `avcodec-*.dll`, `avformat-*.dll`, `avutil-*.dll`, `swresample-*.dll`, `swscale-*.dll` | [FFmpeg](https://ffmpeg.org), built by vcpkg without GPL or non-free components | LGPL-2.1-or-later | `FFmpeg-LICENSE.txt` |
| `libcurl.dll` | [curl](https://curl.se) (TLS through Windows Schannel) | curl licence (MIT-style) | `curl-LICENSE.txt` |
| `z.dll` | [zlib](https://zlib.net) | zlib licence | `zlib-LICENSE.txt` |

FFmpeg is used only through its DLLs, unmodified by Infernix, so it can be replaced by another build
of the same FFmpeg major versions. Its corresponding source is published next to the Infernix
release as `ffmpeg-<version>-source.zip`: the FFmpeg source release and the vcpkg port (build
script and patches) that built these DLLs. The FFmpeg source is also available from
[ffmpeg.org](https://ffmpeg.org/download.html).

## Isolated DeepSeek port

The isolated DeepSeek branch adapts GGUF descriptor/shard reading and DeepSeek
configuration validation from `iamwavecut/ninfer-all`, commit
`7c80f1553e41c207eff762073f74822accdc832b`, under Apache-2.0 (the full licence
is the repository `LICENSE`, distributed as `Infernix-LICENSE.txt`). Original
sources: `tools/convert/sources/gguf.py` and `tools/convert/deepseek_v41.py`.
Adapted files: `tools/convert/sources/gguf_file.py` and
`tools/convert/deepseek_v41.py`. Their module notices identify changes: bounded
header-only reads, checked external extents and split identities, and metadata
validation without tensor dependencies. These Python sources are not compiled
into or included in the current Windows binary package. No Strata or ggml
implementation has been imported by this source-only step.

The next isolated branch step also adapts native GGUF format geometry from primary
`src/core/weight.h` and `src/core/weight_view.cpp`, parameter mappings from
`tools/convert/deepseek_v41.py`, and the model config from
`src/models/deepseek_v41/config.h` and `config.cpp`, at the same Apache-2.0 revision.
Lightning-Infer changes preserve existing enum values, add the actual MXFP4 storage
geometry, check ratio/candidate narrowing and Engram extent overflow, use a bounded standard-library
converter, and keep each expert role/table in its original external GGUF extent.
Native files are `src/models/deepseek_v41/config.{h,cpp}`; the converter is
`tools/convert/deepseek_v41_artifact.py`. No Strata source code has been imported.

The same revision's src/models/deepseek_v41/engram.{h,cpp} supplies the Apache-2.0
hash mathematics adapted in src/models/deepseek_v41/engram_hash.{h,cpp}. Changes
make history caller-owned, emit checked layer-local external-table rows, and support
noncommitting evaluation. The expert routing and clamped SwiGLU in
src/ops/moe_gates/moe_gates.cu adapt primary deepseek_v41/kernels.cu; the retained
portable SiLU arithmetic in portable_silu.h comes from primary ops/common/silu.h.
The manifold hyper-connection family in
src/ops/manifold_hyper_connection/manifold_hyper_connection.cu adapts the same
primary kernels.cu coefficient, stream-collapse and residual formulas. It keeps
the semantic BF16 activation seams and uses wider mixed-stream accumulation to
avoid cancellation selecting the wrong side of a BF16 rounding boundary.
These central Ops use native tensor contracts, checked views and unbounded positive
token extents instead of model-local launch APIs. They are not an Engine adapter.

The normalized Engram gate, block-floating activation-rounding conventions,
adjacent-pair tail RoPE and causal-window/compressed/sink MQA mathematics in
src/ops/normalized_key_gate, block_float_round, rotary_tail and sparse_mqa also
adapt that revision's Apache-2.0 deepseek_v41/kernels.cu. They use native checked
tensor contracts, explicit semantic activation seams and caller-owned state.
The new native Engram row service and block composition under
src/models/deepseek_v41/engram_rows.{h,cpp} and engram.{h,cpp} are original
read-only storage and public-Op composition code; they do not import a second
runtime or copy/requantize original table/weight payloads.

src/ops/prefix_topk/prefix_topk.cu adapts the same primary source's Apache-2.0
radix-threshold/scan selection. Native changes use 256 threads, explicit visible
counts and pitched tensor views, support grid-stride token extents and separately
force the last visible candidate block even among earlier +infinity ties.
src/ops/weighted_relu_scores/weighted_relu_scores.cu adapts the primary source's
weighted ReLU index-score formula with explicit prefixes, sequence banks and
candidate masks, using FP64 reductions and native caller-owned output views.

src/ops/latent_compress/latent_compress.cu adapts the same primary source's
causal ratio-1/ratio-2 pooling and RMS formula, using FP64 reductions, explicit
BF16 activation seams and caller-owned tails. Its exact paired FP32 ring writer
has explicit selected source rows rather than owning the committed frontier.
The native CompressorBlock and ExpertBlock compositions under
src/models/deepseek_v41/compressor.{h,cpp} and expert.{h,cpp} are original
public-Op composition code. They borrow stored matrices and caller-owned buffers;
they do not import the upstream executor, repack weights or allocate on execution.

The block decoders under `src/ops/linear/gguf/` adapt MIT-licensed ggml CUDA
arithmetic from the same NInfer revision, whose vendored llama.cpp revision is
`a25c9865fe03c954c93fd755b5d79ae86ba99750`. `third_party/ggml-quants/src/ggml-common.h`
retains the original block layouts, lookup tables and notices. Adaptations replace
runtime dependencies with explicit CPU FP32 and CUDA lane decoding, preserve original
IQ codebooks, and implement MXFP4 with the GGML CPU E8M0 half-scale convention. The
new GGUF Linear/FP32 projection product consumes the decoded FP32 weight and BF16 activation without
weight requantization or activation quantization. The complete MIT license is
`third_party/ggml-quants/LICENSE`, distributed as `ggml-quants-LICENSE.txt`. These
sources are compiled into branch binaries; they are not a complete DeepSeek model runtime.

The original native Model/Program integration in
src/models/deepseek_v41/model.{h,cpp} and program.{h,cpp} composes the above Ops
using the mathematical schedule documented by the same pinned ninfer-all revision's
deepseek_v41/executor.cpp. It does not import that executor, its allocator or its
expert-delivery runtime. The integration preserves the original GGUF records and
uses model-owned binding/segment plans and Program-owned bounded mutable state.

## Not included

- The NVIDIA driver supplies `nvcuda.dll` and `nvml.dll`.
- The Microsoft Visual C++ runtime comes from the Visual C++ Redistributable for Visual Studio
  2015-2026, which Windows usually already has.
- Models are downloaded separately and carry their own licences (see each model card).
