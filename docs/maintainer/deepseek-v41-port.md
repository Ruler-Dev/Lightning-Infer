

### October 26, 2026: expert-format inventory and decode candidate checkpoint

The source headers, not the release filename or the complete tensor-format list, decide expert
kernel coverage. A bounded header-only read of the four original 2.00 bpw shards inspected
5,315,776 bytes and 1,008 tensor records. Routed gate/up/down banks are 60 IQ1_M (GGML 29),
42 IQ2_XXS (16), and 18 IQ2_XS (17). All 120 shared-expert banks are Q5_K (13). This matches
the converted artifact's gguf_storage.json. IQ1_M is therefore required by this actual build;
IQ2_S/IQ3_XXS/MXFP4 are not routed-bank types in these files. No model bytes were changed.

The isolated decode candidate now supports IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, Q5_K,
and MXFP4, with tests for 1--6 columns. Original GGUF values and the baseline 64-lane FP32
operation association are retained; no weight requantization is introduced. Compilation/linking
and the host-only seven-format wire/oracle mode pass. The latter does not execute CUDA kernels.
The candidate remains outside public dispatch pending guarded GPU bitwise, FP64, graph,
real-payload, chunk, cross-device and performance checks. No DSpark integration is claimed.

Production Qwen PID 31504 remained active at the 22:24 Europe/Rome check. No GPU run, GPU lock,
model payload read, antivirus change or production binary modification occurred. The initial
split build failed on callback aliases after moving segment state out of Program::Impl; the
qualified retry fixes those aliases. Build evidence: phase4-split-prefetch-build-20261026-2229.log;
the six selected CPU suites pass in 0.48 s. Split/prefill execution is not GPU-qualified.
# DeepSeek-V4.1 branch port

This is the active migration map for the isolated `deepseek` branch, not a claim that
the public DeepSeek Engine is implemented. The implementation and verification contract is
`C:\AI\infernix\DEEPSEEK-BRANCH-PROMPT.md`, revised on 2026-10-26.

User continuation on 2026-10-25 supersedes its Strata comparison gates: no Strata
comparison or benchmark is required. Continue implementation with independent
mathematical oracles, original stored bytes, internal state/graph checks, and
eventual public-Engine prefill/decode measurements. This does not waive numerical
correctness, precision, Qwen protection, branch isolation or resource limits.
Historical Strata references and earlier adverse findings below remain evidence,
not a permission gate or a claim that new comparisons have been run.

## Scope and immutable boundaries

- Base: Lightning-Infer commit `69ef2495d30808366d5fd6c7a4618b8dc67fb3ea`, shared by
  `github/master` and `github/wave8-dflash2`; `wave1` is two commits behind.
- Never merge, rebase, cherry-pick, copy patches, or otherwise transfer this branch's
  changes into any other branch. Only incoming updates from the selected base are allowed.
- Worktree and build: `C:\AI\infernix\deepseek` and its `build-windows`.
  User binaries go only to `C:\AI\infernix\bin-ds41`, never production `bin`.
- Preserve Qwen's public routes, numerical behavior, and performance. All new model
  behavior must be selected by the DeepSeek architecture, not by changing Qwen defaults.
- Preserve stored quantized blocks exactly; do not requantize weights or silently lower
  cache precision. Document semantic activation boundaries and qualify the native
  arithmetic independently; do not make unmeasured cross-engine equivalence claims.
- Do not duplicate the model or Engram weights. Prefer a small native metadata artifact
  with explicit GGUF-backed expert and table extents. Writes above approximately 20 GB
  require separate user approval.
- No recursive deletion. Do not stop another user's process, modify a reference checkout,
  alter antivirus settings, or change the launcher without its separate approval.

## Reference revisions and provenance

The primary port source is `iamwavecut/ninfer-all`, cloned and inspected at
`7c80f1553e41c207eff762073f74822accdc832b` (master, 2026-10-25). The local,
read-only reference checkout is `C:\AI\ninfer-all`; its clean checkout matches that revision.
Do not track a moving master implicitly.

The primary source's root license is Apache-2.0. Its `third_party/ggml-quants` sources
come from llama.cpp commit `a25c9865fe03c954c93fd755b5d79ae86ba99750` under MIT, with
additional changes documented in `third_party/ggml-quants/README.ninfer.md`.
Read full licenses and file notices before copying; retain them and record all imported
files and modifications in Lightning-Infer's third-party notices.

The secondary, numerical and DSpark reference is the read-only
`C:\AI\strata-0.2` checkout. Its DeepSeek code comes from Project Maya, with the MIT
copyright and permission notices in `third_party/project-maya/NOTICE.md` and `LICENSE`.
Source-only GGUF readers, configuration and hash validation are now adapted from the
pinned primary source, with prominent modification notices. GGML block layouts, tables
and CPU/CUDA decoders are now ported under their retained MIT license. No Strata
implementation or complete DeepSeek runtime has been imported.

## Inventory corrections found before porting

The prompt's format estimates are not the actual current pack inventory. Reading only
GGUF metadata from all four explicitly named 2.00 bpw shards confirms:

| Shard | Tensor descriptors | Quantized matrix formats in its header |
|---|---:|---|
| 1 | 42 | IQ1_M, IQ2_XXS |
| 2 | 36 | IQ1_M, IQ2_XXS, IQ2_XS |
| 3 | 34 | IQ1_M, IQ2_XXS, IQ2_XS |
| 4 | 896 | IQ1_M, IQ2_XXS, IQ2_XS, Q5_K, Q8_0; also BF16/F32 |

The first shard also contains integer metadata tensors (GGML types 26 and 27). Do not
interpret those as expert formats or drop their model metadata accidentally.

Strata's current `tensors.txt` has 48,488 expanded records including backbone, Engram,
and drafter. Exact sums of its recorded byte sizes are:

| Format | Expanded records | Stored bytes |
|---|---:|---:|
| IQ1_M | 23,040 | 59,454,259,200 |
| IQ2_XXS | 16,128 | 49,049,763,840 |
| IQ2_XS | 6,912 | 23,569,367,040 |
| IQ4_NL | 2 | 110,595,290,400 |
| MXFP4 | 1,152 | 7,219,445,760 |
| Q5_K | 524 | 5,329,223,680 |
| Q8_0 | 126 | 989,888,512 |
| BF16 | 73 | 413,564,928 |
| F32 | 531 | 179,193,160 |

IQ2_S and IQ3_XXS do not appear in this current pack. Keep the prompt's earlier inventory
as historical input, not a reason to dispatch the wrong decoder. Validate each selected
physical tensor against its actual GGUF descriptor and the pack's offsets, shapes and sizes.

The newer primary source already has GPU dispatch and translation units for IQ2_XS and
IQ3_XXS. Its CPU support predicate includes IQ2_S and IQ3_XXS, but not IQ1_M, IQ2_XXS or
IQ2_XS. It has no MXFP4 linear format. These are source-level findings, not correctness or
performance qualification of the kernels on this machine.

## File-by-file model mapping

The source prefix below is the pinned ninfer-all checkout. Namespace and public include
prefixes change from `ninfer` to `infernix`; mathematical behavior is not changed by renaming.

| Primary source | Lightning-Infer destination | Adaptation and verification |
|---|---|---|
| `src/models/deepseek_v41/config.h` | Same path | DeepSeek-owned geometry and source-layer relationships; compare every field with GGUF and Strata geometry. |
| `src/models/deepseek_v41/config.cpp` | Same path | Preserve architecture/model-type validation, checked dimensions, compression and index source sets. |
| `src/models/deepseek_v41/engram.{h,cpp}` | `src/models/deepseek_v41/engram_hash.{h,cpp}` and model-owned external storage | Immutable checked hash metadata, caller-owned history and layer-local original GGUF rows; neural gating remains a central Op. |
| `src/models/deepseek_v41/model.h` | Same path | Immutable model and weight bindings; replace unavailable generic delivery assumptions with explicit DeepSeek expert records. |
| `src/models/deepseek_v41/model.cpp` | Same path | Bind small tensors and byte-exact native block views; external expert/Engram extents avoid full conversion. |
| `src/models/deepseek_v41/executor.h` | `src/models/deepseek_v41/program/program.h` | Expose state/checkpoint semantics through this fork's Program ownership; do not adopt a second public API. |
| `src/models/deepseek_v41/executor.cpp` | `src/models/deepseek_v41/program/program.cpp` | Port forward mathematics first; retain DeepSeek-only sequence state, then add segments and layer walk in later phases. |
| `src/models/deepseek_v41/kernels.h` | `include/infernix/ops/` | Closed mathematical contracts, not model-local kernel APIs. |
| `src/models/deepseek_v41/kernels.cu` | `src/ops/` | Port attention, compression, indexer, routing, HC and rounding into central families; qualify independently and apply MSVC static-constexpr lambda rule. |
| `src/models/deepseek_v41/sources.cmake` | `src/models/deepseek_v41/program_sources.cmake` | Match this fork's separate loading/runtime target ownership and explicit CUDA::cublas linkage. |
| `src/runtime/engine/deepseek_v41_core.h` | `src/runtime/engine/deepseek_v41_instance.h` plus DeepSeek Program | Adapt immutable construction and request/state responsibilities to current interfaces. |
| `src/runtime/engine/deepseek_v41_core.cpp` | `src/runtime/engine/deepseek_v41_instance.cpp` plus DeepSeek Program | Do not replace shared Engine scheduling or import newer unrelated runtime/public APIs wholesale. |

## Converter, blocks and frontend mapping

| Primary source | Destination / integration point | Required work |
|---|---|---|
| `tools/convert/deepseek_v41.py` | Same path | Port mappings, geometry and Engram gate derivation; emit GGUF references instead of copying expert/table payloads. |
| `tools/convert/gguf_blocks.py` | Same path | Preserve block arithmetic and stored byte interpretation; add the actual missing formats. |
| `tools/convert/sources/gguf.py` | `tools/convert/sources/gguf_file.py` | Adapted header-only reader, checked split identities and integer metadata; leave the existing Qwen dequantizing source unchanged. |
| `tools/convert/sources/gguf_source.py` | Same path where required by recipe | Keep encoded sources distinct from dequantized tensor paths. |
| `tools/convert/templates/deepseek_v41/chat_template.jinja` | Same path | Compare transcription with the GGUF-embedded template and explicit DSML fixtures. |
| `tools/convert/templates/deepseek_v41/generation_config.json` | Same path | DeepSeek-only defaults; no Qwen default changes. |
| `src/models/qwen3_5/frontend/deepseek_output.h` | Same path | Architecture-selected output dialect. |
| `src/models/qwen3_5/frontend/deepseek_output.cpp` | Same path | DSML and reasoning parsing; preserve Qwen's existing parser route exactly. |
| `src/ops/linear/gguf/*` | Same directory | Byte-exact GGML format products, separate source ownership; qualify GPU paths on sm_120a. |
| `src/ops/moe_experts/gguf_expert_cpu*` | DeepSeek expert Op CPU path | Compose the qualified primary-derived CPU block decoders with expert products; full CPU expert execution and AVX2 tuning remain. No Strata implementation has been imported. |
| `third_party/ggml-quants` | Same directory with its license and notices | Preserve source provenance; compile only required bridge dependencies. |

The actual 2.00 backbone requires IQ1_M, IQ2_XXS, IQ2_XS, Q5_K and Q8_0 matrix paths.
Engram needs IQ4_NL row decoding. The separate drafter GGUF header confirms nine MXFP4
expert banks: three layers, each with gate/up/down banks for 128 experts, intermediate 2304
and hidden size 5120. Its remaining matrices comprise 25 Q8_0 and two BF16 descriptors,
plus 42 F32 descriptors. These are stored-format observations, not numerical qualification.
BF16/F32 small tensors must preserve their represented values. Broader upstream support
must not be mistaken for tested support on the target model.

The original Engram file has exactly two IQ4_NL tensors, with shapes
`[384006168, 256]` and `[384016682, 256]` in row-major interpretation. The backbone's
integer tensors contain the complete 129280-entry token map, two 24-entry prime/offset
rows, and two four-entry multiplier rows. Read those small tensors, not the table payload,
when constructing the index.

The backbone also contains the tokenizer's 129280 tokens, token types, 127741 merges,
BOS/EOS/pad IDs and its chat template. This provides a possible local frontend-resource
source without downloading HF files. The Strata pack template differs from the embedded
7423-byte UTF-8 template only by its 147 CRLF line endings. The primary source's
6734-byte template is a separate transcription: test rendered prompts and DSML fixtures,
not just template text, before selecting it.

The tokenizer port also touches the architecture-selected pre-tokenizer branch in
`src/models/qwen3_5/frontend/tokenizer.{h,cpp}` and DeepSeek-only output setup in
`frontend.cpp`. Preserve the existing Qwen split, normalization and added-token rules;
do not replace this shared frontend wholesale with the newer fork.

For CPU misses, Strata's `ds4_iq_cpu.cpp` alone is not a complete source for the actual
backbone: its AVX2 lane omits IQ1_M and IQ2_XS. Inspect `ds4_gg_cpu.cpp`,
`ds4_gguf_cpu.{hpp,cpp}` and their pinned ggml CPU dependencies as well. Their arithmetic
and activation boundaries require independent format and real-shape qualification.

## Integration gaps, not a drop-in copy

The reference executor includes `core/growable_region.h`, `core/vmm.h`,
`core/expert_delivery.h`, `models/expert_profile.h` and
`models/qwen4_exp/ngram_table.h`, which do not exist at those paths in this fork.
Nearest existing owners are `core/vmm_arena.*`, `core/cuda_vmm.h`,
`core/host_memory.*`, `core/direct_read_queue.*`, Qwen4's `expert_store.*`, and its
`program/ngram_volume.*`, `program/host_expert_tier.*` and `program/expert_cache/*`.
Adapt the required physical primitives; do not import the reference fork's whole runtime.

The newer reference Engine core also assumes public `request.h`, `types_fwd.h`,
observability headers, lookup-draft and grammar-mask helpers absent here. This fork instead
owns construction in `runtime/engine/model_instance.*` and `qwen4_exp_instance.*`,
with architecture selection in `runtime/engine/engine.cpp` and `models/registry.*`.
A DeepSeek adapter must preserve the existing public Engine and Qwen variant alternatives.

Native GGML formats are absent from this fork's `core/weight.h`, artifact format mapping,
weight geometry and Python artifact formats. Append explicit formats/layouts without
renumbering or changing existing representations. External file references must remain
owned, bounds-checked artifact resources; do not smuggle paths through untyped weight data.

Phase four/five integration reuses physical transfers and scheduling ideas from
`models/qwen4_exp/segment_map.h`, `program/device_segment.h`,
`program/expert_residency.*`, `program/prefill_walk.*` and the CPU miss-service Op.
DeepSeek's variable expert sizes and exact codecs stay separate from Qwen's NVFP4 arithmetic.

## Qualification sources to port

| Primary test source | Port scope |
|---|---|
| `tests/convert/test_deepseek_v41.py` | Config rejection, Engram bounds and exact stored rows; replace full table copies with external-index fixtures. |
| `tests/convert/test_gguf.py`, `test_gguf_blocks.py` | GGUF descriptors, integer metadata and row/block contracts; preserve the existing converter's Qwen source API. |
| `tests/models/deepseek_v41/test_kernels.cpp` | FP64 oracles for HC, compression, indexer, sparse attention, routing, SwiGLU, Engram and state copies at release geometry. |
| `tests/ops/linear/test_gguf.cpp` | Random finite blocks, exact dequantization and FP64 products after the documented activation boundary. Add all actual backbone and drafter types. |
| `tests/models/qwen3_5/test_deepseek_frontend.cpp`, `tests/fixtures/deepseek_v41/*` | Release pre-tokenization, encoded chat fixtures and streamed DSML/reasoning boundaries; retain existing Qwen fixtures. |

These are sources for future checks, not tests already run in this branch.

## Phase-one evidence and adverse findings

The numerical regression suite passed in
`C:\AI\infernix\lightning-infer-ds4\phase1-qwen-20261025-194546`:

- 5080 plain and MTP: all 256 generated IDs equal their historical references.
- Forward-real: all 254279688 logits-file bytes equal the reference; perplexity 3.6792.
- Single GPU 0 versus split 0,1 at K=28 and 70 numerical SMs: IDs and per-step logits
  hashes are identical in plain and MTP modes.

The first 20-turn production-style conversation completed at 61935 prompt tokens, with
second-half mean 79.3 tok/s (per-turn range 64.6-94.4; peak 140.0 tok/s). Its replies MD5
is `5b1c33a654cf4ec038b1f485cb9a36b3`, not the historical
`fbaab9f68e1bdda381abeb674cd5e99a`. A fresh selected-base run produced byte-identical
reply files and the same new MD5, at the same 61935-token final context. Thus the new
reference is verified for this current workload, not silently substituted for the older
49.5K workload. Both runs read the same clean `src` checkout for their pasted code.

The base second-half decode mean is 81.2 tok/s versus 79.3 on the isolated build (-2.3%).
Across all 20 turns the worst relative decrease is 23.0%; in the second half it is 15.0%
(turn 19). Both warm means fall within section 9.1's 79-90 tok/s band, but this does not
establish speed equality. Startup GPU-1 expert-cache budgets differed (3034 versus 3252
frames), which is a comparability limitation, not proof that the slowdown is noise.

The original cold 50K-step attempt failed: after prefilling 63502 positions the server
reported a layer-28 handoff timeout at the default 1000 ms. The original client did not
reject the streamed error and submitted an unintended second, 125810-token step. Neither
step qualifies as a passed 50K benchmark; the later step's apparent throughput must not be
substituted for the failed first request. Raw evidence remains under
`C:\AI\infernix\lightning-infer-ds4\phase1-performance-20261025-200353`.
The server also reported giving back 64 MiB of expert frames placed in system memory.
No cause or performance attribution to DeepSeek is established: no engine source differs
from the base yet.

The fresh selected-base run also failed at the original 1000-ms handoff setting
(layer 28, HTTP 500). Both builds completed the requested cold step with the user's
existing production value, `--handoff-timeout-ms 1500`, without changing the launcher
or engine. All successful steps contain 63509 prompt tokens and 300 output tokens.
The following measured latency differences remain adverse findings:

| Pair | Selected-base TTFT | Isolated-build TTFT | Conditions |
|---|---:|---:|---|
| First 1500-ms pair | 24.78 s | 32.23 s | Sequential fresh servers |
| Reversed-order repeat | 22.24 s | 50.65 s | Isolated build first |
| Idle pair | 21.49 s | 50.12 s | No other agent reads, writes, tests or builds during either run |

The idle pair is 2955.3 versus 1267.1 prefill tok/s: the latency difference is not
accepted as noise. Each run retains its report and raw server/client logs under
`lightning-infer-ds4/phase1-context-*`; no successful later step replaces the initial
1000-ms failures. The n-gram reading-stage time grew from about 4.5 s on the base to
11.7-32.7 s on the isolated build while read counts (403310) and host-cache hit rate
(43.5%) remained the same. This localizes accumulated time, not its underlying cause.

No Qwen C++/CUDA source was changed. Normalized compile commands match for engine
objects (the five differences among 828 shared commands are Python paths on test
targets). The direct-file and n-gram reader object-code text sections are byte-identical;
the complete executables are not byte-identical. These observations do not close the
end-to-end performance gate. No antivirus or process-policy settings were changed.
A checked wrapper now rejects missing SSE usage instead of submitting another context
step after a failed request; its positive/negative checks passed.

Two earlier verification launches were interrupted by false positives for Epic Online
Services helpers, before producing a numerical result. Only owned test processes were
stopped. The guard now exempts the verified Epic service path, not games; eight classification
checks passed. Their separate failed run directories remain intact.

## Phase-one status and acceptance

Branch creation and isolation checks passed. The isolated Release/sm_120a build completed
with eight jobs at below-normal priority (CUDA 13.3, MSVC 19.44). The CLI, server,
perplexity evaluator and forward-real test link successfully. CMake explicitly selects
Python 3.11 and stages executables under this worktree's `build-windows/bin`.
Qwen numerical checks passed; its prefill performance comparison remains adverse and
unresolved. The user's subsequent explicit instruction is to continue DeepSeek work
without treating that comparison as a blocking gate. Keep the evidence; do not claim
Qwen speed is unchanged or mark incomplete DeepSeek work complete. No DeepSeek inference implementation,
DeepSeek model load, DeepSeek inference correctness/performance claim, phase commit,
or push has occurred.

The mapping and source audit are part of phase one. Before committing that phase, finish
building the CLI, server, perplexity evaluator and forward-real test; run prompt section 9.1:
5080 historical plain/MTP tokens, byte-identical forward logits and perplexity 3.6792,
single-vs-split IDs and per-step logits hashes at 70 SMs, the 20-turn conversation and one
50K prefill step. If the newer base changed a historical reference, regenerate on the
verified base first, retain both results and explain the change rather than accepting it silently.

Use separate run directories and no destructive cleanup. Every GPU run takes and releases
its owned lock and rechecks games, foreign engines, VRAM and power mode. Do not overlap a
build, clone, conversion, or model load with another disk-heavy job.

## Source-only loader preparation (phase two incomplete)

The pinned official HF resources are now in `C:/AI/models/deepseek-v4.1/hf-1017`,
from `deepseek-ai/DeepSeek-V4.1-Flash-1017` revision
`1bae0e1088993b9b82de08f59de5be5a34e42170`. Only `config.json`,
`tokenizer.json` and `tokenizer_config.json` were downloaded (6371369 bytes total);
`source.json` records their revision, sizes and digests. No weights were downloaded.

Implemented, without changing an existing Qwen conversion or runtime route:

- `tools/convert/sources/gguf_file.py`: streamed header reads, checked payload bounds,
  explicit shard ownership and bounded reads of original stored rows. Expert/table
  extents retain the original filename, byte offset and byte length.
- `tools/convert/deepseek_v41.py`: ported HF geometry/GGUF validation and integer
  Engram hash validation; exact per-role expert extents and IQ4_NL row addressing.
  Gate/up/down may have different formats within the same layer.
- The actual model has eight expert-record sizes: 7741440, 8202240, 8663040, 9123840,
  9400320, 9492480, 9861120 and 10229760 bytes. Do not allocate every slot at the largest size.
- New source tests compare all 48488 Strata tensor records with their original GGUF
  intervals, storage types, shapes and complete payload coverage. All 46080 named
  backbone expert-role extents point to the same bytes as Strata. The four integer
  metadata tensors are validated separately; they are not mistaken for weight records.
- The complete Engram token map, multipliers, primes, offsets and compressed padding
  ID equal `engram.bin`. Every HF vocabulary ID (129280 entries) and all 127741 BPE
  merges equal the embedded GGUF data. The embedded template equals Strata after
  newline normalization. This does not yet qualify rendered chat or tokenization.

Padding has distinct roles: official model config and Engram use token 2; HF tokenizer
configuration and the GGUF use EOS token 1 as tokenizer padding. Do not overwrite the
Engram padding ID with tokenizer padding. A unit test protects this separation.

The focused suite consists of 16 synthetic source/geometry tests and four explicitly
enabled local-file tests. It qualifies framing, exact stored bytes/extents and metadata,
NOT block dequantization arithmetic, forward logits, perplexity or inference speed.
Python 3.11 is invoked with `-S -B`: an unrelated installed `tools` package otherwise
shadows this checkout. Initial import and porting syntax/name-resolution errors were
fixed before the final focused run; no global Python installation was changed.

That source-only milestone did not yet produce an artifact. The subsequent native
conversion and typed external storage step is recorded next; a usable inference
executable and the remaining numerical/runtime qualifications are still required.

## Native artifact and external loader implementation

The user explicitly authorized continued DeepSeek implementation despite the retained
Qwen prefill regression. No further Qwen benchmark campaign gates this work.

Implemented after the source-only preparation:

- Ten preserved GGUF numeric formats and `gguf_blocks_v1` in Python and native C++
  framing/geometry. Existing QType and QuantLayout values are unchanged.
- `tools/convert/deepseek_v41_artifact.py`: standalone, standard-library-only native
  converter. The 882 non-expert parameters follow the pinned primary port mapping;
  block matrices are copied exactly, direct vectors/matrices are widened to FP32 as
  in the primary converter, and the Engram gate is the FP32 product of q and k.
- Model-owned `TextConfig` ported from the primary source and typed `GgufStorage`: per-role
  bank shapes, exact row geometry, checked extents, non-overlap, mixed formats, and
  eight actual expert record sizes. All external files remain read-only.
- The artifact has 6440686016 native tensor bytes and about 7.1 MB of frontend/hash/index
  resources. It references 132073390080 expert bytes and 110595290400 Engram bytes in
  the five original GGUF files; neither external weight collection is copied.
- Source identities include file size, bounded header size, a SHA-256 provenance digest
  and an FNV-1a-64 header fingerprint. The native index checks size and the fingerprint
  before use; it does not scan or hash the weight payloads or claim cryptographic
  integrity of them. This is trusted-local-file drift detection.

Reproducible converter invocation (all paths explicit):

```powershell
py -3.11 -S -B -m tools.convert.deepseek_v41_artifact `
  --hf-dir C:\AI\models\deepseek-v4.1\hf-1017 `
  --gguf C:\AI\models\deepseek-v4.1\deepseek-v4.1-flash-IST-DAS-2.00bpw\DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf `
  --engram C:\AI\models\deepseek-v4.1\deepseek-v4.1-flash-shared\DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf `
  --output out/deepseek-v41-flash-ist-das-2.00.infernix
```

Use `--plan` instead of `--output` for header/metadata validation with no output weight
copy. Existing outputs are never overwritten. The artifact writer publishes only
when every declared byte has been written. The converter refuses a native tensor plus
resource plan at or above the approximately 20 GB write budget.

The native reader accepts all 887 objects of the actual artifact; the model-owned
index validates the original file headers, all 15360 expert addresses, both Engram
tables and all eight record sizes. Focused tests also cover preserved format bytes,
complete-row native views, overflow, wrong shapes, overlapping extents and invalid
source identities. The actual-payload Python test compares every byte of all 882
converted tensors against its source import, plus every resource.

Verification completed on 2026-10-25: all 28 focused Python checks passed, with
zero skips, including the complete 6440686016-byte native tensor comparison. Three
native C++ suites passed, including the actual artifact, external headers and expert
geometry. Logs: `phase2-native-artifact-tests-20261025.log` and
`phase2-native-cpp-checks-20261025.log` in the workspace testing directory.

Initial test/import and Windows build integration errors (Python reader class name,
C++ resource handle and missing build environment) were corrected before these checks.
The first local artifact predated the added native header fingerprint; the subsequent
conversion is the loader-qualified artifact named in the command. Both conversions
write less than 13 GB combined; no expert or Engram payload is duplicated.
The verified generated intermediate was removed non-recursively only after checking
its identity and the qualified replacement. Only the 6448048640-byte qualified artifact
is retained; the original model files were never removed or modified.

### Exact block arithmetic qualification

The CPU decoder now supports all ten imported block types, including IQ1_M and MXFP4.
It retains the primary MIT codebooks, decodes scales to FP32 without weight
requantization, accepts unaligned host buffers, and rejects partial blocks or an
incorrect output extent. Its native test covers all 65536 half-scale words, bounds
and source preservation. An isolated Python 3.11 environment supplies gguf-py 0.19.0
and NumPy as a separately maintained mathematical decoder, not the converter under test.

On 2026-10-25, all 13 arithmetic-oracle tests passed with zero skips: 4096 seeded blocks
per format (7733248 FP32 values), plus first/middle/last block samples from the selected
backbone, Engram and DSpark files (10368 FP32 values). Every output bit matched,
including signed zero, half subnormal scales and all 256 MXFP4 exponent bytes. This is
bounded sample coverage of real payloads, not a scan of all quantized model weights.
The first real-source test used the wrong descriptor attribute and was corrected;
all ten synthetic arithmetic tests already passed before that correction. The retained
qualification log is `phase2-gguf-block-oracle-qualified-20261025.log`.

The same 13 bit-exact decoder tests pass with zero skips on both the RTX PRO 4000
and RTX 5080. CUDA uses the same original packed blocks; the independent oracle is
gguf-py, not the CPU implementation under test. The per-device logs are
phase3-gguf-cuda0-blocks-20261025.log and phase3-gguf-cuda1-blocks-20261025.log.

The public Linear, FP32 projection and embedding consumers also pass on both devices.
For each format, six shapes include odd N, K=256/768/5120/2304, T=1/9/33/257,
the actual [2304,5120] and [5120,2304] expert geometries, parent-row-offset views,
and 66049 output jobs across the grid-stride boundary. Linear evaluates 180
policy/shape calls per device against complete FP64 products. FP32 projection checks
each value against the FP32 dot-product error bound and first/middle/last tokens
bit-exactly against single-column calls. Embedding checks BF16 output bits against
independently qualified FP32 decoding. Combined graph capture/replay, input
preservation, output dtype and malformed geometry checks are included. All three
consumers need no transient workspace or hidden weight conversion. Test-harness
assumptions about zero-sized arenas/tensors failed initially and were corrected;
these were setup failures, not passing arithmetic evidence. Qualified logs are
phase3-gguf-consumers-gpu0-qualified-20261025.log and
phase3-gguf-consumers-gpu1-qualified-20261025.log.

The FP32 embedding output is now qualified separately as well: it preserves the
exact decoded FP32 words, instead of rounding through BF16 before the initial
FP32 residual expansion. This matters because the primary DeepSeek embedding does
not have an intermediate BF16 seam. The BF16 output remains available for its own
consumers. All ten formats and graph replay pass both devices in
phase3-final-linear_gguf-gpu0-20261025.log and the corresponding gpu1 log.

These are direct FP32 correctness products, not the required tensor-core prefill
optimization. Shared Linear/projection/embedding wrappers now select these consumers
only for the new GGUF QTypes; old routes are retained, but current Qwen throughput
has not been remeasured. The earlier adverse Qwen comparison remains unresolved.

### Native incremental Engram hashes

The immutable model-side EngramHasher ports primary engram.{h,cpp} mathematics;
callers own the small compressed-token History, including checkpoint/restore policy.
It emits layer-local rows into the two original external GGUF tables, not an
artificial flattened table. The compressed padding ID is never compressed twice.
Peek evaluates a whole token span without committing history; invalid tokens cannot
partially commit history. Constructor checks include complete layer geometry, signed
63-bit product bounds and per-column table ranges. There is no hidden token history.

Both synthetic and actual-artifact native tests pass. Independent full-sequence XOR
oracles cover n-gram orders 2/4/9, two layers, one-shot/incremental/irregular chunking,
peek, continuation, checkpoint restore and invalid metadata/state. The actual
257-token check compares 12336 row addresses and their original 144-byte external
extents. It does not read Engram weight payloads or execute the Engram neural block.

### Central expert gates

The primary sqrt-softplus router and clamped SwiGLU now live in the central MoE
gates family, not a private model CUDA API. The router preserves bias-only selection,
lower-ID exact ties, unbiased score normalization, top-6-of-384 and scale 1.5. The
activation preserves the observable pre-clamp BF16 activation casts, upper-only gate
clamping and two-sided up clamping at 10, with optional grouped input scaling.
Both accept every positive token/row extent through bounded-grid stride loops and
allocate no device memory or workspace.

On both GPUs, nine routing and 26 activation cases pass their independent FP64
formula oracles. Coverage includes the 384-expert target and 128-expert drafter,
512/31/33 expert boundaries, ties, zero routing scale, logits +/-1000, negative and
zero activation scales, pitched columns, partial scale groups, BF16 boundaries,
batch-independent output bits, graph replay, input preservation and guards. The
2304-by-8193 activation covers 18876672 outputs beyond the CUDA grid cap. Worst
criterion ratios are 0.0350527077 for routing and 0.995680063 for activation on
both devices; the activation result is close to its predeclared BF16 rounding
bound, not evidence of a tighter error guarantee. One-column scale slices initially
failed overly strict pitch validation; this implementation defect was fixed without
changing the numerical criteria. Logs: phase3-moe-gates-gpu0-qualified-20261025.log
and phase3-moe-gates-gpu1-qualified-20261025.log. Routing is a direct O(E^2)
correctness implementation; no expert-forward or inference performance is claimed.

### Manifold hyper-connections

The central manifold-hyper-connection family now supplies global residual RMS
coefficient scaling, sigmoid pre/post gates, row softmax and 20-iteration Sinkhorn,
weighted stream collapse/RMS normalization, exact FP32 expansion, and in-place
residual recombination using all old streams. BF16 collapse and final normalization
casts remain explicit semantic activation seams; the optional FP32 normalized
output is exactly the widened BF16 value, not an unrounded alternative. Pitched
normalization input/output and every positive T are supported without workspace.

Fifteen independent FP64 cases pass on both GPUs: S=1..4, H=1/7/1280/5120,
T=1/2/9/17/257/65537, iterations=1/2/20, actual epsilons 1e-20 and 1e-6,
zero residuals, signed mixtures, graph replay, pitched guards, single-column/batch
bit equality and read-only input preservation. The largest release-geometry case
has four 5120-wide streams and 257 columns. Exact expansion and FP32 widening
are checked as words, not only approximately.

The first normalization sweep found a real BF16-seam issue, not a setup failure:
at S=3,H=1280,T=9, an FP32 mixed-stream sum 0.0170288272202 crossed the BF16
midpoint 0.01702880859375 while the exact FP64 sum was 0.017028787794. The final
criterion ratio was 1.01850248708. Mixed-stream products now accumulate wider before
the semantic BF16 cast; the criterion is unchanged. This deliberately does not
promise the primary kernel's FP32 association bits. Whole-model reference agreement
and the performance cost of wider accumulation are still unmeasured.

Final worst criterion ratios on each device are 0.00705645412 (coefficients),
0.497996955 (normalization) and 0.409810749 (residual update), all <=1. The retained
failure/diagnostic logs are phase3-manifold-hc-gpu0-20261025.log and
phase3-manifold-hc-gpu0-diagnostic-20261025.log; passing logs are
phase3-final-manifold_hyper_connection-gpu0-20261025.log and the gpu1 counterpart.

### Native FP32 matrix projections

The public FP32 projection also accepts native contiguous FP32 weights, with FP32
or BF16 activations, parent-row subviews and pitched input/output columns. Original
FP32 words are never narrowed to BF16 or TF32. The fixed column-independent FP32
reduction allocates no workspace and supports capture. It supplies the mathematics
needed by the small exact-widened HC/router matrices, rather than misusing a BF16
projection or introducing a second model runtime. It is a direct correctness route,
not a tuned SGEMM or tensor-core speed claim.

All 18 cases pass each GPU against independent complete FP64 dot products:
HC [24,20480], router [384,5120], K=6144, odd K=33, grid-stride tails, both input
dtypes, graphs, parent offsets, pitched guards, input preservation and bit-exact
single-column/batch equality. Worst ratio is 0.999990761, near the predeclared FP32
rounding bound; this establishes no tighter guarantee. Included gradual-underflow
cases check FP32 subnormal weights, using the necessary absolute rounding term
(K+1)*2^-150 alongside the normal dot-product bound. Passing logs are
phase3-qualified-projection_direct_f32-gpu0-20261025.log and its gpu1 counterpart.

### Integrated build and final checks

The dedicated Release build links both infernix and infernix-serve with the new
native loading helpers and central Ops. Both executable help paths pass. The full
integration rebuild reports existing signed/unsigned comparison warnings from
Qwen text execution; those unrelated sites are not changed. The earlier new-test
int-to-float fill warning is fixed with an explicit float literal. The final
incremental rebuild has no warnings or errors. All four affected GPU suites were
then rerun on each device, with zero skips/failures and the mandatory exclusive
lock/preflight; final logs use phase3-qualified-<suite>-gpu<device>-20261025.log.
Native host codec/hash/geometry/storage checks also pass, including the actual
external file headers, all 15360 expert descriptors and 12336 Engram row addresses.
No model or Engram payload is duplicated, no production executable or launcher is
changed, no complete phase is claimed, and no branch is merged, committed or pushed.

### Engram gate, original rows and block execution

The immutable external Engram row service opens original GGUF files read-only,
without mapping or duplicating the 110 GB tables. Caller-owned bounded workspaces
split 144-byte IQ4_NL rows across aligned 4 KiB blocks, coalesce repeated physical
reads, and handle a partial final block separately. Synthetic tests cover crossing
rows, duplicates, guards, concurrent independent workspaces, invalid requests and
file truncation. Both actual tables pass byte-exact buffered-read oracles for 1594
rows: 1646 unique physical block reads, 6739648 bytes. This measures correctness,
not SSD throughput. Log: phase3-engram-source-rows-20261025.log.

The central normalized-key gate uses explicit BF16 key/value seams, FP64 dot/RMS
reductions, signed square-root sigmoid gating and FP32 residual FMA. All 23 cases
pass each GPU against independent FP64 formulas, including H=5120, four streams,
pitched columns, zero/cancellation/extreme inputs, graph replay, input guards and
single-column/batch identity. Worst criterion ratio is 0.346848996 on both GPUs.
Logs: phase3-engram-gate-gpu0-20261025.log and its gpu1 counterpart.

The immutable native EngramBlock composes public IQ4_NL embedding, stored GGUF
projection and this gate; all mutable buffers/IDs remain caller-owned. Six cases
pass each GPU, including full original layer-1 and layer-14 Q5_K projections
[25600,6144], 108134400 stored bytes each, and 10368 original table bytes per layer
for three hashed tokens. Every projected row uses a complete independent FP64 dot
oracle; decoded BF16 row words are exact. Gate checks use actual represented FP32
projection outputs, so this is stagewise qualification, not a whole-model ideal
arithmetic equivalence claim. Worst ratios: 5.75308644e-05 (projection), 0.368115183
(gate). Combined graph replay, guards and batch independence pass. Logs:
phase3-engram-forward-gpu0-20261025.log and its gpu1 counterpart. Initial test/build
setup issues were repaired before these passing runs; no numerical criterion changed.

### Cache activation rounding and tail RoPE

Central block_float_round supplies the exact represented BF16 values of
E4M3/E8M0 (groups of 32), E2M1/E8M0 (32), and E2M1/E4M3 (16) cache conventions.
An independent FP64 enumerated-codebook oracle checks all 65280 finite BF16 words,
scale boundaries, signed zero, subnormals, ties and overflow bit-exactly. This does
not yet pack the physical cache. rotary_tail supports FP32/BF16 inputs, explicit
BF16 pre-cast and adjacent-pair tail rotation, including inverse rotation. Its
semantic angle is the represented FP32 position*frequency, not an unrounded angle.

All 29 combined cases pass each GPU: D=512,H=64, positions up to 1048575, large
grid-stride cases, pitches, in-place transforms, graphs, guards, read-only inputs
and batch identity. Worst rotary FP64 criterion ratio is 0.995153639, near the
declared rounding bound, not a tighter guarantee. Logs:
phase3-latent-transforms-gpu0-20261025.log and its gpu1 counterpart.

### Sparse MQA and exact ring assignment

Central sparse_mqa attends the causal ring window plus every selected compressed
row, including duplicates and holes, with a sink denominator term. It uses FP64
dot products and online stable softmax, then BF16 storage. Nine attention cases
pass each GPU against an independent offline FP64 softmax, including D=512,H=64,
window 128, selected counts 512/1024, extreme sinks, multiple sequence pitches,
positions up to 1048575, graph replay and batch identity. Five ring-write cases
pass exact-bit oracles, including BF16 NaN payloads and untouched slots. Both
families cover grid-stride tails and read-only/guard preservation.

All 14 cases pass each GPU; worst attention criterion ratio is 0.994008391.
Logs: phase3-sparse-mqa-gpu0-20261026.log and its gpu1 counterpart. The first
integrated test build failed on vector<double>/vector<float> equality in the test;
the typed comparison is fixed, without changing production arithmetic or criteria.
The subsequent build links both apps and all five new test targets successfully.
FP64 correctness routes are not tuned performance claims; no model tok/s follows
from these test durations. No new Strata comparison is run or required.

### Exact prefix top-k and block candidates

The central prefix_topk family selects only a caller-specified visible prefix,
excludes NaN/-infinity, accepts +infinity, treats signed zeros as ties, selects
lower indices among equal scores and emits ascending indices followed by -1.
The block-candidate operation computes per-block maxima into caller-owned scratch,
always retains the final visible block, and selects up to keep-1 other blocks.
The forced-final rule also holds when earlier blocks contain +infinity; this is
explicit rather than relying on a tied artificial +infinity maximum. Mask padding
and invisible scratch are defined, and no hidden allocation or state is used.

All 38 exact cases pass each GPU against independent full CPU reduction/sort
oracles: 21 top-k and 17 candidate cases, including W=524288/top-512,
W=1048576/block-8/keep-2048, T=65537 grid-stride execution, arbitrary counts,
empty prefixes, K greater than W, tie plateaus spanning thread chunks, signed
zeros, subnormals, infinities/NaNs, non-word-aligned masks, pitches, untouched
padding/workspace, read-only inputs, graph reset/replay and batch identity.
Logs: phase3-prefix-selection-gpu0-20261026.log and its gpu1 counterpart.
The first build used the test helper's CUDA-check signature in production code;
it now uses the existing core CUDA_CHECK macro. The corrected integrated build
links the test and both apps. No arithmetic criterion was weakened, no Strata
comparison was run, and no optimized selection/inference performance is claimed.

### Weighted ReLU index scores and native selection composition

Central weighted_relu_scores computes visible-prefix, sequence-specific query/key
scores with the original weighted-ReLU formula. BF16 operands are consumed as
represented, FP32 weight scaling is explicit, and FP64 dot/head reductions precede
the FP32 output seam. Optional candidate bits write -infinity for excluded visible
rows, while invisible rows/padding remain untouched. All workspace/state remains
caller-owned; no second model runtime or Qwen dispatch change is introduced.

All 14 cases pass each GPU: independent complete FP64 dots/head sums, D=128/H=32,
C=2048, signed/zero scales, cancellation at ReLU, zero queries, mixed exponents,
FP32 subnormal weights, positive/negative FP32 storage overflow, three sequence
banks, mask holes, arbitrary prefix lengths, pitched views and grid-stride tails.
Every case also composes the score operation with native prefix_topk and checks
IDs against an independent stable CPU sort of the actual represented FP32 scores.
This is stagewise selection qualification, not proof of identical whole-model
selected indices versus an ideal unrounded computation or another engine.
Combined graph reset/replay, one-column/batch word identity, untouched output,
read-only operands, guards and invalid metadata checks pass.

Worst finite-output criterion ratio is 0.99956971 on both GPUs, close to the
declared FP32 storage bound, not a tighter accuracy guarantee. The finite bound
was not relaxed. Review made the IEEE overflow clause explicit and added two
classification cases before running them; they pass with the existing arithmetic.
Final logs: phase3-index-scores-overflow-gpu0-20261026.log and its gpu1 counterpart.
The earlier 12-case logs remain phase3-index-scores-gpu0-20261026.log and gpu1.

The final dedicated build links both apps and all new GPU test targets without
warnings/errors (phase3-index-scores-overflow-build-20261026.log). The gate,
latent transforms, MQA and original-weight Engram tests pass again on both GPUs
after integrated linking, in phase3-qualified-new-ops-gpu0-20261026.log and gpu1.
FP64 correctness-route costs and full-model throughput are still unmeasured.

The final CLI/server help checks pass with the test runner's runtime PATH
(build-windows/bin, C:/vcpkg/installed/x64-windows/bin and CUDA v13.3/bin).
An initial direct help launch from the unconfigured shell failed before main
with status 0xC0000135 and no output; this is retained, not reported as a passing
standalone launch. Adding those runtime search paths to the child environment
resolves both help launches, without changing the user's environment, launcher
or production binaries. Logs: phase3-index-final-infernix-help-20261026.log
(failed unconfigured launch), phase3-index-final-infernix-help-configured-20261026.log
and phase3-index-final-infernix-serve-help-configured-20261026.log. This is an
isolated build check, not a standalone DeepSeek binary-package qualification.
Formatting checks pass all 23 new Engram/gate/cache/attention/index source/test
files, and git diff --check passes. The GPU lock is released after all runs.

### Continuation on 2026-10-26: compressor and complete individual experts

The continuation deliverable remains one native single-GPU full forward on the
2.00 bpw artifact, original GGUF-backed experts, finite correctly shaped logits
and a sensible first greedy token. This continuation has NOT reached that boundary.
The existing weighted-ReLU/top-k, HC, Engram, gate, rounding and attention evidence
is reused, not rerun as a new qualification campaign. The unfinished compressor
sources dated 00:32 were present beyond the 00:26 handoff evidence and had not
been built or qualified; they are now built and checked as follows.

The central latent_compress Op implements ratio-1 or causal ratio-2 per-feature
softmax pooling, the explicit pooled BF16 cast and RMS-normalized BF16 rows.
FP32 paired-ring assignment copies only caller-selected rows and owns no frontier
or rollback. Immutable native CompressorBlock composes original FP32 projections
with this Op. All state, outputs and scratch remain caller-owned, with no hidden
allocation or runtime weight conversion. Incomplete ratio-2 rows are zero output;
committing completed compressed rows to the eventual index/KV stores is still a
Program responsibility, not implemented by this block.

Twenty-two compressor cases pass on each GPU: independent FP64 pooling/RMS,
exact FP32 ring words including signed zeros/NaN payloads, D=1/33/128/512,
T through 262145 beyond the launch-grid boundary, positions through 1048583,
three sequence banks, pitches, extreme scores, zero/mixed-exponent/subnormal
values, guards, unchanged inputs and graph replay. Native composition includes
original layers 2 and 20 at [512,5120], complete FP64 projection dots, irregular
chunks including odd boundaries, the final committed 16-slot tails, and exact
single-row/batch and chunked/one-shot words. Worst criterion ratios on both GPUs:
projection 0.317502154, pooling/RMS 0.995017349. The latter is near the declared
BF16 storage bound, not evidence of a tighter bound. Projection is checked
independently; pooling consumes actual represented FP32 projection outputs, so
this is stagewise qualification rather than whole-model ideal equivalence.

New immutable native ExpertBlock composes original GGUF gate and up projections,
the qualified clamped SwiGLU and the original down projection. It accepts mixed
formats across roles without concatenating/repacking their stored bytes. Gate/up
products and down output are FP32; pre-clamp and final SwiGLU BF16 seams remain
explicit. There is no q8_1 activation quantization or FP16 sum guard on this direct
FP32 correctness path. Execution borrows caller-owned gate/up, activation and
output buffers; there is no allocation or expert residency policy in the block.
The gate/up products currently use a finite per-token composition to satisfy the
public GGUF projection's contiguous-output contract, not an optimized prefill path.

Ten expert cases pass on each GPU: two synthetic Q8_0 cases (zero T=1 and nonzero
T=17), then original expert 0 at layers 0, 7, 10, 11, 17, 23, 38 and 39. These
cover all eight gate/up/down format-and-record-size combinations in the actual
backbone, with IQ1_M, IQ2_XXS and IQ2_XS, [2304,5120]/[5120,2304] and T=3.
Each test reads the original source extents without writing a weight copy. Packed
rows are decoded with the independently qualified CPU codec, including stored
scales; every projection output is checked against a complete FP64 dot product.
SwiGLU is checked against an independent FP64 formula after its semantic BF16
casts, and down against the actual represented BF16 activation. Graph replay,
single-column/batch identity, finite outputs, guards, malformed metadata and
unchanged weight/input bytes pass. Worst ratios are projection 0.00160749669 and
activation 0.993554021. No routed/shared reduction, whole-MoE equality or full-model
logit claim follows from these individual-expert checks.

Evidence in C:/AI/infernix/lightning-infer-ds4:
phase3-compressor-gpu0-20261026.log and gpu1; phase3-expert-composition-gpu0-20261026.log
and gpu1. Hardware is the RTX PRO 4000 Blackwell / RTX 5080, built Release/sm_120a
with CUDA 13.3 and MSVC 19.44. Every GPU run used the existing exclusive lock and
full process/game/VRAM/power preflight, and released it immediately afterward.
No previously qualified arithmetic suite was rerun. Both applications link with
both new compositions in the isolated build; final build logs are
phase3-compressor-build-fixed-20261026.log and
phase3-expert-composition-build-20261026.log. Builds used eight jobs BelowNormal,
without another disk-heavy job. The first build launch had an incorrectly quoted
MSVC path; the next lacked the vcpkg child environment. Both setup failures remain
in phase3-compressor-build-20261026.log and its env-fixed counterpart. The configured
build then exposed an inconsistent multi-declarator auto deduction in the unfinished
paired-ring CUDA writer; splitting the declarations fixes it. Its failed evidence
is retained in phase3-compressor-build-configured-20261026.log. Numerical tests
passed on their first launches; no acceptance criterion was weakened.
The final formatting check initially rejected alignment of the two split auto
declarations; formatting is corrected, and clang-format --dry-run --Werror passes
all eight new compressor/expert production and test files. git diff --check passes.
That final whitespace-only correction does not invalidate the arithmetic evidence.

No full-model logit or greedy token has been produced. Compressor output transforms,
index/KV store integration, explicit complete Model bindings, the native Program
schedule, routed/shared MoE reduction, bounded GGUF expert delivery and the Engine
adapter remain. Per-call scratch is explicit and bounded by supplied shapes, but
whole-model memory/residency budgets and performance remain unmeasured. There is
no new Qwen performance result: the earlier -2.3% warm-decode and 50.12 vs 21.49 s
prefill findings remain adverse and unresolved. The optional executable-swap
experiment was not started because the requested forward prerequisite is not met.
No model, production bin or launcher was changed; no phase was marked complete,
committed or pushed. Next critical path is explicit Model/Program integration,
not another rerun of these qualified component suites.

### Current completion boundary

The private native Model/Program harness now executes the complete 40-layer model,
including selected original-GGUF experts, and produces finite vocabulary logits and
a sensible first greedy token. This is not a usable public DeepSeek Engine.
Remaining work includes independent FP64 whole-layer recomposition, representative
perplexity/quality qualification, the Program/Engine adapter and frontend, physical
packed context storage, multi-GPU handoff/residency/prefill, DSpark and serving.
There are still no public-Engine DeepSeek prefill/decode measurements. The earlier
adverse Qwen findings remain unresolved. Production binaries and launcher remain
untouched; this branch is never transferred elsewhere. Local verified checkpoints
are now explicitly authorized; no phase is declared complete and no push is made.

### 2026-10-26 continuation: first complete native forward

The user's updated checkpoint rule authorizes a local commit at each verified
milestone, without a push. Commit 3929f556 preserves the 107-file qualified port
before integration; it is not a claim of phase completion. The external handoff
README is outside this worktree and remains a separately retained disk document.

New original integration code is in deepseek_v41/model.{h,cpp} and program.{h,cpp}.
The immutable Model binds every declared logical parameter with checked shapes,
checks A16 activation permissions, validates original GGUF source headers, retains
the Engram hash map and materializes dense weights by explicit contiguous layer
segments. Embeddings belong to segment zero and the head to the last segment.
The mutable Program owns bounded per-layer window/compression/index caches,
compressor tails, per-sequence history, staging and read-only source handles.
The first executor accepts one segment only and explicitly rejects multi-segment
execution: it does not pretend that a handoff already exists. The layer loop
retains global layer/source identities and the segment ownership boundary required
by contract rule 0. Workspace allocation and teardown bind the owning device.

The serial step composes the qualified Ops rather than importing a second runtime:
FP32 embedding/HC streams, Engram at layers 1/14, HC pre/post mixing, window MQA,
latent compression and tails, compressed key/latent RoPE and represented block
rounding, weighted-ReLU index scores, top-k and candidate reuse, grouped attention
output, sqrt-softplus routing, shared SwiGLU and six routed stored experts, final
HC collapse/RMS and vocabulary projection. Attention reads the previous FFN pre
coefficients (stream zero initially); FFN reads the current attention pre coefficients.
Expert contributions are added in selected-route order with the qualified S=1
HC residual update. No expert or Engram table is requantized or copied to another
model artifact. The original GGUF expert records are read in bounded aligned
256 KiB transfers, one selected record staged on the GPU at a time. This is
deliberately synchronous; it is not phase-4 residency or a speed result.

The serial prefill API calls the same stateful token step and returns the last
logits; no layer-walk prefill is claimed. Context caches contain BF16 represented
values after the required rounding, not physical packed FP4/FP8 words. Final
vocabulary logits are FP32 projections (not a subsequent BF16 narrowing); all
reported comparisons and diagnostic scoring use this explicit output seam.
State failures poison the Program until reset, rather than reusing partial caches.

First evidence, phase3-full-forward-gpu0-20261026.log, under the exclusive checked
GPU lock with INFERNIX_NUMERICS_SMS=70:
- Prompt: BOS + "The capital of France is", IDs 0,671,6102,294,8760,344.
  The five lexical pieces and merges were checked against the original tokenizer
  JSON byte-level vocabulary/BPE; the Qwen tokenizer was not silently reused.
- All 240 layer residual traces are finite. Greedy token 11111 is " Paris",
  with FP32 logit 20.6105404. There are 129280 finite vocabulary logits.
- Reset plus irregular 1/2/1/2-token API chunks reproduces all 240 layer hashes
  and every vocabulary FP32 word exactly. This covers odd compression boundaries,
  both Engram layers, and all KV/index/candidate source reuse for this short prefix;
  it does not cover sliding-window wrap or large candidate-pruning populations.
- The complete initial prompt/replay harness took 174.481 s including model load;
  dense device backing is 6440718336 bytes and actual aligned expert reads across
  both passes were 24798855168 bytes. These are diagnostic totals, not serving
  prefill/decode throughput, memory headroom or a final performance budget.

Release/sm_120a builds of the harness, infernix and infernix-serve passed in
phase3-full-forward-build-20261026.log and the refined build log. The harness is
private and is not registered in the public architecture/Engine registry. Existing
component qualifications are reused, not rerun. No new Qwen measurement or
numerical regression result is claimed. Full-layer FP64 recomposition and the
larger quality/state checks remain necessary before closing phase 3.

The refined harness's GPU1 English run has independently reproduced the same
first greedy token/logit. Its diagnostic perplexity over the five prompt lexical
tokens is 59.3815994 (NLL 20.419922); this is retained, not labelled a passing
few-points held-out quality result. No scoring boundary or tolerance was adjusted
to hide it. A representative fixed text and independent layer oracle are still
needed to interpret numerical quality beyond the sensible continuation.

Phase-4 decision (approved 2026-10-26; not implemented): option (a), per-segment VRAM and RAM frame pools
by exact record-size class, with per-layer role offsets/formats retained, one
global byte budget per device/segment and adaptive redistribution between classes.
Independent fixed class budgets could strand memory; VMM chunk slack, spare landing frames and
in-flight demotions must be accounted for. A max-size slot wastes unused tails;
true variable-size suballocation could avoid that tail waste but introduces
fragmentation, relocation and graph/event-lifetime complexity. Reuse Qwen's
admission/publication/retirement ordering, not its single NVFP4 record stride.
PRO 4000 trickle must be budgeted in actual bytes and measured transfer time, not
an unchanged number of experts per layer; pin the source and reserve the matching
destination class until its copy event completes, then publish it. CPU misses and
placement-invariant arithmetic still require explicit qualification. Rule 0's
heterogeneous handoff, MoE offload, prefix cache and split-vs-single 70-SM identity
remain hard completion conditions, not waived by this single-GPU milestone.

Descriptor-only inventory (no model payload scan): exact expert-size classes in
bytes and their layer counts are 7741440:14, 8202240:2, 8663040:9, 9123840:5,
9400320:5, 9492480:3, 9861120:1, 10229760:1. Each layer has 384 experts; inventory
mean is 8598528 bytes. A uniformly populated maximum-size-slot cache would leave
15.9459% of allocated record space unused, or consume 18.9711% more space than
the useful stored records. Actual hot-cache waste depends on class occupancy and
the chosen layer split; these are not measured runtime allocation losses. A
segment instantiates classes of the layers it serves, including borrowed PRO 4000
MoE layers during prefill on the 5080; logical layer ownership does not change.
Class-pool slack must still include I/O alignment, VMM backing granularity and
reserved/in-flight frames. A frame lookup must resolve class/slot to a stable
device descriptor table with per-layer gate/up/down offsets and types, rather
than capturing a movable host-selected weight pointer in a CUDA Graph.

Extended single-segment evidence (the GPUs run separately, never as a split):
- phase3-full-forward-english-gpu1-20261026.log: 32 greedy tokens, 1480 finite
  layer residual traces, 129280 finite FP32 logits at each step; 488.936 s
  including load/diagnostics and 76462571520 aligned original expert bytes read.
  Output: " Paris. In the course of history, the national capital has changed
  more than once. The current capital is Paris. The capital of France is Paris.
  In the". It is readable but repetitive; this is not a quality-equivalence claim.
- phase3-full-forward-italian-gpu0-20261026.log: 32 greedy tokens, 1480 finite
  layer residual traces; 468.968 s and 76463890432 expert bytes read. Original
  byte-level BPE IDs for BOS + "La capitale della Francia è" are
  0,7529,113213,8340,66401,7269. Output: " Parigi. La città è divisa in 20
  distretti. Il fiume Senna attraversa la città. Ci sono 3 aer". The last word
  is deliberately cut by the token limit, not an EOS or an IO failure.
- All 240 common English prompt layer hashes match between GPU0 and GPU1 at
  INFERNIX_NUMERICS_SMS=70, and both produce token 11111/logit 20.6105404.
  This is not a full-vocabulary cross-device byte comparison, and is not the
  required future split-vs-single qualification.
- Diagnostic prompt perplexities: English 59.3815994 / NLL 20.419922, Italian
  351.880694 / NLL 29.3164609, each over five targets after BOS. Neither is
  labelled a passing held-out quality gate. The harness now logs each target's
  loss/probability without changing the scoring span, normalization or acceptance
  conditions; the retained tokenwise diagnostic logs identify their contributions.

Commit d6e7a746 preserves the first native forward milestone. No Engine adapter,
independent full-layer FP64 result, full serving quality/performance or Qwen
regression resolution is implied by these private harness results. The original
Qwen executable-swap experiment remains deferred in favor of forward qualification.

The Model is noncopyable/nonmovable (compile-time assertions in the harness): a
live Program's borrowed Model and parameter identities cannot be invalidated by
moving it. The tokenwise English diagnostic retained the same PPL 59.3815994:
losses for The / capital / of / France / is are respectively 5.0609705,
8.97728322, 0.928133347, 5.04261216, 0.410922788. The high total is not only the
BOS-to-first-word transition; capital and France contribute materially. This
does not establish a composition bug or clear the independent FP64/quality gate.
The Italian tokenwise diagnostic retained PPL 351.880694: La / capitale / della /
Francia / è losses are 8.77159711, 11.0584311, 4.77263505, 3.66735524,
1.04644241. Both diagnostics finished with finite logits and the same first
greedy token as before. Logs are phase3-full-forward-nll-english-gpu0-20261026.log
and phase3-full-forward-nll-italian-gpu0-20261026.log. No scoring target was
discarded. The high-capitale and other conditional losses remain evidence for
the next independent whole-layer recomposition and a predeclared fixed-text
quality experiment; no quality tolerance was loosened and no phase was closed.
Final Release build including the nonmovable-Model assertions passed for the
harness, infernix and infernix-serve in phase3-full-forward-build-final-20261026.log,
without compiler warnings/errors. The final API-lifetime change and test logging
do not change any Op or forward arithmetic. Formatting and git diff --check passed;
all guarded GPU runs exited zero and released their own lock. No public Engine
numerical/performance qualification or phase-3 completion is claimed.

### 2026-10-26: composition and quality investigation

The quality gate remains open. The five-target English/Italian diagnostics above
are retained, not replaced by a changed scoring span or acceptance threshold.
`tests/models/deepseek_v41/prepare_perplexity.py` fixes BOS 0 plus the first 512
ordinary tokens, with every ordinary token scored against the previous position,
without a chat template, EOS, warmup exclusion or prompt truncation after scoring.
The official tokenizer JSON is consumed read-only; the helper records its digest,
source digest, exact IDs and decoded prefix in an external fixture JSON. Corpus
sources are the pinned NInfer perplexity corpus WikiText `wikitext/00.txt` and
source-code `ninfer/00.txt`, not a five-token conversational prompt. The same
official tokenizer independently reproduces both earlier bilingual prompt IDs.

The semantic inspection uses read-only NInfer revision
`7c80f1553e41c207eff762073f74822accdc832b` and the official DeepSeek model at
HF revision `1bae0e1088993b9b82de08f59de5be5a34e42170`, particularly
`inference/model.py`, `inference/kernel.py` and `inference/engram.py` (MIT
license inspected; no source copied into this implementation). Findings:

- Attention scale is `512**-0.5`, with a raw-logit sink in the denominator and
  K=V. The official source does **not** apply a YaRN attention mscale. Adding one
  speculatively would diverge from both references. Window-only layers 0/1 use
  theta 10000 without YaRN; compressed layers use theta 160000, factor 16,
  original context 65536 and beta 32/1. Compressed positions start at each
  compression group first token, not its completion token.
- Compression ratios are 0 for layers 0/1, 2 for 2..19 and 1 for 20..39. KV
  source layers are 2/8/14/20; index sources are 2/8/14/20/24/28/32/36.
- HC collapse uses the preceding sublayer pre mix, not the newly computed one:
  previous FFN into attention, attention into its FFN, final FFN into the head.
  Sinkhorn uses initial row softmax plus epsilon, column normalization, then
  the remaining row/column iterations (20 total). Engram precedes HC at 1/14.
- Routing is sqrt-softplus with correction bias for selection only; normalize
  unbiased top-six scores, scale by 1.5, add the shared expert and clamp routed
  SwiGLU gate above by 10 and up symmetrically by 10. RMS epsilon comes from the
  stored metadata (approximately 1e-20), not a substituted conventional value.

Known numerical differences are not semantic bug fixes: official PyTorch uses
BF16 residual seams and weights expert activations before down projection; this
native route uses FP32 HC residuals/branch sums and weights the down result.
NInfer has q8_1 activation projection seams, absent from the current native GGUF
projection, and a BF16 vocabulary-head output rather than native FP32. Pure
FP64 is therefore a diagnostic reference, not a bitwise target for this route.

The optional Program Audit callback borrows its host spans only for the callback
duration. With no callback it adds no snapshots; with one it synchronizes and
copies full sublayer cutpoints, and is not a serving/performance path. The
forward harness `--audit-boundaries` checks HC coefficients, previous-mix wiring,
semantic BF16 collapse plus normalization and residual recomposition against
FP64 using the existing qualified Op error criteria. `--trace-file=PATH` writes
an exclusive binary cutpoint/logit/route dump. Replay and audit/dump are separate
runs; duplicate dump positions are rejected by the reader.

`tests/models/deepseek_v41/reference_forward.py` can consume the unmodified
NInfer NumPy FP64 forward directly over original GGUF shards and Engram rows.
It pins the reference commit and isolates only the converter GGUFShards class
from an otherwise unnecessary Torch import; no numerical formulas are changed.
An external NPZ contains all layers and logits; comparison reports attention,
Engram and FFN cutpoint errors, route agreement, argmax and NLL differences.
Unlike the local HC boundary oracle, this separately implemented full forward
also checks original-byte loading and complete sublayer composition. Neither
test invokes Strata, which remains prohibited without fresh user approval.

Verified checkpoint (GPU0, 70 SMs): both six-token prompts pass all 480 HC
boundary checks each, with all logits/residuals finite. Worst criterion ratios
are coefficients 0.0112466039, norm 0.497627547, residual 0.497921446 (English),
and 0.0112466039 / 0.497260362 / 0.526276137 (Italian). All 240 layer hashes
per prompt are exactly unchanged from commit 31501724 despite audit snapshots;
the first greedy tokens remain 11111 and 4228. Final Release build passes for
the harness, CLI, server and three sidecar targets, without compiler warnings.
The two earlier integration build failures (test codebook include and MSVC
JSON/string_view overload) were fixed; an explicit exact route-ID float cast
also removes the diagnostic dump conversion warnings.

The independent original-GGUF FP64 runs finish in 495.187 / 472.015 seconds,
with two expert workers and one BLAS thread per worker. Their five-target
English PPL is 58.5095784 (NLL 20.3459524), versus native 59.3815994
(20.4199220); Italian is 345.2953211 (29.2220003), versus native 351.8806935
(29.3164609). All six position argmax IDs agree in each language. Thus the
large short-context PPL is independently reproduced, not established as a native
composition bug. This is not representative held-out quality qualification.

Do not hide drift behind batch norms dominated by the BOS residual: worst
per-token relative L2 is 0.140704324 English and 0.189307128 Italian, both at
layer 8 FFN / position 5; respective cosine minima are 0.990967580 and
0.982090382. Route-set overlaps total 1411/1440 and 1416/1440 selected slots.
Logit RMSE maxima are 0.304137308 and 0.263541791. These accumulated pure-FP64
versus BF16/route-seam discrepancies are diagnostic, not a passed numerical
bound or proven harmless rounding; a full seam-matched layer oracle is still
an open qualification gap. No forward arithmetic was changed speculatively.

Evidence: external phase3-forward-audit-{english,italian}-gpu0-20261026.log,
phase3-fp64-{english,italian}-20261026.log and corresponding comparison logs
(English comparison-per-token). The first 512-target WikiText attempt was
interrupted by the existing guard after 125 scored targets when an Epic online
services installer appeared; its lock was released, no foreign process killed,
and phase3-ppl-wikitext-baseline-gpu0-20261026.log is retained as incomplete.
Its partial PPL 2.021750924 is **not** the requested 512-target result. The
queued code run consequently did not start in that attempt.

The full WikiText retry completed successfully: **PPL 1.95641999**, NLL
343.611530 over all 512 predeclared targets, with 513 finite vocabulary outputs
and 20520 finite layer residual traces. Private diagnostic wall time 7778.578 s;
aligned expert-read counter 1060139457568 bytes. Guard exited zero and released
its lock before the separate code run acquired it. The short-corpus metric is
in a plausible range, but is not directly comparable to the published 1.75 bpw
NInfer WikiText result: quantization, text span, context and arithmetic differ.
No claim of improvement over that result is made. Scoring consumes previous
position logits; all positions 1..512 are retained. At this span no target
requires meaningful compressed top-k pruning, and the last scored prediction
precedes window wrap; long-context/state qualification remains open. Evidence:
phase3-ppl-wikitext-512-gpu0-20261026.log and its fixed-token fixture JSON.

The first code attempt was likewise interrupted by the unmodified guard on the
external Epic installer after 426 scored targets (partial NLL 426.8131924 /
PPL 2.723475719, not a full result). Its log remains intact. The installer had
exited by the subsequent check; only code was restarted from the same fixed
512-target fixture under a fresh checked lock. No process allowlist, source
text, target span or acceptance condition was changed to bypass the interruption.

2026-10-26 evening continuation: Claude confirms the code-only retry was stopped
by the user at 08:11 to use production Qwen, not by a numerical/runtime failure.
Its retained log ends during position 335; no complete 512-target code PPL is
available. Claude removed its stale PID 35968 lock. At 21:16 production Qwen
PID 31504 still owns both GPUs: no GPU tests, payload reads or model process
may run alongside it. Phase 4 can proceed with source work and one BelowNormal
build of at most six jobs. Forward correctness is accepted by the user; no
Strata oracle is requested or authorized. Existing numerical caveats above
remain evidence, not a reason to repeat the completed WikiText qualification.

### Phase 4: first byte-budgeted residency slice (2026-10-26 evening)

The deliverable remains rule 0 in full, not a faster single-GPU side route. This
checkpoint adds opt-in residency to the existing native Program, without changing
the qualified arithmetic or enabling a different public Engine/serving route.
Single-segment construction is still enforced. Two-GPU handoff, CPU miss service,
layer-walk prefill/borrowed MoE, prefix snapshots and 70-SM split identity remain
required and unimplemented here. No production Qwen source is modified.

ExpertClassCache reuses Qwen's unchanged host-only LFRU implementation and saved
state types. Exact-size logical class pools share a byte budget: the backing is
allocated once, and class frames take/coalesce variable extents, never maximum-
size slots. Idle lower-score frames of other classes can yield bytes to a hotter
class. There are no fixed class quotas. This first implementation uses a common
segment clock and strict expert-score admission, not a measured optimal byte-
utility policy. External fragmentation may prevent admission; a failed plan does
not evict anything. Physical compaction, VMM resizing and graph table publication
are not implemented. Captured graphs do not use this new residency yet.

Loading reservations and reader leases count against capacity. Loading bytes are
not visible as ready; serials reject stale publication/ABA reuse. A frame held
by a reader or upload cannot be evicted. Runtime publication waits for the copy
to finish, and the current compute lease remains pinned until the next stream
completion. This is deliberately synchronous, not an asynchronous DMA/event
qualification. Original gate/up/down bytes are cached with 256-byte role offsets;
no weight conversion or activation change is introduced. A miss uses the same
bounded aligned direct-read primitive as the prior GGUF path.

ExpertResidency is Program-owned, device-bound and keyed by a supplied layer
range: (global_layer - begin) * experts + expert. It owns separate host and
device controllers, a fixed device backing, <=8 GiB pinned host blocks and one
landing frame per tier. Nonzero explicit device_bytes/host_bytes budgets
include that tier's landing frame; the remainder serves class frames. A zero
budget disables that resident tier, not the indispensable miss staging frame.
Host auto-planning allocates the largest <=8 GiB blocks, caps useful record bytes,
and checks a 4..8 GiB free reserve (8 GiB default), including a fresh check before
each block. Startup snapshots are not a runtime promise against other programs
allocating memory later. All pinned allocations are forbidden while Qwen runs.

Counts/ranking survive Program reset; warm start is allowed only before first
use. The harness reuses Qwen's state-file format and identity validation with a
DeepSeek-prefixed artifact ID. It restores bounded counts and actually loads
ranked records, protecting already restored keys; it never publishes saved
addresses or claims bytes are resident from a profile alone. Existing Qwen
split/merge state helpers are exercised with segment-local keys.

Harness flags: --expert-device-mib=N, --expert-host-mib=N or
--expert-host-auto, --expert-state-file=PATH, and --profile. Zero budgets
retain the old uncached execution path. Use --replay as the first optional
flag to compare reset/irregular chunks with cold/warm records once GPUs are free.
The cache path is compiled but **not GPU-qualified**, and is not the new default.
The original-byte read-through, logits, layer hashes, hit counters and warm state
need that guarded test before any performance claim or default-path change.

Profiling reports host wall scopes around synchronized attention, shared/routed
expert compute, source reads, uploads, expert waits and layer diagnostics. These
are diagnostic partial scopes, not an exhaustive additive latency ledger: pre-
scope waits, routing/norm/head and optional audit work are not all isolated.
cpu_miss and handoff explicitly report not implemented. No CPU/upload decision
or PRO 4000 trickle budget is inferred from these unmeasured counters. Next-layer
prefetch, asynchronous copies and the measured byte/time-capped slow-link policy
remain the next residency steps, using Qwen's runtime conventions.

Host-only evidence: class-cache test passes five groups, including 20000 seeded
random rounds checking retained byte canaries, nonoverlap, held/in-flight frames,
stale handles, atomic admission failure, class rebalance, byte accounting, RAM
planning/reserve and split/merged warm counts. CTest also passes CPU projection,
DSML and the new OutputSession test: 4/4, no CUDA or model-payload I/O. Release
native harness/server and the isolated fast-kernel target compile with six
BelowNormal jobs. An initial missing weight-view include was fixed; final build
status is tracked in the external log.

Parallel contributions: OutputSession implements preview/commit/discard,
incremental thinking, qualified DSML markers, stop/EOS and atomic fallback with
byte/chunk split tests; its decoder is injected and no Engine registration is
claimed. The IQ2_XS/IQ3_XXS GEMV candidate removes per-block shared-memory decode
barriers and retains the baseline FP32 lane/reduction association. Its independent
original-byte/FP64, baseline-bit, column and graph tests compile but are **not run**.
It is linked only into its test, not public Ops dispatch or Program. IQ1_M and
IQ2_XXS fast experts, MXFP4 and tensor-core prefill GEMM remain pending.

Performance diagnosis is structural, not a measured timing attribution: the
7778.578 s WikiText run read 1060139457568 expert bytes for 513 forward positions
(about 2.066 GB each), without expert reuse, doing serial per-role reads/uploads.
GGUF expert projections currently use generic FP32 scalar decode/dot kernels
with repeated block barriers, **not FP64 expert GEMMs**. Sparse MQA, index scores
and compressor/HC operations do contain FP64 accumulation/reductions. Each layer
also synchronizes and downloads its residual. The external NumPy FP64 oracle
and optional sublayer audit were NOT enabled in the full WikiText run. First
remove repeated source traffic with verified residency and measure these scopes;
then fast exact-byte GEMV/CPU miss decisions and asynchronous lookahead; then
two-GPU segments and GPU-only layer-walk prefill with the PRO's MoE lent to the
5080 and qualified tensor-core math. No 20..28 tok/s or 17K/10..30 s result exists
yet; the target remains unchanged.

Final source build/relink and host regression pass are recorded in external
phase4-final-build-tests-20261026-2152.log (4/4, 0.17 s). The five requested build
targets include server, native forward, cache metadata, OutputSession and isolated
GEMV. The server binary remains in this worktree's build-windows/bin only; no
production binary was copied or replaced. At 21:51 PID 31504 was still active and
gpu.lock absent. All GPU gates and code-512 scoring therefore remain deferred.

## Phase 4 continuation, 2026-10-26 evening: compiled integration, GPU gates pending

This checkpoint supersedes the earlier phase-4 pending list only where stated
below. Production Qwen PID 31504 remained active throughout; no CUDA device was
queried or used, no model payload was loaded, and no GPU lock was acquired.
Only original GGUF headers were read to resolve the actual expert inventory.
The seven-format GEMV candidate checkpoint is local commit 3abe35f2; all new
GPU mathematics remain test-only and disabled in Program/public Ops dispatch.

### Async source service and segment ownership

ExpertPrefetch wraps the existing byte-budgeted class cache with one bounded,
lazy worker per segment and an injected source reader. Ready publication follows
complete original-byte I/O. Demand leases, loading reservations, stale serials,
cancellation and worker errors remain explicit. A process-wide admission gate
allows only one DeepSeek GGUF expert reader at a time across all segments and gives
waiting demands priority over queued predictions. This overlaps one source read
with GPU compute, not multiple competing SSD reads. Prediction uses the next
layer's routes from the previous position; it never replaces exact current
routing. First-position predictions may be empty and usefulness is unmeasured.

ExpertResidency now supplies that reader with original GGUF gate/up/down records
and pinned regions; it still synchronizes staging uploads before publication.
RAM blocks remain <=8 GiB, default reserve 8 GiB (valid range 4..8 GiB); automatic
multi-segment planning divides one global host budget and leaves additional
headroom for transfer rings and landing records. Allocation is not exercised
while Qwen runs. GPU and host class pools/rankings remain segment-owned, with
Qwen split/merge helpers for saved counts and warm-start keys.

Program accepts one DeviceContext per Model DeviceSegment. Carry handoff reuses
Qwen HandoffChannel; larger transfers reuse BulkHandoff without P2P assumptions.
Carry includes residual, HC premix, index top-k and candidate bitmap. Cross-boundary
source imports copy both compressed latent KV and index keys, only newly completed
rows for ratios 1/2. Reset, arbitrary prompt chunks and global warm-state ranges
are composed across segments. The test harness exposes --devices=0,1 and
--layer-split=K; K=24 is an initial test, NOT an optimized/measured split.

ExpertPromotionBudget admits resident promotions by bytes and elapsed copy time
per round, with a CPU-tested nonpreemptive-record policy. The last admitted copy
can exceed the time budget by one record. This is NOT Qwen's final asynchronous
idle trickle: without CPU miss execution, a nonresident expert still uploads to
staging when retention is denied. It does not cap total PRO-link traffic, and
no measured slow-link defaults are enabled. CPU miss/upload selection remains
unimplemented despite the previously qualified AVX2 projection primitives.

### Opt-in layer-walk and borrowed MoE

--layer-walk-prefill stores prompt carries, then walks each layer in causal token
order for attention, compression, Engram and routing. Routed experts are grouped
across that layer's prompt and loaded once, with bounded 128-column compute tiles.
Reduction retains original top-k rank order rather than expert iteration order.
Default execution remains the prior token loop until GPU equivalence passes.
Integer scalar updates use the existing set_i32_scalar Op instead of a stack
upload plus stream synchronization; GPU regression of that composition is pending.

For a split prompt, --prefill-moe-device=1 lends the PRO segment's MoE to the 5080:
BF16 normalized activations/weights cross, shared-expert weights copy once per
layer, original routed records are read/uploaded directly on the worker, and only
the reduced FP32 hidden result returns. Borrowed experts currently use a separate
staging-only reader supporting all classes, NOT the final shared adaptive 5080
resident pool/warm profile. This limitation must be closed for rule 0.

Layer-walk retains O(prompt * hidden * top-k) FP32 routed results plus carries;
17K tokens alone require about 2 GB routed scratch plus about 1.4 GB carries,
before other workspace. Adaptive memory planning/reuse is not implemented.
Attention still runs token-wise inside each layer. Expert compute still uses the
qualified scalar baseline, not the unqualified fast GEMV or tensor-core candidate.
No measured end-to-end speedup is claimed.

### Isolated tensor-core candidate and verification scope

The test-only gguf_prefill archive covers IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS, Q5_K and MXFP4. Three exact TF32 components represent decoded FP32
weights; unsafe exponents use explicit FP32 arithmetic. No weight is silently
requantized. WMMA reassociates sums: baseline bit identity is NOT promised.
The conservative FP64 error bound is intentionally too loose to authorize model
quality or production enablement. Device conformance, quality and performance
remain required before dispatch integration. See its README for the exact scope.

Final Release build of native forward, server, two new CPU targets and both
isolated GPU candidates passes with six BelowNormal jobs. Final log:
phase4-final-build-cpu-20261026-2252.log in the external work directory.
Seven CPU suites pass (0.51 s): prefill planning/promotion budgets, threaded
prefetch, AVX2 projection, DSML frontend, OutputSession, class cache and exact
TF32-decomposition proof. Prefetch's twelve groups also pass 100 consecutive
CTest runs (0.84 s); they cover global source serialization and demand priority.
GEMV --host-only passes all seven byte/oracle formats and basis T=1..6 without
CUDA calls. Earlier integration builds failed on Trace/Audit qualification and
TF32 intrinsic namespace respectively; both compile issues were fixed and the
final integrated build passes. These are host/build gates, not GPU qualification.

The external phase4_gpu_queue.py has CPU-validated listing, binary logit parsing
and comparison helpers. --if-free checks foreign processes first and returned
77 for production Qwen without GPU queries. The manual queue acquires/releases
the existing full guard for each case: cold/warm/reset/persisted-state identity,
complete code-512 PPL, synthetic and original-byte expert GEMV on both GPUs,
TC candidate on both GPUs, split/single/chunk parity at 70 SM, then short/4K
profiling. No job is left waiting or running in the background. Logit records
contain exact FP32 bits and positions; monolithic layer-walk only scores its
last prompt logit, never a falsely reported full-prompt perplexity.

Profiling now exposes segment compute/cache counters, logical handoff bytes/time,
and per-position wall time. Scopes overlap with asynchronous source I/O and are
not an additive percentage breakdown. Layer diagnostic downloads remain enabled
by default; --quiet-layers --no-layer-checks disables them explicitly for timing
only after correctness gates. No timing result exists yet. Code-512 PPL, all new
GPU paths, Engine/server registration, prefix caching, graph integration, final
CPU miss policy, adaptive borrowed pools and final PRO trickle remain pending.
Production Qwen binaries/configuration and model bytes are untouched; no push.

## 2026-10-26: phase 4 CPU service and unified memory checkpoint

CPU/build gate only; GPU qualification is blocked by production Qwen PID 31504.
The canonical AVX2 expert path covers the actual IQ1_M/IQ2_XXS/IQ2_XS routed
records and follows the native 64-lane separate-multiply/add reduction, BF16
rounding, clamped portable SiLU and down projection. A bounded persistent pool
uses at most six workers. The former 32-lane FMA qualification kernel remains
separate. CPU/upload decisions expose configurable PCIe bandwidth, measured CPU
throughput, CPU load, byte/time admission, forced test modes and profile counters.
Initial bandwidths are PC-specific estimates (PRO 3.1 GB/s, 5080 28 GB/s), not
a PCIe benchmark. The implementation computes CPU misses synchronously; it does
not yet overlap independent CPU/GPU experts or provide idle background trickle.

All device caches use the full layer key space with one adaptive class pool and
one byte budget per device. Borrowed prefill uses that same 5080 pool; retained
foreign experts can serve decode through Qwen BulkHandoff without reuploading
their weights. Warm state merges rankings/counts conservatively by maximum,
not by summing duplicate device histories. Every weight upload is accounted in
the byte/time ledger; forced-upload/prefill overrides are explicit counters.

Layer-walk chunk size is derived from current free VRAM, persistent allocations,
worker/owner live-buffer formulas, borrowed shared weights, headroom and an
optional scratch cap. There is no fixed 4K/8K limit. ProgramState captures all
segments, compressed rows, sliding windows, compressor tails, HC carry, Engram
history and route prediction state, for prefix restoration without recomputation.

Build/native link and three new CPU suites pass in
phase4-cpu-service-build-20261026-2336.log (0.72 s total). Synthetic original-byte
full-shape expert K=5120/M=2304/T=1, six BelowNormal CPU workers, one measured
repeat: IQ1_M 13.42 ms, IQ2_XXS 22.25 ms, IQ2_XS 23.02 ms. One-worker values
are 74.02/127.66/129.95 ms; output checksums agree across worker counts. These
are CPU microbenchmarks under active Qwen, not original-model or decode timings.
See phase4-canonical-cpu-timing-20261026-2339.log. Fast GPU candidates remain
test-only. GPU CPU/upload identity, split/prefix/chunk identity, code-512 PPL
and end-to-end profiles remain queued, not passed.

### Prefix cache and first live CPU/upload gate, 23:51

The bounded host PrefixStateCache reuses the common runtime PrefixIndex and
retention ordering, with exact token verification even under forced hash
collisions. Longest-prefix lookup leaves at least one prompt token to score.
CPU tests include refusal without eviction, reuse/LRU ordering, copy failures,
churn and a linear oracle. Ten host suites pass (0.90 s), with native link in
phase4-prefix-native-build-20261026-2345.log. Review corrected the borrowed
decode device guard and made transient frame cleanup device-aware; snapshot
charges now include metadata/slack and honor all segment host reserves.

Production Qwen exited without intervention before 23:44. The full guard then
admitted live GPU tests. On GPU0, all six full-vocabulary logit records remain
bit-identical for baseline, cached/upload-only and forced canonical CPU misses.
The forced CPU run executes 1,440 experts with zero weight uploads: 37.281 s
CPU compute, 1.003 s activation transfers and 29.933 s source read scopes,
78.088 s total versus 114.819 s uncached reference and 98.576 s cached uploads.
These are short-prompt correctness runs including cold reads/model setup, not
a warm autoregressive decode benchmark. Logs: phase4-gpu-20261026-234527.
Split, prefix restoration, new GPU kernels and code-512 remain in progress.

### Public Engine integration and global RAM planning, source gate pending

DeepSeek now has an architecture-specific adapter into the existing common
EngineCore/ResourceManager (one resident lane), not a second scheduler/server.
Causal scoring, strict artifact tokenizer, chat template and DSML OutputSession
are connected to public Engine dispatch. Prefix snapshots use the bounded host
cache above; prefill captures P-1 before its final token, so an identical request
can reuse all but one token. Optional prefix admission failure never suppresses
CUDA errors. Warm state uses the existing exact-identity expert state file helper.
Unsupported speculation, preemption, forced control suffixes, constrained output
and hybrid/persistent prefix modes remain explicit, not silent fallbacks.

INFERNIX_DEEPSEEK_CPU_MISS accepts disabled/automatic/cpu/upload; CPU_WORKERS
is bounded to six. Native options expose CPU_GFLOPS, GPU_GFLOPS, CPU_LOAD,
CPU_MARGIN, CPU_CALIBRATION_INTERVAL and PCIE_BYTES_PER_SECOND. EXPERT_VRAM_BYTES,
PROMOTION_BYTES and PROMOTION_SECONDS support per-segment _0/_1 suffixes, as
do CPU costs and EXPERT_RAM_BYTES. PROFILE=1 emits cumulative, overlapping
attention/shared/routed-GPU/CPU/source/upload/handoff scopes to server stderr;
these are not additive percentages. All names have the INFERNIX_DEEPSEEK_ prefix.
LAYER_WALK_PREFILL and PREFILL_SCRATCH_BYTES control the budgeted native path.
Product binaries stay in bin-ds41; no production launcher/preset is changed.

A second CPU planner centralizes Host RAM across automatic and explicit segment
budgets, including configurations that override only PRO promotion/VRAM limits.
Without this correction the first automatic cache could consume the entire RAM
allowance and starve the 5080 cache. Global reserve and headroom are charged
once, automatic shares are useful-byte weighted, fixed shares are preserved,
and all segments receive final explicit budgets before allocating pinned blocks.
The public memory summary now reports aggregate persistent model/cache, KV/carry
and workspace ownership across segments; temporary prefill peaks are not claimed
as complete historical accounting.

The live K24 split with 1-MiB upload admission forces all 1,440 routed experts to
CPU and remains bit-identical on all six full-vocabulary records: 71.737 s total,
32.441 s CPU compute, 29.348 s source scopes, 0.760 s activation transfers,
1.838 s attention, 0.375 s shared experts and 0.0061 s handoff (514,560 bytes).
There are zero weight uploads and zero admission overrides. This deliberately
forced-miss cold test is not a realistic warm decode speed measurement.

The subsequent GPU kernel queue was correctly blocked before queries by an
independent HyperQwen build at 23:52. It was not stopped or modified. Public
Engine/template compilation and new host-budget/tokenizer tests are the next
source gate; GPU prefix/borrowed-pool/cache-warm-state, kernel candidates,
code-512 perplexity and short/4K profiles remain pending until the full guard
admits them. No push or Strata oracle.

Final source-gate refinement: if any segment uses residency/prefetch, every
segment uses the same source service, including zero-resident-budget segments.
This prevents legacy uncached demand reads from bypassing the shared admission
gate in mixed-budget configurations. A staging-only segment still has no
resident frames. Final rebuild/relink and seven CPU suites pass again (0.50 s),
with seven-format GEMV host checks passing, recorded in
phase4-source-gate-final-20261026-2258.log.

### RAM/VRAM-first initialization (2026-10-27, source gate pending)

The clarified disk contract permits demand reads only for the spill remainder,
not streaming the entire selected-expert working set per position. Startup fills
disjoint tiers: profile-ranked experts go directly through one pinned landing
frame into VRAM, then remaining experts fill Host frames without GPU staging or
evicting previously initialized records. Saved counts rank remaining keys; without
a profile the fallback order distributes capacity across layers. Initial segment
fills cover owned layers only. Borrowed MoE can copy an already resident peer Host
record instead of reopening the GGUF. This does not claim permanent exclusive
placement: later adaptive promotions can duplicate records, and spill remains.

Public Engine initializes these tiers before requests. Unspecified VRAM limits
use currently free memory after persistent Program allocations, less the configured
VRAM reserve and 1 GiB for prompt frames. Explicit zero remains zero. Host planning
retains the shared 4--8 GiB reserve and pinned allocations no larger than 8 GiB.
Native test flag --expert-initialize enables the same initial fill; startup read
bytes/time and subsequent per-position expert spill bytes are logged separately.
These are original-expert direct-read bytes, not total physical Engram disk bytes.

Engram uses read-only mappings of the original file plus a workspace-owned 64 MiB
hot-row cache. Mapping does not pin the 111 GB table; cold rows and OS eviction may
still fault from disk. Its counters measure logical mapped rows, not physical SSD
traffic. GPU runs require short shared-lock leases, disk sampling and a bounded
steady-state expert spill budget; the old zero-cache reference is forbidden.
Archived numerical records can serve as the reference without rerunning it.

The embedded shard chat template is never selected. Chat requires the external
chat_template-ista-20261025.jinja through --chat-template; token IDs/raw encoding
remain usable without a configured chat template. Vision/mmproj is still a
required dedicated phase after speed work, not implemented by this adapter.

Latest steering supersedes the earlier 4--8 GiB reserve: DeepSeek now leaves at
least 16 GiB available for the PC, including native test defaults and per-segment
budgets. Pure planner tests still exercise smaller hypothetical reserves. Engram
hot-row capacity in Program is calculated from the same Host ledger and context
working-set bound (conservative cold-start share 1/64 of usable RAM), then removed
before expert pin planning. Only segments owning an Engram layer receive a cache.
ENGRAM_HOT_BYTES (native --engram-hot-mib) forces the total byte allowance, including
zero. Measured hit/miss and mapped-row counters are exposed. Automatic marginal
rebalancing using measured misses/bytes saved is not yet implemented or qualified;
the cold-start fraction is explicitly not a measured optimal allocation.

Rebuild of server, native forward and public Engine smoke passes with BelowNormal
four-job compilation. All 15 selected CPU suites pass (1.24 s), including tokenizer,
Engine options/scoring/sampling, frontend execution, shared Host budgets, original
Engram mapped-row bytes and cache isolation, class planning, peer RAM reuse and
the prior canonical/memory/prefix/routing-policy gates. Two first-run test defects
were corrected: tokenizer fixture omitted required added_tokens_decoder; failed
source attempts must still count after separating zero-I/O peer RAM copies. Log:
phase4-engine-build-20261027-16g.log. This is a CPU/build checkpoint, not GPU
qualification of the new initial fill, borrowed pools, layer-walk or public Engine.
Qwen has GPU priority again; no process or production binary is changed.

### Post-allocation RAM budget correction, 2026-10-27

The first initialized split attempt loaded the 6.44 GB model in 4.179 s but
stopped before its first token: the global automatic Host shares had become
rigid limits before subsequent persistent CUDA allocations. No new perplexity
or logit result was produced; the run released its GPU lock. Evidence:
phase4-resident-20261027-005940/split.log.

Automatically planned shares now remain soft upper bounds. Allocate resident
GPU frames before measuring available Host RAM, shrink automatic Host shares
against current availability with 128 MiB allocation slack, and recheck each
at-most-8-GiB pinned block. Never grow a share or spend the 16 GiB PC reserve.
Explicit user budgets remain strict. Profile diagnostics report the planned
and allocated Host/device capacities plus actual available RAM per segment.
Planner contraction/cap tests and all 15 selected CPU suites pass (1.35 s),
with server/native/Engine smoke compilation in
phase4-engine-build-20261027-final.log. This validates the source/planner, not
successful real-size pinning or a new GPU forward; that retry remains required.

### ISTA frontend and serving CPU gate, 2026-10-27

Chat now follows the external 2026-10-25 ISTA template: thinking defaults on,
Medium maps to 62, developer maps to system, preserve_thinking is the inverse
of drop_thinking, and tool-result ordering is performed by that template.
Numeric effort 1--100 is supported through chat_template_kwargs.reasoning_effort
(integer or canonical numeric string). The wire top-level effort remains the
existing named enum; no Qwen wire semantics are widened. GenerationService enables
numeric kwargs only for DeepseekV41ForCausalLM, for generation and token counting.
Empty kwargs objects from ordinary serving translation are accepted.

The real template uses dict(mapping, keyword=value), previously absent from the
interpreter. TemplateRenderOptions enables that constructor only for DeepSeek;
default rendering is unchanged. Tests cover shallow copy, ordered override,
key/value pairs, malformed input and text-origin/literal-span preservation.

The existing artifact has tokenizer resources and authoritative EOS=1 metadata,
but no generation_config.json. Use the validated component EOS in that case and
the engine's declared SamplingPreset defaults; these are not asserted to be an
official release sampling preset. Never fall back to the old embedded template.
The new artifact frontend CPU test reads metadata/tokenizer resources only, not
model weights: actual artifact + ISTA rendering + serving translation succeed
(35 chat tokens, 5 raw tokens, BOS=0/EOS=1), including numeric effort and default
empty kwargs. No CUDA initialization is involved.

Build/CPU evidence: phase4-engine-build-20261027-serving-final.log, all 20 selected
CPU suites pass in 2.02 s, including unchanged Qwen template and OpenAI/Anthropic
schema regressions; 118 independent ISTA byte cases also pass. An earlier Python
oracle run failed on Windows cp1252 pipe encoding; rerunning with PYTHONUTF8=1
passes, without changing Windows settings or unrelated tests. Server/public Engine
GPU execution, resident pinning and full phase-4 numerical gates remain separate.

### Bounded speed qualification preparation, 2026-10-27

The current deliverable remains split K24 resident correctness against all six archived
logit records, then GPU-qualified decode kernels and public Engine throughput. Qwen has
GPU priority. No streaming reference, approximate routing or Strata oracle is used.

The standalone original-GGUF candidate now reuses each decoded weight for T=2..6
while preserving the canonical 64-lane RN accumulation. T=1 is unchanged. The test
driver selects formats/cases before CUDA and covers actual up/down dimensions for
each T=1..6. Actual expert inventory remains IQ1_M/IQ2_XXS/IQ2_XS plus shared Q5_K;
other supported formats are additional coverage. This is not yet a promoted kernel.

Program exposes per-segment RAM/VRAM class occupancy separately from hot-path stats.
Profile boundaries report exact frame bytes, resident/loading experts and used/capacity
bytes; the allocator remains byte-budgeted, not maximum-size padded frames. CPU tests
check leased payload counts against the class report.

A new public Engine harness keeps one resident initialization and prefix cache across
short/4096-ID requests or supplied conversations, records token intervals, phase wall
times and weighted second-half decode rate. CPU list/validation opens no artifact and
uses no CUDA. Synthetic 10-turn prefix fixtures are attribution only, not a realistic
conversation A/B. Expert source bytes are logical GGUF demand bytes, not physical SSD
traffic; scopes overlap and first-turn totals can include initial fill.

BelowNormal four-job build passes for server/native/profile/candidate targets. All 23
selected CPU suites pass in 2.38 s, including three bounded GEMV host/inventory gates.
Harness validates four short/4K turns (context4104) and ten prefix turns (context298)
without CUDA. Evidence: phase4-speed-build-20261027.log. GPU execution, real pinning,
new split logits, throughput, code PPL512 and kernel speed remain unqualified here.

### Per-phase profile accounting, 2026-10-27

Profile-enabled Engine runs now emit cumulative snapshots after initialization,
prefill and request completion, plus monotonic decode-only expert source byte
checkpoints after each computed decode step. This separates fill/prefill from
decode I/O without changing model arithmetic. Phase scopes remain overlapping.
RAM hit rates have explicit demand/ready counters: a ready hit excludes peer
copy accesses and demand that waited for pending SSD prefetch. Existing CPU
barrier/peer tests verify these cases. Neither diagnostic work nor counter locks
are added when profiling is disabled. The external report differences snapshots
per turn, keeps physical SSD traffic separate, and uses N-1 decode intervals.

Server/native/profile rebuild passes; all 23 selected CPU suites pass in 1.80 s
(phase4-speed-hit-build-20261027.log). Synthetic report/checkpoint parser gate
passes without CUDA. GPU correctness and throughput are still pending.

## 2026-10-27: bounded resident retry and measured exact GEMV promotion

- Initial K24/70-SM fill completed: 14,559 experts; 125,180,510,208 original-file bytes; 534.211 s. Automatic tiers retained the 16-GiB Host reserve. This is startup I/O, not decode throughput.
- The first interrupted run exposed a measurement bug: native per-position spill included prompt scoring but the external guard treated it as decode. Native telemetry now labels prefill/decode explicitly; the guard still requires initialized residency, rejects missing phases, enforces the unchanged steady-decode limit and retains the physical-disk watchdog. A first-token-only test reports decode as unmeasured, never zero bytes/token. Completed logit records are flushed before spill telemetry.
- GPU qualification used original GGUF gate/down bytes for IQ1_M, IQ2_XXS, IQ2_XS and shared Q5_K, T=1..6, on both GPUs: 96 original-byte cases plus 48 smoke cases passed independent FP64 bounds, public/baseline bitwise checks, graph replay, guards and column seams. All 49 output groups were cross-device bit-identical.
- Warm reused-weight T=1 candidate/baseline ratios: IQ1_M 0.800..0.936; IQ2_XS 0.734..0.836; Q5_K down 0.920..0.927. IQ2_XXS T=1 and Q5_K gate are not promoted. T=2..6 measured ratios were 0.261..0.718 across the four actual formats and both devices. These microbenchmarks are not end-to-end speed claims.
- Exact promotion is opt-in and DeepSeek-only: native test flag `--expert-fast`, Engine environment `INFERNIX_DEEPSEEK_FAST_EXPERTS=1`. Selection is restricted to the measured 2304x5120/5120x2304 shapes, formats and widths; all other cases retain public projection dispatch. Qwen dispatch remains unchanged. Expert gate/up still use single-column projections; multi-column reuse currently benefits the down projection only.
- Optional native `--expert-state-checkpoint-per-step` requires `--expert-state-file` and initialized residency; checkpoints retain exact routing-frequency state before a resource stop. This is recovery, not cache-biased routing.
- Evidence: external `phase4-fast-20261027-030834` through `phase4-fast-20261027-031155`; resident attempt `phase4-resident-20261027-025739`. Full six-record integrated parity and public-Engine decode profiling remain required after the integration build.

### Integrated qualification, 03:33

- Commit `86e547df` built BelowNormal with four jobs; all 23 selected CPU tests passed in 1.77 s. The integrated opt-in GEMV route then matched all six archived full-vocabulary records bitwise at K24/70 SM; reset/irregular-chunk replay also matched every traced layer and readout. Greedy token 11111 is unchanged (Paris).
- Run `phase4-resident-20261027-032015`: initial fill 14,562 experts / 125,207,642,112 source bytes / 680.703 s; six prompt positions 33.658 s. Net post-initialization expert reads 807,022,592 bytes across prompt plus replay, not decode. This correctness run requested only its first greedy token and therefore has zero measured decode steps, not a measured zero-SSD decode rate.
- After replay, tiers were: PRO4000 VRAM 2,161 ready experts / 17,890,467,840 bytes, RAM 6,545 / 54,326,661,120; RTX5080 VRAM 1,172 / 10,627,522,560, RAM 4,157 / 37,842,370,560. Capacities differ from ready occupancy and should not be confused with it.
- Across both six-position passes: 1,381 CPU misses (1,374 forced by promotion-budget exhaustion), CPU compute 22.955 s, CPU transfers 0.862 s, attention 3.379 s, shared experts 0.700 s, routed GPU compute 0.750 s, handoff 0.00842 s / 1,029,120 bytes. Source/upload totals include startup and are not steady-state costs. These host-wall scopes can overlap.
- A single public Engine instance is queued for short repeated prompts followed by 4K repeated prompts, with initialized residency, prefix cache and phase deltas. Claude authorized a dedicated 40-minute lease for this run; other guard defaults remain 20 minutes. CPU-only sidecar work now targets exact canonical block dequantization, the measured dominant compute path; no approximate routing or deferred experts are introduced.

### Public layer-walk blocker and relocation regression

The first public profile initialized its resident Engine once (643.767 s), then rejected the first six-token prefill before decode: the borrowed PRO4000 shared expert copied its packed bytes to the 5080 but changed only `Weight::qdata`, leaving `Weight::payload` on the original device. The original-contiguous-GGUF validator correctly rejected that mixed-parent view. No throughput is inferred from the failed request.

The borrow path now copies the parent payload and rebases both parent and packed pointer while preserving the packed offset. The new pure Host helper rejects undersized/null/misaligned destinations and invalid parent bounds; the existing prefill-memory CPU test covers preservation of metadata and nonzero packed offsets. The selected four-job BelowNormal build and all 23 CPU tests passed (1.45 s). GPU layer-walk qualification is still pending the next shared-lock window. No stored model bytes or quantized arithmetic change.

### 2026-10-27 04:10 — exact CPU miss block acceleration

The resident K24 profile identified CPU miss compute as the dominant measured native scope (22.955 s across two six-position passes). Add a DeepSeek-only opt-in block decoder, selected outside the block loop, for IQ1_M/IQ2_XXS/IQ2_XS. AVX2 decoding preserves canonical projection reduction order and uses no FMA/reassociation. Defaults and Qwen are unchanged. Native flag: --cpu-fast-blocks. Engine: INFERNIX_DEEPSEEK_CPU_FAST_BLOCKS=1, with per-segment overrides.

Qualification: 205,539 block cases, exhaustive half headers, independent field oracle, original decoder bitwise checks, seams/nonfinite cases; full projection/expert tests cover both paths. BelowNormal four-job integration build and 24/24 selected CPU tests pass (2.53 s).

Synthetic full expert ABBA, K5120/M2304/T1, six workers: baseline/fast averages IQ1_M 13.5706/1.972385 ms (6.88x), IQ2_XXS 23.17405/1.65632 ms (13.99x), IQ2_XS 23.90015/1.94694 ms (12.28x). Output checksums match in every arm. These are CPU expert microbenchmarks, not end-to-end token rates. Logs: phase4-cpu-expert-{a1,b1,b2,a2}-20261027.log and phase4-speed-cpu-fast-build-20261027.log in the external evidence directory.

Public Engine short/4K GPU qualification with borrowed-parent relocation plus the fast CPU flag remains pending; no throughput claim yet.

### 2026-10-27 04:24 — first public Engine resident decode rates

Evidence: external phase4-engine-profile-20261027-041034/engine.log. K24 split, 70 SM, measured fast GPU projections and exact fast CPU blocks enabled, one initialization (609.214 s), initialized RAM/VRAM. Borrowed shared-GGUF relocation now executes successfully. Two six-token prompts each generate four IDs [11111,16,660,270], measuring three decode intervals: cold 1.128475 tok/s, 14.138195 s prefill, 2.658456 s decode; repeated warm 5.533321 tok/s, 1.083639 s prefill, 0.542170 s decode. No prefix tokens reused (zero in this small fixture), so this is cache warming, not prefix reuse evidence or a realistic multi-turn benchmark.

Whole-request tier fractions: VRAM 663/1865 (35.55%) -> 1744/1865 (93.51%); RAM ready before demand 459/1202 (38.19%) -> 121/121 (100%). Cold decode logical GGUF reads 475,328,512 B/3 intervals; warm decode 0 B. These are logical source bytes, not physical SSD bytes. Cold prefill logical reads 2,210,443,264 B; warm prefill zero. Warm decode scopes: CPU 0.213643 s, CPU transfer 0.009221 s, attention 0.116929 s, routed GPU 0.073063 s, shared 0.018576 s, expert upload 0.000716 s. Scopes overlap. Warm handoff 0.416562 s/1,179,993,216 B is whole-request including prefill shared-weight borrowing, not decode-only.

The GPU guard stopped before 4K after retroactively reading the first cold decode checkpoint. Unlike its native per-step branch, the Engine checkpoint branch had not implemented the documented three-step warmup. External guard now exempts exactly those first three computed decode steps; the 64 MiB/token limit remains unchanged afterward, and missing a checkpoint at the warmup boundary fails closed. Eleven CPU guard regressions pass, including replay of the actual archived run. Public 4K and realistic multi-turn measurements remain pending; do not call this a complete performance phase.

### 2026-10-27 — opt-in attention operation attribution

Add INFERNIX_DEEPSEEK_PROFILE_ATTENTION_OPS=1 (native --profile-attention-ops), which enables existing host profiling boundaries and records reused CUDA event pairs around attention projections, normalization/RoPE, compressor, indexer/weighted ReLU/candidate/top-k, sparse MQA and output projection/post. No per-operation synchronization is introduced. Events are collected after the existing whole-attention synchronization. Stream elapsed durations can include host enqueue gaps and nested scopes (indexer_total includes its children); they are not exclusive kernel timings or a speed optimization. Default-off route allocates no events and executes the same callables. Disabled execution, nesting and exception propagation are checked by the CPU Engine adapter test. GPU timing/call-count qualification is pending a short reserved run.

Also print each actual prefill chunk plan (budget/fixed bytes/bytes per column/capacity) before execution. A six-token Engine request reporting max_chunk=5 does not by itself prove memory limits because the Engine may slice the last token separately. Do not change reserves or claim a planner bug until this telemetry and the call chain establish it. The 4K retry in phase4-engine-profile-20261027-042428 was stopped prudentially at 04:42:38 after high ongoing source I/O; no completed 4K decode/prefill rate is available. Warm short repeat reproduced 5.521545 tok/s with unchanged IDs.

### 2026-10-27 05:00 — attention stream attribution qualified

phase4-engine-profile-20261027-044925 finishes exit 0, one Engine/fill544.055 s, unchanged greedy IDs [11111,16,660,270] in both requests, context4100. Instrumented warm decode5.299404 tok/s, 0.566101 s/3intervals; this is not an A/B comparison against the uninstrumented5.52-5.53 tok/s runs. The profiler records expected120calls for each per-layer op (40layers x3decode),24indexer calls,12compressor calls and3candidate calls. Warm logical expert source reads0B, RAM-ready100%.

Summed across devices, GPU stream ms/token: output_a7.018773;query_a6.436960;output_b6.260651;query_b5.680267;kv_projection4.161696 (dense total29.558347);sparse_mqa4.687787;input_norm2.205696;window_write1.854453;indexer_total1.202325;compressor0.506923. Indexer child scopes include weighted_relu_scores0.280352,topk0.085312,candidate0.013867 and must not be added again to indexer_total. Whole attention host wall44.217333ms/token. Stream events include host enqueue gaps; they do not establish pure kernel time. Primary measured attention target is dense projections/dispatch, not weighted ReLU alone. CPU misses0.198405s/122experts over3tokens (~1.626ms/expert); decode handoff0.032534s/7,200,000B.

Observed planner capacities: PRO4000 9292->9273columns;5080 3348->3340columns (worker budget822,063,104->819,965,952B;fixed24,330,240B;238,208B/column). max_chunk5 on the short workload is the Engine's prefix-capture5+1 slicing, not a capacity bound. Independent source audit confirms auto pool reserves H+1GiB and the prefill planner retains H, leaving frame scratch rather than double-subtracting allocated memory. No headroom change is justified by this evidence. 4K remains unmeasured due to the prior prudent I/O stop; source/Engram/physical-process bytes need separate attribution.

Original GGUF header-only inventory identifies dense query_a[1280,5120] and kv[512,5120] asQ8_0;query_b[32768,1280],output_a groups[1024,4096],output_b[5120,8192] asQ5_K. Dense-shape candidate qualification is a separate next gate; do not extrapolate expert-shape benchmarks.

### 2026-10-27 05:14 — dense original-byte candidate gate

- Extended the private exact register projection to Q8_0; public/Qwen dispatch remains unchanged. CPU suite 24/24 passes (2.73 s), including exhaustive signed-code/half-header host probes.
- Both 70-SM devices pass 22 GPU cases: Q8 smoke T=1..6 plus five actual dense matrices at T=1 per device. All six dump groups are bit-identical across GPUs; independent FP64, baseline/public bitwise, graph replay, column seams, guards and original-byte preservation pass. Logs: external phase4-dense-20261027-051146 and -051211.
- Candidate/baseline median ratios (PRO / 5080): Q8 query_a 0.214544 / 0.341785; Q8 KV 0.389509 / 0.354039; Q5 query_b 0.901832 / 0.883845; Q5 output_b 0.938568 / 0.927171. Q5 output_a-group 0.956793 / 1.001700 is not a reliable two-device win and is not selected. Seven paired alternating samples of 64 launches use warm reused weights; these are microseconds per projection, not end-to-end token rates.
- Dense model dispatch is not promoted by this milestone; any integration stays DeepSeek-only, opt-in and limited to measured T=1 shapes.

### 2026-10-27 05:28 — opt-in dense integration

- ProgramOptions.fast_dense (default false), native --dense-fast and Engine INFERNIX_DEEPSEEK_FAST_DENSE=1 select only the four measured Q8 query_a/KV and Q5 query_b/output_b T=1 shapes and exact attention role names. Q5 output_a and every other role/type/shape retain the public dispatch; no Qwen path changes.
- Build retry passes all 24 CPU tests in 2.37 s; the first build caught a Tensor accessor typo, fixed before GPU execution. Native split K24/70 SM with --dense-fast, --expert-fast and --cpu-fast-blocks passes all six archived full-vocabulary records bitwise plus reset/irregular-chunk replay. External evidence: phase4-resident-20261027-051728, elapsed 660.140 s including initialization.
- Initial source reads 125180510208 B; post-fill prefill/replay 807022592 B. No computed decode interval in this correctness run, so decode B/token remains NOT_MEASURED here. CPU expert compute is 2.296854 s over 1412 exact calls; this is not a decode-throughput measurement. Lock released.

### 2026-10-27 05:33 — private grouped output_a candidate

- The next measured attention target is eight independent Q5_K output_a projections per layer. A private grouped kernel preserves each row's exact lane association/RN non-FMA FP32 arithmetic while selecting the corresponding one of eight input columns in one launch. Only [8*1024,4096] Q5_K is accepted; full payload/overlap/bounds checks include every group. Public and Model dispatch remain unchanged.
- Both devices pass original-byte FP64/public/baseline, all-group graph replay, guard/validation and immutable weight tests; 32768 output bytes are cross-GPU bit-identical. CPU suite 24/24 passes in 2.73 s. Warm medians for eight public launches versus one candidate: PRO 156.092499 -> 91.155502 us, 5080 114.880005 -> 61.585503 us (1.71x/1.87x). Evidence: phase4-dense-20261027-053155 / -053211.
- This candidate is intentionally NOT wired into the current resident Engine run. Integration and a new full-vocabulary gate remain subsequent work; these microbenchmarks do not establish tok/s.

### 2026-10-27 — exact CPU admission bottleneck audit

- In the warm per-op profile at phase4-engine-profile-20261027-044925, all 122 CPU misses (198.405 ms compute, 9.429 ms activation transfer over three intervals) belong to the PRO segment. The 5080 has no CPU misses. Warm PRO expert uploads are zero; this excludes its 32 MiB/8 ms admission budget as the cause of these particular misses because each individual expert fits. The immediate cost policy chooses CPU and never retains these experts, so the same misses can recur.
- The current policy adapts CPU GFLOP/s but does not amortize upload cost over future uses or include CPU activation-transfer overhead. An existing-options experiment is CPU_MARGIN_0=0.1 and CPU_CALIBRATION_INTERVAL_0=0 with automatic mode and unchanged byte/time trickle; this is only a proposed experiment, not a measured gain or a changed default. Forced upload/disabled mode is not a valid bounded-PRO substitute because denied promotions can still use staging.
- Engine diagnostics now expose the already-collected budget/calibration counters and predicted costs separately from GPU/CPU timing scopes (deepseek_cpu_policy), allowing future decisions to be attributed rather than inferred. This changes no scheduling or numerical policy.
- Further unmeasured exact targets: amortized retention of recurring PRO misses, eight-group output_a integration, and synchronization/trace overhead. The public Engine currently retains per-layer finite checks (host residual snapshots); the native correctness trace measured 82.289 ms over its full two-pass six-position run, not the whole unexplained decode residual. Do not attribute all latency to this check without an A/B.

### 2026-10-27 05:49 — dense Engine profile and enforced spill stop

- Public Engine evidence: phase4-engine-profile-20261027-053225, K24/70 SM, dense-fast + measured expert/CPU paths, attention-op profiling enabled and max_context=4100. Initial expert fill 14543 keys / 125045583872 B in 697.626905 s; total Engine load 721.662134 s. Both completed short requests produce [11111,16,660,270], matching earlier profiles.
- Cold decode: 1.317085 tok/s; repeated warm: 5.431031 tok/s (three computed intervals, 0.552381 s). Comparable prior per-op-profile rate is 5.299404, whereas 5.533321 was measured without per-op events. These short runs are not a paired conversational A/B or evidence of target throughput.
- Whole-request VRAM hits 662/1865 (35.50%) -> 1741/1865 (93.35%); RAM-ready hits 462/1203 (38.40%) -> 124/124 (100%). Warm decode-only VRAM is 596/720 (82.78%), not 93.35%. Cold decode source reads 158442837 B/interval; warm zero. These are logical original-source bytes, NOT exact physical SSD bytes.
- Warm per-token scopes: attention 36.602 ms, CPU experts 70.310 ms (122 calls / three intervals, all PRO), routed GPU 26.451 ms, shared 6.540 ms, CPU activation transfers 3.204 ms, handoff 11.133 ms / 2400000 B, expert upload 0.244 ms. Scopes overlap; do not sum into an exclusive pie. New explicit PRO policy deltas: budget_misses=0, calibrations=2, confirming the immediate-cost admission diagnosis.
- Attention per-op stream-event ms/token: query_a 2.218933, KV 2.169547, query_b 4.961536, output_a 7.099552, output_b 5.551595, sparse MQA 4.717696, weighted-ReLU 0.282027. The four selected dense projections save about 7.6 ms/token against the previous per-op trace; CPU timing and the small sample limit end-to-end attribution. Grouped output_a remains unselected.
- The prepared ten-turn ISTA coding continuation was stopped on its first new-context decode: global checkpoint 7 added 269852672 source B/interval, above the unchanged 64 MiB/token post-warmup limit. Two short requests completed; NO ten-turn curve/second-half mean exists. The stop is a resource stop, not a demonstrated numerical failure. No retry with relaxed limits. The earlier 4K prefill stop likewise remains adverse/uncompleted evidence.
- Guard now also samples physical active time (100 minus PDH idle) and stops at >=95% for >=180 s even at low bandwidth, in addition to the existing bandwidth guard. Four new active-time plus eleven spill CPU tests pass; one report test checks budget/calibration phase deltas without differencing load/GFLOP gauges. No Windows or antivirus settings changed; lock released.
- Header-only total of all 120 original expert banks is 132073390080 B. Roughly 7 GB lie outside current initialized coverage. The current hard 16 GiB Host reserve is attributed to later user steering by external README lines472-473, while the branch contract still says 4-8 GB. Do not lower it silently: confirm the effective requirement first. An extra 8 GiB could cover that numeric byte gap, but class slack, prefix/Engram budgets and real residency still need verification.

### 2026-10-27 06:11 — coding residency preparation, CPU verified

- Direct user clarification supersedes the earlier 16 GiB DeepSeek clamp: default reserve is 4 GiB, adjustable through INFERNIX_DEEPSEEK_RAM_RESERVE_BYTES (4..64 GiB) or Engine RAM headroom. Qwen defaults and production are unchanged.
- Optional INFERNIX_DEEPSEEK_CODING_PROFILE_IDS trains routing in one layer-walk prefill on owning segments before the fill, saves a separate artifact-identity-bound expert state, resets sequence state, and fills by actual frequency without reseeding live counts. Initial fill reuses RAM bytes and drops idle RAM duplicates already backed in VRAM; no model writes. This integrated path still requires GPU verification.
- Opt-in INFERNIX_DEEPSEEK_REUSE_PROMOTIONS amortizes measured segment upload cost over repeated observed requests (bounded horizon 32), preserving automatic-mode calibration, byte/time admission and forced modes. It changes neither routing nor accumulation order. CPU helper has an independent total-cost oracle; integrated numerical gate remains pending.
- Previously qualified grouped output_a is integrated only behind FAST_DENSE and exact geometry. Added boundary/borrowed/KV handoff counters without changing ordering or adding barriers. Prior 11.133 ms/token was ~75.33 borrowed-expert round trips plus one boundary, not one boundary alone.
- Build below-normal /4 passed. First CTest run found a new test-isolation mistake (old original-resident assertion ran after deliberate discard); corrected with an independent cache fixture. Retry 25/25 CPU tests PASS (2.40 s); Python guard/report 16/16 PASS. Same-process six-record archive gate and ten-turn coding profile prepared for one 40-minute lease; performance/numerical claims pending GPU.

### 2026-10-27 06:17 — pinned allocation capacity and pageable fallback

- First 4 GiB-reserve run phase4-engine-profile-20261027-061148 failed before routing corpus/fill: cudaMallocHost memory-allocation error while allocating the second segment at the larger Host budget. The owned process exited and lock was released; no decode result exists.
- Expert Host blocks now attempt pinned allocations <=8 GiB; only cudaErrorMemoryAllocation falls back to physically initialized pageable RAM, preserving the same shared Host ledger/reserve. Other CUDA errors still fail closed. Allocation ownership/move/free, fallback contents and bounds are tested without CUDA through injected allocators; pinned/pageable byte counters are explicit. Below-normal /4 build and all25 CPU tests PASS2.33s. GPU retry pending.

### 2026-10-27 06:23 — physical RAM reserve versus runtime working set

- Retry phase4-engine-profile-20261027-061700 allocated the larger pool, including one pageable8 GiB block. After pool allocation available physical RAM was4537868288B, but the first routing prefill reduced it to1.73 GiB. Main stopped only the owned fixture PID39104 immediately; no logits or throughput are reported. Lock released.
- The shared ledger now accounts for a separate3 GiB Host runtime allowance (INFERNIX_DEEPSEEK_HOST_RUNTIME_BYTES), motivated by that first-use working-set delta; the user OS reserve remains4 GiB, not16. This allowance is configurable and not claimed to be an optimal final measurement. GPU guard samples actual free physical RAM every15s and stops immediately below the requested reserve, independently of logical allocation budgets. No spill/disk limits relaxed. Build/CPU25/25 PASS2.42s, Python guard/report19/19 PASS.

### 2026-10-27 06:29 — pinned tracking is part of physical budgeting

- Run062402 exercised the new hard RAM guard:4276477952B free (<4 GiB by18 MiB), automatic owned-tree stop and lock release before corpus completion/fill. No numerical result. Ledger available115324620800B versus107501682176B planned Host payload left6140334080B after pool allocation: allocator/driver physical overhead was not represented by payload bytes alone.
- Host planning now also budgets estimated pinned-page tracking at1/64 payload, using overflow-safe ceil(usable/65) from the remaining physical ledger before proportional segment budgets. This is an empirical capacity allowance, not a proven Windows allocation formula; actual physical RAM remains the mandatory stopping oracle. Separate runtime3 GiB and OS4 GiB budgets remain unchanged. CPU test independently checks minimal integer coverage including UINT64_MAX. Below-normal4-job build and25/25 CPU PASS2.43s.

### 2026-10-27 07:05 — coding profile, integrated gate, exclusive-tier candidate

- Run phase4-engine-profile-20261027-062822 completed a 257-token owning-segment coding prefill (4069 active keys) and saved a separate identity-checked warm state; no model files changed. The integrated grouped output_a / reuse-promotion build passed all six archived full-vocabulary records bytewise. Physical free RAM stayed about4.5 GiB after startup. Initial fill reported13185 keys /142232653984 source bytes, including training-related reads; these are not decode SSD rates.
- Two short requests completed: warm decode5.304434 tok/s (three intervals), logical source0 B/token, decode VRAM78.06% and RAM-ready100%. Overlapping ms/token: attention34.919, shared6.587, routed GPU24.549, CPU76.272, CPU transfer3.574, upload10.921, handoff4.374. Boundary is0.074 ms; borrowed-expert transfers4.166 ms, not an11 ms boundary defect. These are instrumented short attribution runs, not coding steady-state throughput.
- First coding decode hit247410688 logical source B/token at global checkpoint7; unchanged64 MiB post-warmup guard stopped the owned process and released the lock. No complete coding turn or ten-turn curve exists for this run.
- Root defect in old residency: upload retained its RAM duplicate, while GPU eviction had no writeback of GPU-only experts. Candidate INFERNIX_DEEPSEEK_EXCLUSIVE_TIERS=1 stages the incoming original bytes, frees its RAM copy, writes victims back before transactional GPU eviction, and copies staged bytes into the admitted frame. Denial restores the incoming RAM copy; readers and protection sets still apply. Writeback bytes/time use the same per-device promotion budget and are separately reported. Default remains OFF pending GPU qualification. Added per-segment unique/duplicate-byte and cross-segment unique-key instrumentation.
- Sagan supplied opt-in INFERNIX_DEEPSEEK_BATCH_BORROWED_DECODE=1: one activation transfer, separate unchanged T=1 ExpertBlocks, packed M result columns, original source accumulation order. Default OFF; not covered by the preceding gate. CPU writeback/rollback/exclusive-exchange tests and a below-normal4-job build are in progress; no performance claim for either candidate yet.

### 2026-10-27 07:09 — exclusive-tier CPU/build checkpoint

- Initial build failed only in a new CPU test: MSVC cannot CTAD two different std::array extents in one declaration. Split the declarations; retry and final snapshot build both passed. Final below-normal4-job build plus25/25 CPU tests PASS2.47s; Python guard/report19/19 PASS.
- Added writeback tests cover original bytes, no source IO, ready-hit/no-writer, capacity refusal, live-reader protection, exception cleanup, pending predictions and writer ownership. Simulated exclusive GPU/RAM exchange exercises2000 randomized routes in each of eight frame classes, including refusal restoration; all four experts stay uniquely covered with byte-identical payloads and zero source reads. GPU eviction callbacks are metadata-atomic on both denial and exceptions, including multi-victim plans.
- GPU trial prepared with exclusive tiers ON and borrowed batching OFF, the saved coding warm state (no repeated profiling prefill), same K24/70SM, six-record archive gate followed by the same short/two-plus-ten coding workload. All resource/spill gates unchanged. Both GPU numerical validation and coding regime throughput remain pending at this checkpoint.

### 2026-10-27 07:40 — device-exclusive trial and cross-segment backing

- Run070948 passed the six archived full-vocabulary records bytewise. Initial15340/15360 keys, no duplicates,132091326624 logical source bytes/663.706s. After short borrowed prefill, coverage fell to14781 keys with559 cross-segment duplicates; after coding prefill,13302 keys/2039 duplicates. Within each individual residency duplicate_bytes stayed zero: the remaining defect was cross-segment, not numerical. Host0 retained about2.7GB unused while Host1 denied writebacks.
- Short warm rate2.987514 tok/s (three intervals), source0 B/token; overlapping ms/token: CPU120.748, attention33.158, shared6.414, GPU21.747, CPU transfer5.108, upload29.666, writeback26.072, handoff3.023 (boundary0.073). This is a regression, not a promoted speedup. First coding decode stopped at71323648 source B/token (>67108864); no coding turn completed. Resource guards unchanged, lock released.
- The opt-in exclusive candidate now coordinates peer pools: writeback may use another segment’s free Host frame; CPU miss can execute directly from a leased peer Host frame; prediction skips keys ready in any peer tier; GPU publication retires obsolete peer Host/GPU copies after stream completion. Foreground expert loads can copy original bytes from a leased peer GPU rather than reread the GGUF; this traffic is explicitly counted as peer_device_read, distinct from SSD and from budgeted demotion. No GPU cache access is added to background Host readers. Cold fill can use otherwise-stranded peer Host space.
- Sagan added acquire_ready/contains plus lease/metric/loading tests and2000 randomized peer exchanges for each of eight frame classes (GPU2 + Host3 + Host1 frames, six keys), checking global uniqueness, original bytes, peer writeback, refusal restoration and zero source IO. Below-normal4-job build and25/25 CPU tests PASS2.42s. Numerical/throughput qualification for the peer coordinator remains pending; exclusive tiers and borrowed batching remain OFF by default.

### 2026-10-27 07:44 — stronger post-loan gate and frozen starting state

- Added optional INFERNIX_DEEPSEEK_ARCHIVED_AFTER_PREFILL_IDS, valid only with the existing archive gate: after initial6/6, execute the specified bounded token corpus through borrowed layer-walk, reset and replay all six complete reference vectors. Log actual borrowed expert hits during the second gate. This deliberately warms expert caches; subsequent throughput must be labeled post-verification, not a cold A/B against earlier runs. It does not relax or reset the64 MiB decode spill guard.
- Original257-token coding profile frozen separately as phase4-coding-frequency-corpus-frozen-20261027.state, SHA25635B98A8F2A7C073D46D3BAE798481037F6C3EF341AEEF98FA2AC8E83CCB129D9; run uses a separate coordinated working copy, so persistence cannot overwrite the frozen routing evidence. No model file changed.
- Peer CPU service updates the serving Host frame frequency while preserving lease ownership; forced-CPU reads of GPU-only backing use foreground device copies rather than GGUF rereads. Final below-normal4-job build and25/25 CPU tests PASS2.46s; Python guard/report19/19 PASS. Peer coordinator and M-slot batch remain opt-in, pending the stronger GPU gate and coding curve.

### 2026-10-27 07:45 run / evening attention qualification

- Run phase4-engine-profile-20261027-074530 passed both six-record full-vocabulary bitwise gates, including 33 borrowed expert hits after the 257-token prefill/reset. Coverage stayed 15360/15360 with zero cross-segment duplicates and zero original expert-source bytes per coding decode interval. Coding turns 0..9: 3.4321, 4.6223, 4.6964, 4.4060, 3.1095, 4.1403, 3.0214, 4.6215, 4.5057, 3.4135 tok/s. Last five: 35 computed intervals / 9.126425 s = 3.8350 tok/s. This is post-verification warmup, not a paired cold A/B. The initial-fill timer is printed after verification and includes those gates; its 816.172 s is not an isolated fill measurement.
- Last-five overlapping attention scopes, ms/token: total 72.7641; sparse MQA 44.0262; output_b 5.5971; query_b 4.9395; output_a 4.0473; query_a 2.2284; KV 2.1797. Boundary handoff is 0.0778 ms/token; total handoff 1.9318 includes borrowed MoE and KV traffic. Do not sum overlapping scopes as a disjoint wall-time breakdown.
- Actual artifact geometry is 64 heads x 512 dimensions, sliding window 128, index top-k 512. The first two layers are uncompressed, the next 18 use ratio 2, the remaining 20 ratio 1. Sparse MQA visits visible window rows plus valid selected rows, bounded by 640 rows/head, rather than ten rows or an unbounded full context. The indexer is separate; weighted-ReLU was only 0.2825 ms/token. Generic dense attention projections stream about 5.381 GB of weight payload per token in addition to KV traffic.
- Evening scope is attention only; Claude owns MoE, CPU service, expert cache and fast projection in a separate worktree. A lane-0 FP64 scalar normalization candidate retains a per-warp bitwise-uniform score check and falls back to the original per-lane recurrence if XOR-reduction scores differ. An FP32 arithmetic profile is opt-in and must not become default before the complete relative gate passes. Same windows, selected IDs, sinks and expert routing semantics; no approximate cache-biased routing.
- Claude authorized native FP64 as the already-qualified reference, not another Strata load. Written relative criteria fixed before measurement: identical teacher-forced argmax IDs and five 256-token greedy traces, max absolute logit delta <= 0.05, KL(reference||candidate) <= 1e-5, minimum reference rank-1 margin recorded, absolute relative PPL delta <= 0.001. No near-tie waiver. The five categories are code, Italian, DSML, 32K context and multi-turn agent. The original v1 set.ids uses Qwen IDs and is not valid for this vocabulary; its five text sources are retokenized into a separate DeepSeek fixture without changing originals.
- CPU metrics for stable KL/log-normalizers/NLL, ties, nonfinite/shape/target rejection and gate boundaries passed. Evening Idle/2 build and 26 CPU tests pass; Python physical-RAM/disk/spill/report checks 19/19 pass. New GPU candidates and complete relative gate remain pending at this checkpoint. The qualification harness switches precision only after reset and tags snapshots by precision, comparing logits in blocks of eight to bound transient RAM. Post-EOS greedy continuation is explicit in the fixture policy, not normal serving behavior.

### 2026-10-27 20:46 — sparse MQA primitive result, not an end-to-end claim

- phase4-attention-ops-20261027-204550: 102 cases on each GPU passed independent FP64 closed-form criteria, lane0-versus-public FP64 BF16 bit identity, graph replay, pitched views, masks/repeats/rings and batch/column checks. All five arithmetic/test routes had zero oracle failures; maximum criterion ratio 0.99229614. Adversarial mixed/late exponents exercise nonuniform XOR-reduction conditions. The lane0 candidate does not show a meaningful speedup and is NOT promoted.
- Complete-Op CUDA-event medians (three rotated rounds, six launches each), D512/H64/T1/W128/K512: at 128 valid compressed rows, baseline/lane0/serial-FP32 are 952.59/953.62/209.83 us on PRO4000 and 816.57/814.66/184.36 us on 5080. At 512 valid rows: 2261.33/2261.15/436.63 us and 1940.98/1936.44/384.47 us respectively. These are isolated Op results, not the 70-SM integrated coding profile or the complete relative gate. Native FP64 remains default.
- GPU leases lasted 4.4+5.7 s of test execution, then released. Two unrelated Idle/2 builds were active: the primitive-only runner now explicitly allows only Idle-priority build processes with a verified cmake --build --parallel 2 ancestor. Unknown ancestry, non-Idle processes and ambiguous/larger parallelism still block; native/full-model policy remains strict. Python guard checks 24/24 pass plus one profile-report test. C: had one 99.8%-active /21.5 MB/s sample during the other builds, not a sustained 180-s violation; no model payload was read by this test.
- Next hypothesis, recorded before testing: an opt-in FP32 CTA partitions the same row list over eight warps and exactly merges partial online softmax sums. This changes only FP32 accumulation order, not visibility, selected candidates or the attention formula. Expected reduction of the serial row dependency is 4-8x versus serial FP32; retain only after unchanged oracle and relative-gate criteria. No speedup is claimed yet for that candidate.

### 2026-10-27 20:56 — opt-in partitioned FP32 primitive

- phase4-attention-ops-20261027-205456 passed all 102 cases/device on both GPUs with the same independent oracle and unchanged tolerance, including graph replay, batch/column identity and input/output guards. FP64 baseline and lane0 remain bit-identical. The production FP32 opt-in now uses eight contiguous row partitions per head CTA, followed by a stable merge of partial maxima, denominators and weighted sums. The sink is included once. No allocation, no new workspace, no candidate pruning or approximation; serial FP32 remains a private test control.
- D512/H64/T1/W128/K512,128 valid compressed rows, baseline/serial-FP32/partitioned-FP32 medians: PRO951.90/208.75/86.61 us; 5080816.17/185.27/74.99 us. At512 valid rows: PRO2260.65/433.96/86.81 us; 50801941.02/384.90/75.32 us. About26x versus FP64 at the full selected set and5x versus serial FP32. At low visibility with the same K512 capacity, the first partition still serially covers up to80 real window rows; bounding the caller's known padding suffix is the next exact optimization, not yet measured.
- Idle/2 build and26 CPU tests pass. GPU executions4.1+3.0s, shared lock released. FP32 remains disabled by default: none of these primitive results substitutes for the complete relative model gate, PPL delta or integrated coding curve. No integrated before/after number is claimed.

### 2026-10-27 21:09 — exact visible-prefix bound

- Native attention passes only min(index_topk, floor((position+1)/compress_ratio)) selected slots, or no compressed-bank/list pair when the visible count is zero. Config validation already requires the reused KV/index source to have the same ratio. prefix_topk emits ascending selected indices followed by -1; therefore this removes only a guaranteed padding suffix, never a selected row. The original full top-k buffer and selector are unchanged. This is the current token-serial native caller; future graph capture should provide the bound as device state rather than rebuild shape-dependent host arguments.
- phase4-attention-ops-20261027-210613: 110 independent-oracle cases and four full-list-versus-visible-list FP64 bitwise properties per GPU PASS. Graph, batch/column and guards remain passing; zero oracle failures in every arithmetic route. At position255 /128 visible compressed rows, K512->K128 FP64: PRO951.76->914.62 us, 5080816.67->784.23 us. Partitioned FP32: PRO86.31->39.65 us, 508074.89->33.88 us. At position0 /zero compressed rows, FP64 PRO66.37->24.81 us, 508059.04->16.94 us; partitioned FP32 PRO13.03->8.91 us, 50809.77->6.61 us. Pure-Op measurements, not integrated ms/token.
- When an experimental FP32 Engine run requests the archived gate, it now first replays the FP64 reference bitwise, resets/switches precision, then performs the explicitly relative FP32 archive check. This also applies after the borrowed-prefill gate. The integrated replay for this newest caller remains pending; primitive properties do not replace it.
- Idle/2 build plus26 CPU tests pass. GPU execution4.6+3.5s, lock released. Full model runs are coordinated by Claude to share one resident fill with MoE variants. Prepared stage1.json covers WikiText512 PPL, code1000+BOS teacher positions and code/Italian256-token greedy traces; it explicitly does not imply the remaining full relative9.2 coverage. A coordinated integrated lease and incoming MoE commits have been requested, not silently substituted by a second model load. FP64 remains default; no new PPL or Engine coding curve is yet claimed.

## 2026-10-27 21:47 — exact chunk MQA, compiled checkpoint (GPU pending)

New opt-in `INFERNIX_DEEPSEEK_ATTENTION_PREFILL_BATCH=1` separates the existing token-column attention preparation/output without changing their arithmetic. A causal multi-column MQA reads an immutable previous ring plus the current KV matrix, so chunks larger than W cannot overwrite rows needed by earlier columns. Per-column logical selected counts preserve the FP32 eight-way partition boundaries; only the final min(T,W) rows are committed back to the ring. Engram, dense projections, compressor and indexer remain token-column operations at this checkpoint: this is NOT a claim of fully vectorized attention or measured TTFT. Audit callbacks retain the serial route. Default is off.

Temporary Q/output/KV/coefficient/metadata storage costs 132220 bytes per column for D512/H64/hc4, charged beside the live MoE buffers before deriving the per-device chunk limit. CPU tests cover overflow and budget-derived reduction. Weighted-ReLU additionally accepts a caller-proven maximum visible count (default full capacity): the native serial indexer supplies its exact causal count, skipping only provably invisible work, retaining the score suffix and arithmetic. Numerical GPU qualification is pending.

`INFERNIX_DEEPSEEK_PREFILL_ATTENTION_GATE=<ids.json>` prepares full-vocabulary comparisons of each precision profile against its own token-by-token reference: whole and irregular 127/3/129 chunks spanning ring wrap, then six decode steps. It does not replace the independent Op oracle or the full FP32 relative gate. New Op test has independent FP64 oracle, batch/decode bitwise, pitched inputs, graph replay, guards, D512/H64/T129,257 and capped-grid coverage; geometry-only mode uses no GPU.

Idle/2 build `phase4-attention-prefill-build-20261027-2142.log` passed; CPU27/27 passed (25 regression, metrics, geometry). No new GPU result yet. Stage1+coding uses the frozen prior executable SHA256 `50F2B9F22B47F0B8BA24F37824DC357414F50F8578DDC3DA0B45028C590D90A9`, keeping the attention-only comparison independent of this new opt-in code. Qwen reacquired the shared lock at21:31 after WP4; our guarded waiter is queued. Prepared native ISTA coding TTFT fixtures contain8192/32769 prompt tokens; not yet run.

## 2026-10-27 22:06 — partitioned FP32 fails the relative gate

Frozen attention-only run `phase4-engine-profile-20261027-214534/engine.log`: the native FP64 profile passed all six archived full-vocabulary records bitwise. Candidate FP32 position0 passed (cumulative maxabs0.00241225958, KL1.02079443e-7); position1 failed the unchanged maxabs0.05/KL1e-5 bounds: maxabs0.0707851648, KL6.5118687e-5, zero greedy mismatches, minimum reference margin0.534416199. The fail-fast run exited before the full stage1 and coding curve, releasing its lock. This is model-level adverse evidence despite the independently passing primitive oracle. Neither the FP32 default nor tolerances change.

An explicit test-only diagnostic environment option `INFERNIX_DEEPSEEK_ATTENTION_DIAGNOSTIC=1` retains failed case metrics and `stage_failed` status but permits subsequent timing/PPL collection in the same initialized process. It cannot bypass malformed fixtures, nonfinite logits, resource/spill guards or the strict native FP64 archive baseline. Normal mode remains fail-fast. Diagnostic timings are not numerical qualification and must never justify promotion.

### 2026-10-27 22:03 — relative FP32 model gate failed

The isolated frozen attention build e49b6fbc passed all six native FP64 archived full-vocabulary records bitwise. Its partitioned FP32 route failed the relative gate at position 1: cumulative maximum absolute logit error 0.0707851648 > 0.05 and KL 6.5118687e-5 > 1e-5, with zero argmax mismatches and minimum reference margin 0.534416199. Evidence: external phase4-engine-profile-20261027-214534/engine.log. The normal fail-fast gate correctly stopped before PPL, greedy fixtures or the coding profile. FP32 remains opt-in and unqualified; primitive oracle passes do not supersede this model failure. An explicit diagnostic retry may retain FAIL while collecting the remaining metrics, never qualify or promote it.

A private FP64 one-warp/CTA candidate preserves the original per-lane operations and row order, increasing H64/T1 scheduling from 16 to 64 CTAs. It is not connected to public dispatch; compilation and GPU bitidentity/performance are separate gates. The multi-column prefill and indexer-bound changes remain default-off pending their GPU and native full-model gates.

### 2026-10-27 23:01 — diagnostic retry stopped at snapshot headroom

External phase4-engine-profile-20261027-224531/engine.log passed all six archived native FP64 records bitwise both before and after the 257-token borrowed-MoE prefill. The initialized expert inventory covered 15,360 keys and read 132,262,128,512 logical source bytes. Its 618.675084-second initialization marker also includes constructor archive/warmup checks; it is not a pure SSD-fill time. Every reported 32-step qualification interval through 736 computed steps read zero expert source bytes.

Partitioned FP32 remained a definite failure: WikiText progress at 320 positions reported maxabs 6.404265403747559, maximum KL 0.5691265321665293 and 12 argmax mismatches. The next snapshot refused allocation to preserve the host reserve (`DeepSeek snapshot: host reserve would be consumed`). No complete PPL, greedy sequence, coding curve or end-to-end speedup was produced. Do not label partial progress as full gate coverage. A separate 22:43 retry had stopped during allocation when a foreign CPU microbenchmark appeared; no foreign process was stopped.

Pending harness changes release an obsolete snapshot before allocating its replacement, report allocation estimate/available/reserve bytes, and retain provisional PPL in progress events. Explicit diagnostic mode can report `stage_incomplete` on snapshot-capacity refusal and resume profiling after releasing diagnostic state; the normal gate remains fatal and no reserve or numerical threshold is relaxed. These changes require a new build and integrated execution. Private FP64 one-warp and FP64-partitioned candidates are also not promoted.

### 2026-10-27 23:23 — chunk MQA and exact indexer bound qualified on both GPUs

Evidence: external phase4-prefill-attention-ops-20261027-230704/{sparse_mqa_prefill,weighted_relu_scores}-gpu{0,1}.log, built 22:07 from the 5db55482 implementation. Each device passed 31 prefill precision/geometry profiles with an independent FP64 oracle (worst normalized criterion 0.993870878), strict batch-column comparison against the corresponding decode precision, graph replay, pitched/guarded inputs, old-ring wrap, T greater than W, causal selected counts and capped-grid traversal. Both devices also passed all 14 weighted-ReLU cases (worst criterion 0.99956971), including bitwise full-capacity versus proven visible-row bound and graph replay.

These are primitive correctness results, not a complete-model prefill gate or TTFT measurement. Kernel tests took 13.343/8.907 seconds for MQA and 6.750/2.265 seconds for the indexer on devices 0/1, including their CPU oracle work; do not interpret these wall times as kernel latency. FP32 versus FP64 full-model failure is unaffected. The prefill flag remains off by default. The retained-Q/output buffers cost 132,220 bytes per column in the existing ledger; additional tiled frontend work must be accounted separately before execution.

### 2026-10-28 00:23 — private FP64 scheduling candidates, primitive qualification

The one-warp candidate changes only warp-to-head scheduling and is required to match the public serial FP64 BF16 bytes. A second private candidate partitions rows into eight contiguous ranges, retains double scores/mass/weighted numerators, broadcasts uniform normalization terms from lane0, then merges in double. The latter changes accumulation order and is NOT entitled to universal bit identity or model promotion merely from these tests. The public dispatch/default remain unchanged; FP32 remains rejected by the recorded model gate.

phase4-attention-candidates-20261028-002224: both GPUs passed111 profiles/cases for all seven routes, unchanged independent FP64-oracle criteria (worst0.992296137933), graph replay, batch-column equality and guards. One-warp passed strict serial-baseline bit identity. The double-partition route happened to differ in zero BF16 words across these111 cases on both devices; this is observed coverage, not a proof for arbitrary inputs or the full relative9.2 gate.

For D512/H64/T1/W128/K128/p255 with128 visible compressed rows, CUDA-event medians in microseconds were PRO baseline914.335966 /one-warp880.223989 /double-partition213.914673 /FP32-partition39.498667; 5080 baseline789.050659 /one-warp754.575968 /double-partition180.949330 /FP32-partition34.149334. Double-partition is4.27x/4.36x faster than serial here. These are isolated Op contexts, not integrated K24/70SM ms/token, coding throughput or TTFT. No model fill occurred. Build Idle/2 and28 CPU tests passed; shared GPU lock released after the primitive runs.

### 2026-10-28 00:23 — exact prefill projection tiles, subpipeline qualification

The existing opt-in batch-attention route now batches q_a/KV/q_b and grouped output_a/output_b through public original-GGUF projections, at most128 columns per projection tile. BF16 activation boundaries and widened-BF16 input32/qr32, norm eps, RoPE and block-float rounding are retained. output_a packs each4096-wide group with stream-ordered2D copies, projects its original1024 rows, scatters the FP32 latent, then rounds to BF16 before output_b. The output phase reuses frontend buffers and consumed MQA-Q storage on the same stream; no extra output arena. The causal compressor/indexer, Engram and HC work remain ordered per column. This is not a tensor-core/reassociated GEMM or a claim of linear-time indexer prefill.

The fixed frontend arena is22,609,920 bytes (21.5625MiB); raw FP32Q is capped at16MiB independently of full chunk length. The ledger charges this once per live device arena alongside132,220 bytes per retained attention column and the existing carry/MoE buffers before deriving the chunk limit. CPU tests cover actual allocation sums, T1/127/128/129/257/8192, a budget one byte below the exact capacity and integer overflow. Additional output views are checked against existing arena extents.

phase4-attention-tiles-build-20261028-001754: Idle/2 build and28 CPU tests passed. phase4-attention-candidates-20261028-002224/deepseek_attention_frontend-gpu{0,1}.log: both devices passed real5120/1280/512/H64 geometry, original-format synthetic Q8_0 and Q5_K blocks, T1/3/129 crossing tile boundaries, norm eps1e-20, HC mixing absent/present, twelve exact frontend stage comparisons, inverse output RoPE/rounding, eight-group packing/scattering and output_b. Finite checks, unused-column/outer guards and weight-byte digests passed. These are bitwise subpipeline tests against token-column execution, not the native full-logit composition gate. The previously qualified causal MQA primitive remains unchanged.

Default batch remainsOFF until the prepared native whole/irregular-chunk full-vocabulary gate runs. No8K/32K TTFT or new coding curve was produced: curve-only run232331 stopped during initial fill after C:active>=95% for180s. Do not repeat an identical fill or relax the guard; coordinate a throttled initialization first. FP32 remainsOFF after its measured relative model-gate failure. No projection.*, MoE, timed() or record_layer edits were made.

### 2026-10-28 00:24 — diagnostic snapshot headroom recovery, compiled only

The replacement teacher/greedy snapshots now release their obsolete payload before saving the next version. Teacher progress can report explicitly partial PPL values/scored-token counts; these do not imply completed coverage. Snapshot-capacity errors retain the4GiB reserve and include available/reserve/requested bytes. Only explicitly diagnostic attention qualification catches ProgramStateCapacityError, emits stage_incomplete/pass=false/full_coverage_not_implied=true, releases local diagnostic state and resets before subsequent profiling. Normal qualification still throws. External RAM/disk/process guards, structural/nonfinite failures and strict archived FP64 checks remain fatal.

These harness changes compiled in the00:17 Idle/2 build with28 CPU regressions passing. Recovery after an actual native allocation refusal and complete PPL remain untested; do not infer a GPU/model pass from compilation. They are not a way to waive the failed FP32 gate, lower the reserve or bypass the disk stop.

### 2026-10-28 ? reviewed residency repair and measured coding-2k ABBA

The reviewed Claude commits d25ef079, 75cfbc5f, daeb52f4, 91f83811 and f74c95e1
are integrated on `deepseek`; the r2 WIP is not integrated. The two review fixes
preserve the earliest multi-segment finite error and explicit global CPU bandwidth
overrides. Initial residency now seeds every peer before loading, fills globally
ranked experts in frequency order, and permits score-checked RAM admission for
hot experts absent from every peer. Peer-resident keys and retain-only probes do
not evict a local RAM resident merely to duplicate existing bytes.

The successful configuration leaves a physical 4 GiB reserve and sets
`INFERNIX_DEEPSEEK_HOST_RUNTIME_BYTES=4294967296`, rather than the unsuccessful
8 GiB runtime allowance. This assigns another 4 GiB to expert storage without
lowering the physical reserve. It is an explicit measured recipe, not a change
to the generic Program default. Common settings for both variants are:

```text
INFERNIX_NUMERICS_SMS=70
INFERNIX_DEEPSEEK_PROFILE=1
INFERNIX_DEEPSEEK_PROFILE_COUNTERS=1
INFERNIX_DEEPSEEK_FAST_EXPERTS=1
INFERNIX_DEEPSEEK_FAST_DENSE=1
INFERNIX_DEEPSEEK_CPU_FAST_BLOCKS=1
INFERNIX_DEEPSEEK_HOST_RUNTIME_BYTES=4294967296
INFERNIX_DEEPSEEK_ATTENTION_FP32=0
INFERNIX_DEEPSEEK_ATTENTION_PREFILL_BATCH=1
INFERNIX_DEEPSEEK_EXCLUSIVE_TIERS=1
INFERNIX_DEEPSEEK_REUSE_PROMOTIONS=1
INFERNIX_DEEPSEEK_BATCH_BORROWED_DECODE=1
INFERNIX_DEEPSEEK_PREFILL_MOE_DEVICE=1
INFERNIX_DEEPSEEK_EXPERT_PREFETCH=0
INFERNIX_DEEPSEEK_PROMOTION_BYTES_0=1
INFERNIX_DEEPSEEK_PROMOTION_BYTES_1=1
INFERNIX_DEEPSEEK_PROMOTION_SECONDS_0=0
INFERNIX_DEEPSEEK_PROMOTION_SECONDS_1=0
INFERNIX_DEEPSEEK_TRANSACTIONAL_EXCHANGE=0
INFERNIX_DEEPSEEK_PREFILL_FREEZE=0
INFERNIX_DEEPSEEK_BACKGROUND_PROMOTIONS=0
```

A uses `CPU_FUSED=0`, `CPU_WORKERS=6`, `DECODE_PIPELINE=0`; B uses
`CPU_FUSED=1`, `CPU_WORKERS=10`, `DECODE_PIPELINE=1`. A one-byte promotion
budget cannot admit an expert; zero means unlimited, not disabled.

One process, one initial fill, K24 split across the RTX PRO 4000 Blackwell and
RTX 5080, full coding-2k workload, order A/B/B/A, prefix states retained. Rates
are decode intervals divided by summed wall time, excluding prefill and the
unmeasured gate-short turn. Last turns means diff plus test-log in the last
pass of each variant. All component values below are milliseconds per interval.

| Variant | Mean tok/s | Last turns tok/s | Attention | CPU experts | GPU experts | Upload | Writeback | Other | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | 2.1731 | 2.3353 | 123.9514 | 240.1987 | 14.3850 | 0 | 0 | 81.6421 | PASS |
| B | 4.8376 | 4.7688 | 119.2932 | 55.1982 | 14.7619 | 0 | 0 | 17.4607 | PASS |

These are instrumented speeds: A uses host-sync profiling and B uses event
profiling. Event and CPU spans can overlap. Other is wall time minus the five
displayed components, not an independently measured exclusive scope.

All generated-ID arrays match across the four passes. The archived bitwise gate
passes 30 records over startup and four reloads. Each variant covers 484 measured
decode intervals. Mean expert source reads are 1,589,214 bytes/interval for A
and zero for B. The maximum observed interval is 63,229,952 bytes (60.3008 MiB),
below the unchanged 64 MiB cap. Minimum sampled free RAM is 5,396,983,808 bytes
(5.0263 GiB; 81 samples). The initial fill reads 128,471,195,808 bytes in
553.831 seconds; the complete lease takes about 21 minutes, below 40 minutes.

Evidence: `F:/infernix-deepseek-run-logs/bench-20261028-170553/` contains the
command, native log, canonical IDs and reports. The adjacent
`speed-abba-20261028-prompt-admission-console.log` contains resource sampling.
Earlier spill-stopped attempts remain adverse evidence. Thirteen targeted CPU
tests pass, including finite-error order, bandwidth precedence, peer seed order
and original-byte RAM admission. No FP32 attention or speculative decode is
used. The next measured bottleneck is FP64 attention at 119.2932 ms/interval.

## October 28 opt-in attention/GEMV wiring: interrupted B/C/D/D/C/B

The reviewed-fix commit is `e035353b`; residency and the complete A/B evidence
above are secured by `ca98df25`. The original paused stash `64dbaa7` remains
untouched. Its tracked/untracked tree union is also preserved as WIP commit
`95c412d8` on `deepseek-paused-20261028`, without applying it to this branch.

The new model-only options default OFF: `ATTENTION_FP64_PARTITIONED=1` selects
the existing private double-partitioned sparse MQA candidate for decode;
`GEMV_V2=1/2` selects fused/plain original-block T=1 projections. Expert gate/up
are grouped before unchanged SwiGLU and down; attention query_a/query_b/kv,
grouped output_a and output_b are wired. Unsupported operands keep their prior
path. Explicit per-Program selection bypasses the legacy process-wide selector.
FP32 remains OFF; batched prefill attention is unchanged. Snapshot compatibility
records the attention profile, live state resets before profile changes, and
prefix lookup/capture use separate profile namespaces under the same shared
512 MiB and eight-entry limits. Different profiles cannot reuse each other's
numerical state, even if tested BF16 outputs happen to match.

The selected build and 14 CPU tests pass, including namespace collision,
empty-domain, shared-budget and retention cases. The external harness passes
25 CPU/mock tests. One GPU lease starts at 18:13:04, with six preliminary GPU
gates: attention, original-byte GEMV v2 and integrated expert composition on
each device. All pass. Attention requires both 111-case success and zero
partitioned/public BF16 differences; GEMV requires zero mismatches. Expert
composition checks modes off/fused/plain, fast off/on, eager/graph and fallbacks.
These results do not establish universal bitidentity for reordered doubles.

The same lease performs exactly one expert fill and starts the requested full
coding-2k B/C/D/D/C/B sequence. A newly detected external process,
`EpicOnlineServicesInstallHelper.exe` (PID 52432), makes the guard stop the
last B during its final test-log turn. No external process is killed and no
second fill is launched. The canonical report is therefore `complete=false`,
with overall gate `NOT_EVALUATED`; this is NOT a validated final comparison.
The earlier complete A/B result remains the reliable baseline evidence.

The following are observations from completed passes only, not a replacement
for the failed completion criterion. B uses pass 0 only (242 intervals); C
uses passes 1 and 4, and D uses passes 2 and 3 (484 intervals each). The partial
last B is excluded rather than pooling a different turn mix. Rates divide
intervals by summed decode wall time. Last turns means diff plus test-log in
the last completed pass of that variant. Components are ms/interval; Other
is wall minus attention/CPU/GPU/upload/writeback, with overlapping spans.

| Variant | Mean tok/s | Last turns tok/s | Attention | CPU | GPU | Other | Gate evidence |
|---|---:|---:|---:|---:|---:|---:|---|
| B, one complete pass | 4.8843 | 4.8512 | 119.2047 | 53.6309 | 14.5163 | 17.3842 | Archived PASS; final B incomplete |
| C, two complete passes | 7.9086 | 7.8958 | 42.5649 | 53.1736 | 14.1212 | 16.5842 | Archived PASS; overall run NOT_EVALUATED |
| D, two complete passes | 8.7228 | 8.6091 | 34.1693 | 51.6607 | 7.2943 | 21.5173 | Archived PASS; overall run NOT_EVALUATED |

All 42 startup/reload archived records pass bitwise. Exact generated-ID arrays
match for every completed turn, including the 29 published turns; the final
B test-log turn has no completion record. Decode expert source reads and the
maximum monitored spill interval are both zero bytes/token. Upload/writeback
are zero in the completed measurements. Minimum sampled free physical RAM is
6,353,022,976 bytes (5.9167 GiB, 95 samples), above 4 GiB. The single initial
fill reads 132,262,128,512 bytes in 616.734 seconds. Logs and temporary output
stay on the verified HDD; no production executable, launcher or model changes.
The observed next bottleneck in D is CPU experts at 51.6607 ms/token.

Evidence: `F:/infernix-deepseek-run-logs/bench-20261028-181304/` and adjacent
`speed-bcddcb-20261028-console.log`; CPU/build logs are in that HDD root.
The hard 40-minute lease, 4 GiB reserve, unchanged 64 MiB/token cap and owned
process cleanup remain enforced. The lease ends after about 25 minutes due
to interference, not timeout or a relaxed numerical/resource gate. Completing
the requested balanced comparison requires a newly authorized one-fill run
after interference is absent. All other implementation scopes remain paused.

### Speed-only continuation and Delta reference, 2026-10-28

The user now authorizes repeated fills and timed leases up to 90 minutes, retaining
the 4 GiB free-RAM floor and 64 MiB/token decode-spill ceiling. Completion means
at least 25 decode tok/s on a warmed coding conversation and 300 prefill tok/s
on at least 8192 actually computed prompt tokens, with identical greedy output
to the current exact route. Vision, HTTP, Qwen regressions and 17K/50K campaigns
remain paused. Speculation is explicitly in scope again; the preserved paused
branch and original stash are not applied wholesale or deleted.

The authorized kernel retry `bench-20261028-214715` passes all six preliminary
GPU qualifications but is interrupted by a five-second PowerShell/CIM process
inventory timeout. This is guard infrastructure failure, not numerical PASS or
FAIL. Its `RESOURCE_STOP` and `NOT_EVALUATED` evidence is retained on HDD; it
does not validate the balanced B/C/D comparison or justify promoting defaults.

#### Delta: one-page implementation comparison

Read-only clone: `C:/AI/refs/delta-inference-engine`, commit
`def776c41aa59e7215c8060b0218dd7b45f7d8d8`. The MIT license names Strata's
contributors and musicurgy; any subsequent substantial source copy must retain
their notices. No Delta executable, launcher or model is run or installed.
The following are source findings and published claims, not measurements here.

| Technique and Delta files | Our corresponding files and missing work | Exactness, published gain and port cost |
|---|---|---|
| DSpark: `tools/v41/engine/ds41_dspark.hpp`, `ds41_generate.cpp`, `ds41_moe.cpp` (`gpu_run_n_ex`, `run_multi_to_dev`) | `program.cpp::execute_prompt_experts` already groups prompt routes. Current public generation still steps one token; the paused branch contains separate drafter work to review selectively. Verification needs per-position logits, bounded rollback and original token/rank combination order. | Draft proposals may be approximate; accepted tokens must come from the exact target. Published plain-to-DSpark gains are 1.32-1.53x on three biased-routing tests, not proof of bitwise equivalence to our D. High cost: state transactions and a numerically compatible multi-token forward. |
| Expert tiers and prefetch: `ds41_moe.hpp/.cpp`, `prefetch_multi`, `prefetch_next`, `spec_read` | `expert_residency.cpp`, `expert_prefetch.h`, `program.cpp` already provide RAM/VRAM tiers, peer service and prefetch. Compare DMA overlap and distinct-expert staging rather than replacing the tier manager. | Scheduling hints can be exact if they neither change routing nor operand bytes. One speculative-read experiment regresses 25.56 to 24.97-25.10 tok/s despite high miss coverage; no automatic gain. Medium cost, limited by RAM reserve and links. |
| CPU experts: `src/kernels/cpu/native_expert.cpp` | `cpu/canonical_expert.cpp`, `canonical_fused_avx2.cpp`, `program.cpp::ffn_pipelined`. Our multi-job kernel exists, but decode overlaps only the first CPU expert with GPU work. | Delta's Q8 activation formats and CPU/GPU rounding are not our BF16/canonical-64 arithmetic. Transfer batching/tiling, not their quantization. The previous D observation attributes 51.66 ms/token to CPU experts; whole-layer overlap addresses that span but cannot remove all of it. Medium cost. |
| Prefill: `tools/v41/engine/ds41_dense.cpp`, `ds41_moe.cpp`, batched dense/attention and union-of-experts execution | `program.cpp::prefill`, attention prefill path and `execute_prompt_experts`. Grouping exists; attention arithmetic and ownership across both GPUs need qualification before reuse as a verifier. | README claims 410/610 tok/s at 128/192 GB on 25-64K prompts. These are not measurements of our weights, arithmetic or 8K workload. High cost; measure computed tokens divided by prefill wall time, excluding prefix reuse. |
| GPU topology: Delta's V4.1 tier is single-GPU | Our `DeviceSegment` split and borrowed-expert routes use PRO 4000 plus 5080 without peer DMA. | No published same-system result decides whether the 5080 alone wins. A topology change requires another Engine/fill with equivalent inputs and gates; compare before selecting it. Medium harness cost, possible RAM-capacity regression. |
| Windows: `Start DeepSeek.bat`, README performance checks | Existing GPU guard checks the power plan; no Windows setting is changed. | Claimed +12% from power plan/HAGS/locked pages together, then +3% from RAM speed, on their PC. Not additive guarantees here. Observe current settings and propose controlled changes; administrator/session/reboot decisions remain with the user. |
| Route bias: `tools/v41/serve/ds41-windows.json`, router code | No route-bias change is enabled in our exact route. | Default biases 0.28/0.3 alter selected experts; README claims roughly +20%. This is not exact and cannot satisfy this objective. Any future experiment must remain explicitly opt-in. |
| KV packing: `tools/v41/ggml/kv-fp4.patch`, `--kv-fp4` | Our compressed-state representation must first be compared at the represented-value boundary. | Delta reports bit-exact packing of an already quantized NVFP4/MXFP4 grid, not permission to newly quantize arbitrary BF16 values. Claimed saving is 1.1 GiB at 512K, not an established coding-2k speedup here. Medium cost, lower immediate priority. |

The README's 33 tok/s uses the default model and a Windows 3090 with an expert
budget emulating 128 GB; the shipped server configuration also enables routing
bias and temperature 1. Our mixed IST-DAS weights, exact routing, temperature 0,
two-GPU topology and coding workload differ. Neither the 33 tok/s claim nor the
published distribution-preserving speculative sampler establishes our required
bitwise greedy equivalence. Source authorities: Delta `README.md`,
`docs/DEEPSEEK_V41.md`, `docs/ds4/V41_START_HERE.md`, and the files above, all at
the recorded commit. The next implementation is chosen from our measured spans,
not by treating the advertised headline as a transferable speed multiplier.

#### Completed balanced kernel measurement, 2026-10-28 22:51

`F:/infernix-deepseek-run-logs/bench-20261028-222251` completes B/C/D/D/C/B
in one process and one expert fill, with `complete=true`, no errors and overall
bitwise gate PASS. The frozen pre-DSpark executable is SHA256
`a81370c78d76e824a7f74cc7de3b4266ab04fa825dc45c47ded36854657f4a63`.
Six preliminary GPU kernel/composition qualifications pass; all 42 archived
startup/reload records pass, and all 30 complete generated-ID arrays match
exactly by turn. Each variant contributes two passes and 484 decode intervals.

| Variant | Mean tok/s | Last turns tok/s | Attention ms | CPU ms | GPU ms | Other ms | Computed prefill tok/s | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| B | 4.5016 | 4.7798 | 120.0587 | 55.7939 | 14.7210 | 31.5711 | 7.3814 | PASS |
| C | 7.4547 | 7.7008 | 42.7794 | 54.8735 | 14.3415 | 22.1499 | 9.1957 | PASS |
| D | 8.5312 | 8.3490 | 34.0647 | 53.1044 | 7.5363 | 22.5108 | Not qualified | PASS |

Rates use summed intervals divided by summed decode wall time. Last turns are
diff plus test-log in the last pass of the variant. Other is wall minus the
displayed attention/CPU/GPU spans; upload and writeback are zero. B's pass means
are 235.886 and 208.403 ms/token; C's are 138.772 and 129.516, versus D's stable
117.171 and 117.261. Cold/cache/settle costs therefore affect the baseline:
the balanced observed gain is 1.895x over B, not a universal speed multiplier.
The new reliable D mean is 2.2% below the earlier interrupted-run observation
of 8.7228; that earlier figure is not promoted to a validated final result.

Prefill figures above are aggregate computed-token throughput, not prompt size
divided by time: B computes 4152 tokens in 562.493 s and C 2538 in 276.000 s.
Their different prefix reuse makes this an unequal-work prefill comparison,
not evidence of a prefill kernel gain. D computes only eight new tokens in
5.258 s and does not qualify long-prefill speed. No >=8192-token prefill target
has been measured in this run.

The fill reads 128488091808 bytes for 14877 keys in 552.070 s. Minimum sampled
free RAM is 7565217792 bytes (107 samples), above 4 GiB. Maximum monitored spill
is 63229952 bytes/token (60.3008 MiB), below the unchanged 64 MiB ceiling.
Measured D expert source reads are zero bytes/token; B and C still have cold
expert reads. This is not a claim that all Windows disk activity is zero.
The authorized 90-minute timed lease ends after approximately 28 minutes and
releases its lock. No external process is killed and no production file changes.

The next measured bottleneck is CPU experts at 53.1044 ms/token. The selected
next technique is DSpark target verification grouped by expert, retaining the
canonical arithmetic and target greedy decisions. Its selectively recovered
source is unbuilt/unqualified at this checkpoint and is excluded from the
kernel-wiring commit; no DSpark speedup or 25/300 target completion is claimed.

### DSpark production qualification, 2026-10-29 01:04

The subsequent selective port builds and passes 19 CPU tests and 14 GPU
primitive qualifications across both GPUs. Production evidence is
`F:/infernix-deepseek-run-logs/bench-20261029-004120/`: one Engine, one fill,
coding-2k, draft OFF/ON/ON/OFF, window five, both variants loading the drafter.
The executable SHA256 is
`d3ffcbe76518373efa138e6ce26d21c23e398302f428edacf9d4a16aa09fd789`.

| Variant | Mean tok/s | Last turns tok/s | Accepted draft tokens/round | Attention ms | CPU ms | GPU ms | Other ms | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| D, draft OFF | 4.9598 | 8.4896 | Not applicable | 36.7472 | 53.0945 | 7.5218 | 104.2591 | PASS |
| D, draft ON | 4.1919 | 4.4237 | 1.5440 | 43.1235 | 28.5474 | 15.1831 | 151.7022 | PASS |

All 20 complete generated-ID arrays match the earlier exact D run, including
both active speculative passes. All 30 archived vocabulary-logit records pass
bitwise. Active measured turns accept 298 draft tokens in 193 rounds, from 402
proposals, with no fallback-only turn. Thus the drafter is genuinely active,
but this implementation is slower and is not promoted to the default.

The first OFF pass is cold: 286.7522 ms/token versus 116.4930 in the last OFF
pass. ON passes take 250.2264 and 226.8860 ms/token. Aggregation is summed
intervals divided by summed wall time, not an arithmetic average of rates.
Other is the residual after the three displayed spans and includes draft,
snapshot, transfer and source-read work; it is not a disjoint kernel timer.

The fill reads 129239855264 bytes in 617.1375 s. Minimum sampled free RAM is
4.2693 GiB; maximum sampled decode spill is 88.0352 MiB/token. The user's
00:34 resource-policy change explicitly disables benchmark RAM, spill and
disk threshold stops, retaining telemetry, numerical gates, ownership and
the 90-minute lease. Earlier capped/active-disk aborted attempts remain
adverse evidence and are not reclassified. Native allocation budgets remain
unchanged: runtime allowance 3 GiB and PREFILL_FREEZE=1 for both variants.

The next exact candidate is grouped canonical CPU execution for verification
experts absent from VRAM. The present ON path uploads 733329116 bytes per
committed token (699.36 MiB), spending 32.9935 ms in upload and 21.9971 ms in
host copies. The candidate keeps original weights, groups all verification
tokens per expert, and recombines contributions in the existing rank order.
It is runtime opt-in and unqualified until its own completed A/B/B/A cycle.

### Grouped CPU verification qualification, 2026-10-29 01:45

The next completed cycle is
`F:/infernix-deepseek-run-logs/bench-20261029-012243/`: coding-2k, one fill,
one Engine, DSpark active throughout, GPU/CPU/CPU/GPU verification. The new
route groups each non-VRAM expert's verification columns on the canonical
CPU implementation, retaining original encoded weights and contribution order.
Normal prefill does not use this verification-only route.

| Verification | Mean tok/s | Last turns tok/s | Accepted draft tokens/round | Attention ms | CPU ms | GPU ms | Other ms | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| GPU | 4.1409 | 4.7016 | 1.1637 | 39.5367 | 28.4203 | 12.2731 | 161.2640 | PASS |
| CPU | 4.9399 | 5.0015 | 1.4673 | 41.8567 | 65.6115 | 9.7410 | 85.2227 | PASS |

All 30 archived vocabulary-logit records pass bitwise, and all 20 complete
generated-ID arrays match the earlier exact D run. The 19 CPU checks and
14 GPU primitive qualifications pass, including single/grouped canonical
CPU versus GPU expert outputs on both GPUs. The executable SHA256 is
`83dd5b7a0418171fc7ff1f1417631ae2fd83710eeb48b06956fdd62d0071ed6d`.

The first GPU pass is colder: 273.3889 ms/token versus 209.5991 on the last
GPU pass; CPU passes take 202.3497 and 202.5142 ms/token. Thus the balanced
19.3% rate improvement is not a universal warm speedup. Last-turn rates
use the last pass's diff and test-log turns, weighted by decode wall time.
Upload and host-copy counters fall to zero with CPU verification, while CPU
expert time rises by 37.1912 ms/token. The residual 85.2227 ms/token still
includes draft, snapshots, replay and transfers; it is not a disjoint timer.
The next investigation separates those phases before selecting another change.

The fill reads 129213542560 bytes in 749.6989 s. Minimum sampled free RAM is
4.2563 GiB; maximum monitored spill is 113.8906 MiB/token under the explicitly
uncapped benchmark policy. GPU expert sets stay identical across all passes;
RAM sets can warm and draft-length adaptation is timing-dependent. This run
does not qualify prefill on 8192 computed tokens. DSpark remains globally OFF:
the best previously qualified serial warmed turn rate remains about 8.58
tok/s, and neither the 25 tok/s decode nor 300 tok/s prefill goal is complete.
After qualification, grouped CPU verification becomes the default within the
explicitly selected DSpark backend. Setting
`INFERNIX_DEEPSEEK_DSPARK_VERIFY_CPU_EXPERTS=0` restores the original GPU route.
This does not enable speculative decoding or alter normal prefill.

### DSpark phase attribution, completed 2026-10-29

`F:/infernix-deepseek-run-logs/bench-20261029-020337/` completes one fill,
one Engine and coding-2k OFF/ON/ON/OFF using qualified CPU verification.
All 30 archived logit records pass bitwise; all 20 complete generated-ID
arrays match the earlier exact D reference. The executable is frozen under
`F:/infernix-deepseek-run-logs/frozen-268b107a/` with SHA256
`67ed9ddaf9e2dcb9fcb725867f7b509ab2510e0c8fa7c256f9960a112aeb94a9`.

| Variant | Mean tok/s | Last pass tok/s | Last turns tok/s | Attention ms | CPU ms | GPU ms | Other ms | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Draft OFF | 6.4297 | 8.6837 | 8.5719 | 35.1227 | 52.2973 | 7.3249 | 60.7829 | PASS |
| Draft ON, CPU verification | 4.9549 | 4.8784 | 4.8531 | 37.3278 | 58.6683 | 7.9679 | 97.8581 | PASS |

The cold first OFF pass averages 5.1047 tok/s. Active speculation accepts 236
draft tokens in 250 rounds from 285 proposals (0.944 accepted/round), with no
fallback-only turn. Timing-dependent adaptation mostly selects one proposal,
even though the drafter always computes its five-row block. Draft proposals
and acceptance counts therefore differ from prior runs without changing
the target's exact output.

New request-cumulative phase timers, summed once per measured request and
normalized by decode intervals, attribute 47.8563 ms/token to drafting,
81.3848 to batch verification, 3.6356 to target restore/replay, 2.0955 to
pending snapshots and 4.6914 to drafter synchronization. These scopes are
nested, not additive disjoint components; the round total is 201.1743 ms/token.
The retained-prefix prototype is consequently paused, unbuilt and unqualified,
with sources and patch preserved at
`F:/infernix-deepseek-run-logs/paused-prefix-retention-20261030-104401/`.
It must not be promoted on the earlier hypothesis that replay dominates.

The next selected exact candidate is a runtime-opt-in fixed draft window:
request the configured maximum (still bounded by output/context capacity)
instead of adapting down to one, amortizing the fixed five-row draft cost.
Target verification, correction, rollback and sampling remain unchanged.
`INFERNIX_DEEPSEEK_DSPARK_FIXED_WINDOW=0` retains the measured adaptive path;
the initial default is OFF until its own ABBA qualification.

Minimum sampled free RAM is 4.0517 GiB; maximum monitored spill is 71.6563
MiB/token, logged under the authorized uncapped policy. Computed prefill
across this run totals 2555 tokens in 316.3278 seconds; it is not an 8192-token
prefill qualification and does not establish the 300 tok/s target.

### DSpark diagnostic continuation, 2026-10-30

The first fixed-window adaptive/five/five/adaptive run completed at
`F:/infernix-deepseek-run-logs/bench-20261030-182637/`. Its executable
passed all fourteen prerequisite kernel checks on both GPUs before the fill.
A preceding
attempt using a standalone frozen executable stopped before fill because that
directory did not contain the qualification fixtures; the active run uses the
selected checkout's existing executable and fixtures, without rebuilding them.

A static comparison identifies FP8 attention-output rounding before the drafter's
output-a projection in our path, absent in Delta's DSpark path. A follow-up
checks `C:/AI/strata-0.2/tools/dsv41/dspark_ref.py` and the Strata drafter runtime:
both intentionally round O after inverse RoPE before output-a. The existing
boundary is retained; Delta's difference does not establish an Infernix defect.
Original training-time provenance remains unverified. Target output
equality does not independently qualify drafter proposal quality. Accepted-slot
counts describe prefix survival; they must not be presented as conditional
per-slot accuracy without the corresponding comparison counts.

An independent expert-upload pipeline is being prepared behind
`INFERNIX_DEEPSEEK_DSPARK_UPLOAD_PIPELINE=0/1`, default OFF. Opting in at
construction reserves two pinned-host/device slots before target expert-budget
planning. Runtime OFF/ON comparisons retain those allocations; enabling without
startup reservation is rejected. The candidate preserves expert execution and
recombination order and original weight bytes. The three affected targets build
and all nineteen CPU tests pass. The corrected run's prerequisite fixture also
passes exact OFF/ON draft IDs and confidence bits for widths one through five
on both GPUs, alongside the independent scalar oracle and append/restore/wrap/
rebase cases. Static lifetime review finds no blocking issue. Production-checkpoint
speed and injected-failure execution remain unqualified. It is not a promoted
optimization.

CPU batch weight-decode reuse is also being prepared, initially OFF under
`INFERNIX_DEEPSEEK_CPU_BATCH_REUSE`. The existing fused verification kernel
decodes quantized weights separately for each token; the candidate shares those
decoded values across up to five independent accumulators without changing each
output's canonical separately rounded product/add, reduction and BF16 boundaries.
The new branch builds and all nineteen CPU tests pass, including oracle-backed
and full 5120-by-2304 expert OFF/ON bit comparisons. Grouped CPU/GPU expert
fixtures exercise OFF and ON at widths one, two and five on both GPUs and pass
the next run's prerequisites. T=1, T>5 and the OFF arithmetic paths are retained.
Its separate adaptive-DSpark OFF/ON/ON/OFF run stopped during initialization at
`F:/infernix-deepseek-run-logs/bench-20261030-192750/`; the expert-upload
candidate remains OFF throughout. One unmeasured baseline prime warms the
conversation before all four measured passes, deliberately removing the cold
first-pass bias exposed by the earlier runs. This changed warmup protocol is
not a cross-run speed comparison. The Windows CIM process inventory exceeded
both bounded attempts before the initial fill completed. No full-model gate
or throughput was evaluated; all fourteen GPU prerequisite checks passed.
The process guard now uses the lighter Get-Process inventory when build
ancestry is not required, preserving names, executable paths, deadlines and
fail-closed behavior. CIM remains necessary only for explicitly permitted
Idle/two-job build ancestry checks. The new kernel is not yet promoted.

The primed retry `bench-20261030-194207/` passed all fourteen GPU
prerequisites and all 36 archived bitwise records. All completed turn IDs
matched, but the last measured pass failed on its final turn: rollback needed
8136816 bytes while free physical RAM was 4293435392 bytes, below the retained
4294967296-byte native reserve. The wrapper's uncapped policy does not disable
native allocation admission. The report is incomplete and its overall gate is
NOT_EVALUATED; no CPU batch-reuse speed improvement is qualified or promoted.
The completed pass rates were 4.8022 OFF, 4.8145 ON, 5.0795 ON; the incomplete
last OFF pass is not a comparable whole-pass headline. These diagnostic data
do not replace the required complete ABBA result.

The next same-process primed ABBA retains the same code, workload, toggles and
metrics, but explicitly reserves 4 GiB rather than 3 GiB for host runtime
planning. This takes an additional 1 GiB away from expert residency to leave
more operational headroom; the native 4 GiB physical reserve remains intact.
Both variants receive the same revised capacity. Cross-run throughput is not
a controlled comparison. The Windows inventory change passes 57 CPU guard
tests and remained responsive throughout the interrupted retry.

The revised primed CPU-reuse ABBA completed at
`F:/infernix-deepseek-run-logs/bench-20261030-200443/`, with no run errors,
36 archived bitwise records passing and all 25 complete ID arrays identical
to the exact D reference. The fill admitted 13811 keys from 119698596000
bytes in 468.6958 seconds. Minimum sampled free RAM was 4.8791 GiB.
All four measured passes use the same 4 GiB runtime allowance and the same
adaptive DSpark policy; this is not a cross-run speed comparison.

| CPU batch reuse | Mean tok/s | Last turns tok/s | Attention ms/token | CPU | GPU | Other | Accepted/round | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| OFF | 5.0139 | 5.2935 | 39.4829 | 62.5646 | 8.9713 | 88.4255 | 1.2385 | PASS |
| ON | 4.9980 | 5.2044 | 39.6262 | 63.8248 | 8.9601 | 87.6680 | 1.2374 | PASS |

Batch reuse does not improve this workload: mean throughput is 0.32 percent
lower and the last turns are 1.68 percent lower. It is rejected for promotion
and remains OFF. Neither arithmetic qualification nor the source-level reuse
argument is a measured speed gain. The measured passes compute only eight
cached-boundary prefill tokens per variant, so no 8K prefill rate is qualified.
Average target read counters are 0.5486 MiB/token OFF and 0.1055 ON; the
maximum monitored interval is 306.5781 MiB/token under the uncapped policy.
Target upload/writeback counters do not account for drafter uploads.

The next isolated candidate is the prepared drafter expert-upload pipeline.
Its enclosing draft scope costs 42.7755 ms/token with CPU reuse OFF; this is
an upper bound on the work that upload overlap can affect, not an expected
42.7755-ms saving. Both variants will reserve the same two staging slots at
construction, then switch only upload overlap OFF/ON/ON/OFF after one prime.
CPU reuse and fixed-five remain OFF. A separate unconnected prefill-Op
prototype now offers partitioned FP64; it has not been built or run yet and
cannot affect the current model path or these measurements. Subsequent
qualification built the updated Op and native harness successfully, passed
all twenty CPU tests including prefill geometry, and passed raw-bit
batch/column, future-row isolation, ring-wrap, pitched/count and graph checks
on both GPUs (`prefill-partitioned-gpu0-20261030.log` and `gpu1` on F:).
The maximum reported independent FP64-oracle ratio is 0.993870878, within
the pointwise criterion. No runtime/model caller enables the new profile;
neither a model-level gate nor a speed gain for it is established.

### Qualified drafter upload overlap, 2026-10-30

The primed upload OFF/ON/ON/OFF comparison completed at
`F:/infernix-deepseek-run-logs/bench-20261030-203208/`: one fill, one process,
36 archived bitwise records passing, and all 25 complete token-ID arrays
identical to the exact D reference. Both variants reserved identical two-slot
pinned-host/device staging at startup; CPU batch reuse and fixed-five were
OFF, host runtime allowance 4 GiB, and attention remained partitioned FP64.

| Upload overlap | Mean tok/s | Last turns tok/s | Attention ms/token | CPU | GPU | Other | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| OFF | 4.7450 | 5.0299 | 40.0810 | 68.1464 | 9.1610 | 93.3615 | PASS |
| ON | 4.8952 | 5.1609 | 40.0326 | 69.6542 | 9.2020 | 85.3928 | PASS |

Mean throughput improves 3.17 percent and the last two turns improve 2.60
percent. The enclosing draft scope falls from 45.1167 to 38.4441 ms/token;
these nested scopes are not an additive wall-time decomposition. Minimum
sampled free RAM is 4.5870 GiB. Mean target reads are 0.5672 MiB/token OFF
and 0.1055 ON; maximum monitored interval is 311.1133 MiB/token under the
uncapped policy. Target upload/writeback counters exclude drafter transfers.
Only eight cached-boundary prefill tokens are computed per measured variant,
so no 8K prefill rate is qualified.

The native Engine now enables this qualified upload pipeline by default
when a DSpark drafter is selected; DSpark itself remains explicitly selected.
`INFERNIX_DEEPSEEK_DSPARK_UPLOAD_PIPELINE=0` retains the serial path. Runtime
enabling requires staging reserved at construction and fails before model
mutation otherwise. This is a small component gain, not achievement of
decode 25 tok/s or prefill 300 tok/s. The next bounded candidate is actual
batched partitioned-FP64 target attention: the current verification still
issues one attention call per proposed token. No production binary, launcher,
model, Windows setting or other branch was changed.

The completed first run passes all 30 archived bitwise records and all 20 full
ID arrays match the exact D reference. Adaptive averages 3.4222 tok/s, fixed-five
2.9273; last two turns are 5.0462 and 3.3339 respectively. Accepted draft tokens
per round rise from 1.0290 to 2.6176. Nevertheless, the invocation incorrectly
passed startup settings only in the parent process environment, which this
harness deliberately sanitizes. Consequently HOST_RUNTIME_BYTES=3 GiB,
PREFILL_FREEZE=1 and the disabled-promotion settings were absent. The runtime
budget nevertheless remained 3 GiB through its native default; the missing
explicit setting did not explain the capacity difference. Independently, the
machine offered about 16 GiB less RAM for initial target allocation than the
earlier run, and the fill admitted 13041 keys instead of 14956. The result is
retained as adverse diagnostic evidence,
not used to reject fixed-five under the requested residency configuration or
compared directly with the earlier 8.68 tok/s serial pass. Minimum sampled free
RAM was 6.8040 GiB and maximum monitored spill 406.2031 MiB/token under the
authorized uncapped policy. Verification and restore/replay scopes grew to
200.6589 and 47.0504 ms/token for fixed-five; these nested scopes are not additive.

The corrected adaptive/five/five/adaptive run completed at
`F:/infernix-deepseek-run-logs/bench-20261030-185602/`. Every recorded startup
setting from `bench-20261029-020337/command.json` is now passed with explicit
`--env KEY=VALUE`, including the residency freeze and 3 GiB runtime budget.
The upload candidate remains OFF for every pass, isolating the fixed-window
comparison. All 30 archived gate records pass bitwise and all 20 complete ID
arrays match the exact D reference. The initial fill admits 13579 keys from
117810262176 bytes in 572.4771 seconds. Machine RAM availability is still lower
than in the earlier 14956-key run; cross-day throughput is not a controlled
comparison.

| Variant | Mean tok/s | Last turns tok/s | Attention ms/token | CPU | GPU | Other | Accepted/round | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Adaptive | 3.8511 | 4.6335 | 44.2038 | 70.4415 | 10.2464 | 134.7729 | 1.5654 | PASS |
| Fixed five | 3.7447 | 3.8173 | 61.6592 | 97.2873 | 15.0312 | 93.0647 | 2.6176 | PASS |

Fixed-five does not establish a speed gain and remains an OFF-by-default
diagnostic, not a promoted optimization. Draft cost falls from 38.2894 to
27.1742 ms/token but verification rises from 131.3568 to 155.6675 and target
restore/replay from 13.0892 to 40.0956; those scopes overlap. The warmed last
pass is 4.6377 tok/s adaptive versus 3.8513 fixed. CPU experts at 97.2873
ms/token are the next selected batch-reuse target; a fixed-window diagnosis
alone cannot remove that cost. Minimum sampled free RAM is 5.7378 GiB and
maximum monitored spill is 319.3008 MiB/token under the uncapped policy.
Adaptive computes 2538 prefill tokens at 7.3592 tok/s across cold/cache-miss
turns; fixed-five computes only eight cached-boundary tokens. Neither qualifies
prefill on an 8192-token prompt, and their prefill rates are not comparable.








## DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL port (branch deepseek-1214), 2026-12-15

### Reference locations (notes only, nothing imported yet)

- Project Maya `C:/AI/refs/project-maya` at 58ad9406 (MIT): DeepSeek engine `src/ds4/`,
  server `serve/server.py`, metadata pack writer `tools/ds4/pack_gguf.py`. Known mixed-format
  `mv_any` bug site `src/ds4/ds4_gguf.cu:2031`. Working fork `C:/AI/infernix/maya-fork`,
  branch `infernix-ds41` (local only).
- Strata `C:/AI/refs/Strata-latest` at a88dd186 (MIT). It no longer ships a DeepSeek engine
  (`docs/DEEPSEEK41.md`). `.strata` pack reader: `engine/src/artifact/strata_reader.cpp`,
  `engine/include/strata/artifact/strata_reader.hpp`, `strata_layout.hpp` (format v1.0,
  magic `STRATA\x00\x01`); writer `tools/squant/strata_format.py`. Hy4 pack loaders
  `engine/src/hy4flash/run/hy4_manifest.h`, `hy4_main.hip.cpp`, `hy4_strata_verify.cpp`;
  GGUF Hy4 `engine/src/hy4flash_gguf/`; PLE reader `engine/src/ngram/ple_reader.cpp`.
  These are the starting points for the later `.strata` support phase.
- Unsloth llama.cpp `C:/AI/refs/llama.cpp-unsloth` at f2b957af: GPU SLRU expert cache
  `src/llama-moe-cache.cpp`, DSpark drafter `--spec-type draft-dspark`.

### Chat template

The vendored jinja now supports `**mapping` call arguments and Python chained comparisons
(`1 <= x <= 100`), both used by the official 1214 `chat_template.jinja`. The official
template renders the 10 goldens from the official `encoding.py` byte for byte
(`tests/fixtures/deepseek_v41/chat-1214-goldens.json`). `encoding.py` renders tools only on a
system message, so the tool goldens carry one.

### Baselines on this PC (same GGUF, warm, short prompts unless stated)

| Engine | Setup | Decode tok/s |
|---|---|---:|
| Unsloth llama.cpp f2b957af | experts L37-38 on CUDA1, rest CPU via mmap, ctx 32K | 3.18 |
| same + DSpark 1214 BF16 drafter (n-max 3, 76% accepted, ~3.3 tokens/round) | | 4.04 |
| Maya 58ad9406 | 27 GB VRAM / 96 GB RAM experts, conv-code turns 10-14 | 5.85 |

Raw SSD (unbuffered, IOCP, random offsets in the shards): 13 MB reads 1.69 GB/s at QD1,
2.26 GB/s at QD4; 4.5 MB reads 1.30 GB/s at QD1, 2.12 GB/s at QD4. The drive is not the
6-8 tok/s cap; serial and page-fault access patterns are.

## 1214 prefill qualification, 2026-12-20

Windows, GSQ RCO IQ2_XXS, split 24, SMS 70, first 8192 IDs of long32k-ids,
32 greedy IDs for validation. No prefix reuse. The archived cf442a90
binary with a g5-derived profile, 2048 chunks, ordinary borrowed MoE
and 15126 resident expert records ran at 19.42 tok/s. That profile
differed from the later tests at zero-based output offset 2. Multiple
options and placement changed. Do not infer bitwise parity or a speedup
versus the old binary. The historical 65 tok/s was a shorter chunk.

Current build based on 3ab1a539. PREFILL_ENGRAM_BATCHED is opt-in. The
batched attention front can consume direct Engram rows in a tile and
store the resulting residual in the frame. Missing direct rows use the
column path. The default stays off. Use the existing Engram qualification
on both GPUs before changing projection arithmetic.

Resident profile based on ix-env-m13, 1536 chunk, VRAM reserve 384 MiB,
PREFILL_COLUMNS_BATCHED=1, PREFILL_ATTENTION_BATCHED=1, PREFILL_EXPERT_MAJOR=1,
PREFILL_EM_CPU=0, ROUTED_GROUPED=0, EXPERT_VRAM_PIN_1=11072962560 and
HOST_RUNTIME_BYTES=3489660928 (INFERNIX_DEEPSEEK_ prefix). The runner
kept the RAM guard at 4 GiB. Measure sum of computed tokens divided by
sum of prefill wall seconds, excluding prime. The control has a 256 MiB
staging ring, no tiled attention, no batched indexer or batched Engram.

* pfsweep-20261220-095344, 512 MiB context cache. Prime 50.36, control
  57.14, Engram 53.62, index 52.45, tiled attention 53.52, Engram plus
  index 48.58, all three 49.74, control 49.21 tok/s. No clear win.
* pfring-20261220-102051 stopped at the RAM guard. Its 61.33 tok/s
  tiled 80 MiB observation is provisional. Exclude from aggregates.
* pfconfirm-20261220-104557, 64 MiB context cache, all 15360 experts
  resident. Prime 45.96. In ABBA order, control 47.37, tiled attention
  with PREFILL_EM_STAGING_MIB=80 at 52.97 and 49.54, control 48.67.
  Aggregate 48.01 to 51.20 tok/s (+6.63%). Internal passes dropped from
  17 and 17 to 9 and 10. Timing varies with free VRAM and Engram reads.
  Only two timed passes per configuration. No default change.

Both complete sweeps reproduced the same 32 greedy IDs. This is not a
full logit or KV-state check. No CPU expert rows or storage fallback
in the expert-major counters. The validation script expects a single
prompt, profile counters, prime gate and a cleared prefix cache.

```text
python tests/models/deepseek_v41/check_prefill_sweep.py PLAN.json RESULTS.jsonl STDERR.log
```

Negative tests rejected missing summary, changed ID, reused prefix,
nonzero CPU rows and a missing chunk.

## 1214 prefill scheduling and kernel sweep, 2026-12-20

Same 8192 prompt IDs, 32 greedy IDs and prefix clearing as above. The
dsa1-variants.json plan is relative to the tiled 80 MiB staging profile.
VRAM expert ceilings 18766364672 and 11240734720 bytes, host runtime
allowance 2516582400 bytes, full residency, 64 MiB context cache, split
24, chunk 1536, SMS 70. CPU experts disabled in prefill. EM_FULL_DOT=3
throughout this sweep, including control. All switches below have the
INFERNIX_DEEPSEEK_PREFILL_ prefix except INFERNIX_DEEPSEEK_EM_FULL_DOT.

* dsa1-20261220-111743. Cold 34.56. Controls 49.79, 49.74, 56.15
  (pooled 51.72 tok/s). Single observations in tok/s for DIRECT_COLUMNS
  53.78, Q5 50.29, PAIR_MQA 54.35, EARLY_ENGRAM 58.48, EARLY_UPLOAD
  54.55, INDEXER_BATCHED 50.91, SKIP_CARRY 56.13, EM_SPAN 8192 46.04,
  span with BALANCE 48.66. First five together with span and balance
  63.95. Actual internal partitions 1639+1638+1638+1638+1638+1.
  A requested span is an upper bound. These observations need repeats.
  All 14 passes matched each other and pfconfirm on the 32 IDs. No CPU
  rows or expert storage misses. No full cache or logit comparison.
* dsa2-20261220-120438, lower VRAM ceilings. Stopped at the RAM guard.
  Its four completed passes agreed internally but differed from dsa1
  at generated offset 2, including the control. Exclude from comparisons.
  The first medium-budget attempt failed during pinned allocation with
  cudaErrorAlreadyMapped. The 4 GiB guard remains active.

Two-GPU checks covered the sparse MQA FP64 oracle (worst tolerance
fraction 0.993871), inverse rotary versus separate FP32 attention and
rotation, projection equality at 33 and 128 columns, grouped output_a,
Engram and DSpark. The projection benchmark had a default-stream
initialization race and ignored mismatches. Synchronize before timing
and fail on differences or instability. Re-run passed on both GPUs.
Full-dot modes 0..3 matched the grouped expert control. With tile 4 and
one down row, mode 3 time ratios versus 0 were 0.906 and 0.855
(geometric mean, 12 shapes on PRO and 5080); single rows can regress.
These are kernel checks, not independent full-model FP64 verification.
CPU checks cover the memory planner, scheduling flags, Engram reads,
expert-major plan and prefix frequency rollback (DSpark sampling only).
No wall-time speedup claim for the sampler or change to Qwen defaults.

### Batched compressor prototype

The dsa3-20261220-122553 re-run of the previous schedule completed a
41.53 tok/s cold prime. Its 32 greedy IDs first differed from dsa1 at
offset 22. The RAM guard stopped the next pass (3.4 GiB available).
This run used different placement. Do not mix it into dsa1 or claim
that placement is the cause of the mismatch.

INFERNIX_DEEPSEEK_PREFILL_COMPRESSOR_BATCHED=1 is an opt-in prompt-only
experiment with PREFILL_ATTENTION_BATCHED. Each projected tile pools
contiguous columns with the existing compressor, preserves both tail
slots and commits only completed groups. The first group can start in a
previous tile. Key projection, normalization, rotary and rounding use
the existing multi-column primitives. The indexer retains the per-query
causal count. Group positions consume an extra four bytes per column
only when requested. No change to speculative verification.

The compressor test now links the model runtime including the fast
projection. Native build and both GPUs passed 20 compressor cases each,
FP64 tolerance fractions <=0.317503 for projection and <=0.995018 for
pooling. Projected tiles, repeated graph replay, ragged cuts and final
tails matched the reference words. The paired MQA check now covers
129 and 257 columns too (worst FP64 fraction 0.993871). Both GPUs passed
GEMM equality at T=33/128 including the index key, Engram and DSpark.
Memory planner, runtime switch, scheduling and resident profiler self-test
passed. Full-model speed, logits, and state equivalence remain unverified.

### Windows inter-GPU transport check (2026-12-20)

Goal: determine whether the PRO 4000 (0) and 5080 (1) can bypass host memory
for exact payload transfers. Both use WDDM. NVIDIA topology reports GNS for
reads and writes in both directions. CUDA cudaDeviceCanAccessPeer returns 0
both ways. VRAMShare requires native Linux and a modified nvidia-drm module.
No driver or model code was changed.

Run tests/models/deepseek_v41/probe_handoff.py under the GPU lock and normal
preflight with PCI_BUS_ID and CUDA 13.3. Per size and direction, one warmup
then seven alternating-order samples per method, median completed wall time
(including Python submission), every payload checked byte for byte. 80 KiB
took 74-75 us via the peer API and 77-79 us via pinned staging. At 48 MiB:

| direction | peer API | pinned 1 MiB | 2 MiB | 4 MiB | one piece |
|---|---:|---:|---:|---:|---:|
| 0 to 1 GiB/s | 3.029 | 3.027 | 3.023 | 3.006 | 2.711 |
| 1 to 0 GiB/s | 2.855 | 2.838 | 2.839 | 2.834 | 2.588 |

At 6 MiB + 34 bytes, the peer API measured 2.904/2.737 vs 2.907/2.650
GiB/s with two 1 MiB slots. All payloads matched. Peer API completion is
not proof of direct DMA. Keep the existing two-slot BulkHandoff. No
end-to-end improvement inferred. Resident GPU transfers are distinct from
expert uploads whose source is host RAM. Log F:/infernix-tmp/peer-probe.log.
