# Mistral 5 Nano artifact compatibility

Phase 0, 2026-12-21. Lightning Infer baseline c74c0c03. Neither candidate is a
drop-in Flash artifact. Start qualification with the local Basalt file. It
provides the existing comparison target and can supply expert byte ranges
without a second weight download. WaveCut is a useful independent conversion
reference. Byte identity between the two releases remains unverified.

## Local Basalt evidence

Inspected the directory and metadata of
`Mistral-5-Nano-Preview-MXFP4.basalt`
(59,214,119,810 bytes). The local download log names
[jesdga's release](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/tree/3a5683425369909fd2b9cb48fb8793567c6e156b).
The local revision and whole-file digest are unverified. SHA-256 of both
[upstream params.json and tekken.json](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18)
matched the source hashes in `meta.checkpoint` (prefixes 71eac6d5 and 27aeaa4a).
This verifies source metadata provenance only. The four shard fingerprints
in `meta.sources` cover sampled ends and sizes.

The [Basalt container](https://github.com/jesdga95/basalt/blob/d0f35a8fe93cdb03b06fa1c14885037577fe37ba/include/basalt/core/model_format.hpp)
has magic BASALTMF, version 2 and eight entries. To reproduce the inventory,
read eight little-endian 128-byte records at byte 64 (64-byte name, u64 offset,
u64 size, 48 trailing bytes). Four entries hold tokenizer merges, token types,
configuration and vocabulary. The other four are below.

| Entry | Absolute offset | Bytes | Interpretation |
|---|---:|---:|---|
| experts | 18,874,368 | 49,627,004,928 | Routed expert blobs |
| experts.layout | 49,645,879,296 | 930 | v6 text directory |
| gguf | 49,647,976,448 | 9,554,886,656 | Raw tensor bytes without a GGUF header |
| meta | 59,204,698,112 | 9,421,698 | JSON including params, gguf_kv and tensors |

All 29 layout rows have both types 39 and relative offset
`row * 512 * 3342336`. Each blob is up then down without a gate.
Each matrix costs `768 * 4096 / 32 * 17 = 1671168` bytes. The entire
section balances exactly. The 28 backbone MoEs and single MTP MoE account
for the count. Verify ordinal mapping independently before binding MTP.
The tensor directory contains 636 F32, 253 BF16 and 159 MXFP8 entries,
including MTP and vision through v.blk.29 and the projector. The checkpoint
notes distinguish release and converter-selected block-32 scales for E4M3.
Preserve those distinctions when comparing dense weights.

## WaveCut evidence

The [pinned card](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all/blob/55c9994c9eede4b72edbbdb9d7a66b7f0c0570c0/README.md)
identifies the same Preview base and a 57.79 GiB NInfer-all v4 artifact
for release 2026-12-18.7 or later. It reports Tekken v15, a tool-aware
template, Pixtral and MTP with an extra Q4_0 output copy. No WaveCut
payload was retrieved. Its source checkpoint revision remains unconfirmed.

* [v4 framing](https://raw.githubusercontent.com/iamwavecut/ninfer-all/b7df5111932210fba62f4fd21dd8cba6c4d6916c/tools/artifact/v4.py)
  uses NINFER ending in bytes 00 04 and a section directory.
  [Lightning framing](../../tools/artifact/framing.py) expects 00 03.
  A v4 reader must resolve storage and validate sections before translating
  model bindings. Changing the suffix or magic cannot perform this conversion.
* [WaveCut converter](https://raw.githubusercontent.com/iamwavecut/ninfer-all/b7df5111932210fba62f4fd21dd8cba6c4d6916c/tools/convert/mistral5.py)
  pairs E2M1 lanes j and j+16 in ggml order from adjacent source nibbles
  and retains one E8M0 exponent per 32 values. Basalt declares the same
  ggml representation. Test scale position, nibble order, row orientation
  and expert order against source bytes before sharing mapped ranges.
  The converter also supports coded BF16 and MXFP8 projections. Inspect
  actual per-tensor encodings before assuming equivalent dense precision.
* Both cards name the same base. Follow the [Mistral weight license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/LICENSE.md)
  separately from [Basalt MIT](https://github.com/jesdga95/basalt/blob/d0f35a8fe93cdb03b06fa1c14885037577fe37ba/LICENSE)
  and [NInfer-all Apache 2.0](https://raw.githubusercontent.com/iamwavecut/ninfer-all/b7df5111932210fba62f4fd21dd8cba6c4d6916c/LICENSE).
  Preserve applicable notices for any future reuse. No code was imported.

## Lightning reuse and blockers

Compare the [Flash inventory](mistral5-port.md) with local `meta.params`
and [WaveCut validation](https://raw.githubusercontent.com/iamwavecut/ninfer-all/b7df5111932210fba62f4fd21dd8cba6c4d6916c/src/models/mistral5/model.cpp).

| Boundary | Reusable starting point | Nano work |
|---|---|---|
| Conversion | [Flash pattern parser](../../tools/convert/mistral5_gguf.py) | Translate Basalt metadata into v3 bindings and checked external ranges. Its 72 pattern positions collapse to 44 blocks (32 GDP, 8 attention, 4 dense, 28 attached MoEs). Basalt tensor names retain pattern indices. Map explicitly. |
| Geometry | [TextConfig](../../src/models/mistral5/config.cpp), three streams and one KV head | Use width 3072, GDP 24 heads with 128/64 dimensions, attention 16 × 256, index 4 × 128 and top-2048. Check fused projection splits and FP8 index/cache semantics. |
| Mathematics | [Reference forward](../../src/models/mistral5/reference/forward.cpp) | Flash conversion requires logit bias and config requires a negative decay floor. Nano selects ten of 512 using score-space bias after sigmoid and has null GDP floor. Test ranking separately from normalized weights and include decay below -20. |
| Expert storage | [Type 39 binding](../../src/models/mistral5/gguf_storage.cpp) and [32-value block traits](../../src/core/weight.h) | Validate section bounds and matrix strides. Add MXFP8 decoding or exact offline expansion for dense tensors. Keep MXFP4 separate from NVFP4. |
| Execution | [CPU dispatch](../../src/models/mistral5/cpu/expert.h), [GPU program](../../src/models/mistral5/program.cpp), [MTP](../../src/models/mistral5/mtp.cpp) | CPU and MTP accept Flash IQ2_XXS/Q2_K or FP32 pairs. The grouped Flash GPU path also specializes on that quantized pair. Qualify MXFP4 up/down on each route, including the one-layer depth-three drafter and rollback. |
| Frontend | [Tekken](../../src/models/mistral5/frontend/tekken.cpp) and [chat](../../src/models/mistral5/frontend/chat.cpp) | Compare exact token IDs, tool calls, reasoning delimiters and image placeholders. Check 30 vision layers, patch size 14 and merge size 2 against actual bindings. |

First verify packed rows with an independent exact decoder, then use FP64
oracles for routing, recurrence and projections. Compare logits on identical
tokens before attributing differences to execution. The inventory above used metadata only.

## Initial Basalt throughput control

Use Python 3.11 and an already loaded local server. Run
`python tests/models/mistral5/bench/nano_baseline.py --record requests.jsonl`
with a new private transcript path outside the repository. Each line contains
the full request including visible prior answers. Replay those inputs when
comparing engines. The generator alone does not freeze model responses.

Basalt 0.10.0, Nano MXFP4, GPU order 1,0 reported by the server, peer mode,
INT8 KV, 1,048,576 positions, dynamic vision, ten slots, one active client.
Direct local API, no proxy compaction. Greedy temperature 0, high effort,
1,280 synthetic event rows, 2,048 completion tokens per turn including reasoning.
A throttled checkpoint download was active during these preliminary measurements.

| Run | New prompt tokens by turn | Cached tokens | Decode tok/s by turn | Median across turns |
| --- | --- | --- | --- | --- |
| First | 11866 / 534 / 537 | 0 / 11865 / 12398 | 93.7 / 113.1 / 99.3 | 99.3 |
| Recorded repeat | 1 / 534 / 537 | 11865 / 11865 / 12398 | 95.4 / 110.1 / 99.2 | 99.2 |

The first prompt took 28.999 s at 409.2 new tokens/s. The repeat reused
almost the entire first prompt. Neither run measures cold model startup.
All six responses hit the length limit. These runs measure throughput only.
No correctness, long-context, multi-client or cross-engine conclusion yet.
The target remains at least 2,000 prefill tokens/s and faster decode than
Basalt with equivalent quality on matched workloads and five repetitions.

## NVFP4 source checks

For the [sojufx repack](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview/tree/5d2bd225d8166ca954b4a6f949d3394c51673505),
use Python 3.11 in the conversion environment. Run
`python -m tools.convert.mistral5_nano <directory> --index-only` to check
expert names without payload files. Omit the flag to check ranges across the
indexed tensors and the shapes, types and sizes of all expert matrices.
This does not validate weight hashes or create a runnable artifact.

The pinned index has 90,557 tensors, including six entries per expert for
14,336 trunk experts and 512 MTP experts. The Megatron names count sublayers,
including E, whereas the runtime combines each E with its preceding mixer.
The row reader uses packed E2M1 low nibble first, one E4M3 scale per 16
columns and an FP32 multiplier per matrix. Set NANO_NVFP4_ROOT to the local
directory to include the optional real-data test in test_mistral5_nano.py.
On shard four, six rows from both projections of predictor expert 103 matched
the independent scalar FP64 decoder exactly (14,592 values). This checks
storage interpretation only, not the quality of the repack or GPU arithmetic.

## Native Tekken input

Run `tests/models/mistral5/tekken_reference.py --tekken <tekken.json> --out-dir <dir>`
with the conversion interpreter. Pass the resulting vocabulary and vector
files to `infernix_mistral5_tekken_test`. The reference reads the native
pattern and token bytes directly, independently of the runtime byte map.
On Nano v15 and the Flash GGUF control, both vocabularies were byte-identical.
The C++ scanner, token IDs and round trips agreed on 4,587 strings and 92,920
tokens for each input route. This does not cover chat template equivalence.

## Text, predictor and vision layout

The pinned Native Nano checkpoint uses 72 sublayers grouped into 44 runtime
blocks. The text bindings cover 1,081 weights and 112 companion FP32 scales.
The vision inventory checks 276 BF16 tensor names, including the patch merger,
30 transformer layers and both projection layers. It does not execute vision.
The four source headers account for 66,203,206,078 payload bytes, of which
52,546,359,296 are routed expert values and scales including MTP. The initial
header check used bounded header reads while the remaining files downloaded.
Deliberately corrupting the dtype of a GDP projection and a dense FFN scale
caused the expected failures. Run the full inspector again on verified files.

The [Mistral predictor](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/nemotron_shortcut/nvidia/mtp.py)
uses the [shortcut block](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/nemotron_shortcut/nvidia/model.py)
when shortcut routing is enabled. The extra MTP shortcut normalization binds
to the projected input before attention. The shared FFN still consumes the
post-attention residual. The two normalization weights are distinct.

## Routing and MTP regression checks

The optional MoE field `router_bias_space` defaults to logit for existing
artifacts. Score mode ranks sigmoid(logit) plus bias, with ties to lower IDs.
Both policies normalize the unbiased sigmoid values. A null GDP decay floor
uses the existing no-clamp code path. Numeric floors must stay negative.
The opt-in `mtp_shortcut` path requires a predictor and a separate shortcut
norm at `text/mtp/moe/shortcut_norm`.

On two GPUs, the tiny Q8 model with score bias and null floor passed 24-token
decode against the CPU reference (worst relative logits L2 2.49e-6), chunked
FP32 prefill (2.11e-6) and tensor core prefill with half caches (4.81e-4).
The tiny FP32 predictor with separate shortcut norm matched routes and top-1
through cache-only rows and rollback (worst relative L2 2.55e-7). The original
logit-bias control also passed decode, prefill and MTP. These are policy tests
on synthetic weights, not a Nano model benchmark.

## Compact source artifact and CUDA projection

Run the following from the repository root in the conversion environment.
Keep generated files and transcripts outside the checkout. The GPU commands
require an idle machine, resource checks and the workspace lock for each run.

```text
python -m tools.convert.mistral5_nano_artifact <root> <output.infernix>
python tests/models/mistral5/nano_fixture.py <root> <trunk.bin> --prefix layers.66.experts.0
python tests/models/mistral5/nano_fixture.py <root> <predictor.bin>
infernix_mistral5_nano_nvfp4_test 0 <trunk.bin> <output.infernix> text/blocks/39/moe/experts/0
infernix_mistral5_nano_nvfp4_test 1 <predictor.bin> <output.infernix> text/mtp/moe/experts/103
```

All four files matched the LFS digests for the pinned revision. The source
artifact references their full file ranges. Each of 29 expert tables contains
512 records, each with six little-endian uint64 logical offsets. W1 then W2
each supply codes, block scales and a global multiplier. Offset zero refers to
the beginning of the entry payload. Each shard contributes its entire header
to the logical address space. The 16 conversion tests include checking all
89,088 offsets against individual safetensors entries. The C++ reader also
rejected a corrupted table with aliased W1 and W2 offsets.

The initial per-plane JSON representation took tens of seconds per test
process and 16,793,600 entry bytes. The compact version takes 5,603,328 bytes.
Opening its directory took 34–47 ms across eight tests. Earlier process wall
time and later directory timings have different boundaries. Neither includes
materializing the full model.

Both GPUs matched raw fixture bytes from original safetensors files. CUDA
projection relative L2 against independent scalar FP64 was at most 1.64e-7
on those fixtures and 1.71e-7 on synthetic inputs. Times below are medians
of five CUDA event intervals, each containing 128 calls on resident data.
The matrices can fit in L2. Inputs are FP32. Transfers, the activation,
routing and the rest of the model are excluded.

| GPU | Source | Up microseconds | Down microseconds |
| --- | --- | ---: | ---: |
| PRO 4000 | Layer 66, expert 0 | 11.83 | 12.89 |
| RTX 5080 | Layer 66, expert 0 | 9.48 | 10.31 |
| PRO 4000 | MTP, expert 103 | 13.89 | 13.55 |
| RTX 5080 | MTP, expert 103 | 9.70 | 9.67 |

The PRO 4000 also took 51.89 microseconds on the first synthetic up run.
Clock state and cache effects remain unisolated. Do not extrapolate model
throughput from these figures.

### Native execution on two Blackwell GPUs

The compact v3 artifact now runs through the Mistral 5 text program.
Use the Nano converter and retain its original shards. The loader rejects
other expert geometries. Each projection frame consists of 1,572,864 bytes
of E2M1 pairs, 196,608 E4M3 scales and one FP32 multiplier. The device cache
pads the frames, the CPU lane consumes them without padding. A frame is
local to Nano and must never go through the general swizzled NVFP4 loader.

The program reads BF16 matrices directly. It expands vectors, convolution
taps and router weights to FP32. The 104 companion qscales outside MTP are
assumed to be quantizer metadata and are skipped. This assumption still
needs an independent full-model reference. The batch path rounds dense
inputs to BF16 for WMMA when T >= 16 and K is divisible by 32. Disable
tensor prefill with `--exact-prefill` for component comparisons. The
decoder uses FP32 accumulation. No Plancia preset changes are needed for
these tests. Basalt remains the production engine.

Run the GPU executables one at a time under the workspace GPU lock.
Use `infernix_mistral5_nano_dense_test` and
`infernix_mistral5_nano_group_test` with device 0 and 1, plus
`infernix_mistral5_cpu_expert_test`. Against the FP64 references,
the CPU pair L2 error was 2.93e-7 or less for Nano, the grouped CUDA
decode error was 1.91e-7 and the tensor expert projections were within
3.05e-4. The BF16 tensor test includes partial tiles (71 tokens and
123 channels) and requires each row to stay below 0.004 relative L2.
These checks do not establish end-to-end equivalence across quantizations.

### Frozen coding replay

Record the requests with `tests/models/mistral5/bench/nano_baseline.py`
on the idle Basalt server, using 1,280 rows, 2,048 output tokens and
`--record requests.jsonl`. Keep the recording local. The first Basalt
run starts without a cached prompt. The second run records the visible
assistant text for the next turn. Replay only the messages, setting
effort and length explicitly. The runner is greedy. Example arguments
for `infernix_mistral5_run` with device order PCI_BUS_ID (PRO 4000, 5080):

```text
nano-compact.infernix --host-experts --split 26 --context 24576 --cache-gib 14,7
--half-caches --prefill-tokens 1024 --span-tokens 8192 --warm 2 --max-tokens 2048
--effort high --chat-jsonl requests.jsonl --routes-out coding.routes
```

All turns run in one process. This first experiment reprocesses the
full transcript, keeping expert residency and promotions. Basalt 0.10.0
uses MXFP4 with INT8 KV, 10 slots, GPU order 1,0 and a 1M ceiling.
Lightning Infer uses NVFP4 with FP16 KV, a single sequence and 24,576
allocated positions. It reports one extra input token and processes
the last prompt token in the decode timer. This is a comparison of the
two configurations, not an isolated kernel speedup. Only turn one
compares full prefill. Throughput includes reasoning tokens. Hitting
the length cap does not certify a complete or correct coding answer.

| Task | LI prefill tokens | LI prefill tok/s | Basalt uncached tokens | Basalt prefill tok/s | LI decode tok/s | Basalt decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Ledger | 11,866 | 994.2 | 11,866 | 409.2 | 24.59 | 93.7 |
| Atomic rollback | 12,399 | 1,021.9 | 534 | 340.4 | 24.93 | 113.1 |
| Durable snapshots | 12,935 | 1,009.0 | 537 | 328.0 | 24.98 | 99.3 |

The native process loaded in 75.65 s including 69.86 s for residency
(20.99 GiB of experts on device and 26.26 GiB in RAM). Excluding load,
37,200 prefill tokens took 36.89 s (1,008.44 tok/s) and 6,144 generated
tokens took 247.44 s (24.83 tok/s). The three-turn decode median was
24.93 versus 99.3 tok/s on Basalt. A repeat on Basalt with the initial
prompt cached measured 95.4, 110.1 and 99.2 tok/s. No speed claim for
a 1M LI window, output quality or production readiness follows from this.
The first full prefill is 2.43 times Basalt and falls short of the
2,000 tok/s promotion target.

### MTP verification

Run `infernix_mistral5_mtp_test` with these arguments:

```text
nano-compact.infernix --paired --split 26 --repeat 3 --fixed-slots 4200 1850
--tokens 128 --placement coding.routes paired.txt
```

The UTF-8 prompt without trailing newline was
"Build a Python 3.11 event ledger for (sequence, account, amount) tuples. Support duplicate delivery, replay in order and account totals. Provide complete code with unittest cases."

With the full MTP head on the 5080, fixed residency from the preceding
workload and no explicit reasoning setting, serial runs measured 37.27,
37.77 and 37.63 tok/s. Paired verification measured 43.98, 44.12 and
44.35 tok/s. Median gain was 17.22%. Each run accepted 50 of 77 drafts,
all greedy IDs matched, and the bitwise checks covered rejection,
acceptance and continuation. The small MTP FP64 test passed with
2.55e-7 worst relative L2. This short paired result does not measure
the long conversation. The replay runner uses ordinary greedy decode.

### Prefix replay with fixed placement

From the full-run command remove `--warm 2` and `--routes-out coding.routes`,
change span to 13312 and add `--reuse-prefix --placement coding.routes
--decode-mode 659`. Keep the 2,048-token limit. The benchmark restores a
saved state only when every saved token matches. It includes checkpoint
transfer time in prefill. This variant benefits from placement learned
on the same workload. Span, placement and decode options all changed.

| Turn | Reused | Fresh | LI prefill s | Basalt prefill s | LI decode tok/s |
|---|---:|---:|---:|---:|---:|
| 1 | 0 | 11,866 | 14.031 | 28.999 | 26.64 |
| 2 | 11,866 | 533 | 1.511 | 1.569 | 26.66 |
| 3 | 12,399 | 536 | 1.519 | 1.637 | 26.64 |

Load increased to 125.65 s. Initial prefill fell to 845.72 tok/s.
Aggregate decode on 6,144 tokens was 26.65 tok/s against 101.45 on
Basalt (101.28 on its recorded repeat). The hashes of all three
recorded requests match the replay input. Basalt's initial run has
matching user prompts and token counts but lacks full request hashes.
The two runners differ by one token in prompt accounting.

For the next comparison, hold placement, span, prompt and decode options
fixed. Measure MTP on the full replay and profile dense BF16 traffic and
router waits on that same run. Retain the short rejection and continuation
checks as regression tests. Before promoting a preset, verify the qscale
assumption, long-context correctness and task completion independently.
