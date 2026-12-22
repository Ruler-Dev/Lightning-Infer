# Mistral 5 Flash port (branch `mistral5`)

Working ledger for the port of Mistral 5 Flash 422B (GGUF architecture `mistral5`) from
DwarfStar (antirez/ds4, MIT) to Lightning-Infer. The contract is
`C:\AI\infernix\MISTRAL5-BRANCH-PROMPT.md`. Nothing in this file has been built or run on a GPU
yet; every number below comes from the GGUF header unless it says otherwise.

## Phase 1: inventory (2026-12-19)

### Source file

`antirez/mistral-5-flash-gguf`, `NemoChonk-Flash-422B-A24B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf`,
143,609,595,264 bytes, SHA-256 `82751e3a…e5f6` (full value in
`C:\AI\plancia\data\catalog.json`). User's choice on 2026-12-19 over the 158 GB Q2_K file, so
that every expert can be resident. Download queued in Plancia behind the Nano download; target
`C:\AI\models\mistral-5-flash-gguf\`.

The header was read from the first 40 MB of the file over HTTP. Parsed copy and the parser:
`C:\AI\infernix\mistral5-run\inventory\flash-iq2-xxs-q2k.header.json`, `gguf_head.py`.
GGUF v3, 42 metadata keys, 1,454 tensors, tensor data starts at byte 5,662,848. The language
part ends at 130.58 GiB; the rest of the file (about 3.16 GiB) is the BF16 vision encoder with
its own GGUF directory at the next 64 KiB boundary (not parsed yet).

### Geometry

| Key | Value |
|---|---|
| blocks | 56 |
| width | 5,632 |
| vocabulary | 262,144 (Tekken, 1,000 special tokens, BOS 1, EOS 2) |
| context | 1,048,576 |
| wide residual | 3 streams, `max_forget` 0.1 |
| recurrent mixer (`gdp_*`), 40 blocks | 40 q/k heads x 128, 40 v heads x 64, conv kernel 4, 3 Householder steps, decay lower bound -20 |
| softmax attention (`attn_*`), 12 blocks | 32 heads, 1 KV head, key and value length 256 |
| attention index (`idx_*`, `dsa.*`) | 8 heads x 128, top-k 2,048 |
| MoE, 36 blocks | 512 routed experts, 10 used, 1 shared, latent width 1,536, expert width 7,168, weight scale 3.16, router bias in logit space, squared ReLU with tanh clamp scale 16 |
| dense FFN, 4 blocks | width 22,528 |
| MTP | 1 predictor layer with its own attention, index and 512-expert MoE |
| norm epsilon | 1e-5 |

`hybrid_layer_pattern` is
`M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-`
(92 characters: 40 `M`, 36 `E`, 12 `*`, 4 `-`). From the tensor table:

- recurrent mixer in blocks 0, 2, 4, 6-8, 10-12, 14-16, 18-20, 22-24, 26-28, 30-33, 35-37,
  39-41, 43-45, 47-49, 51, 52, 54;
- softmax attention in blocks 5, 9, 13, 17, 21, 25, 29, 34, 38, 42, 46, 50;
- dense FFN in blocks 1, 3, 53, 55;
- MoE in blocks 5-7, 9-11, 13-15, 17-19, 21-23, 25-27, 29-32, 34-36, 38-40, 42-44, 46-48,
  50, 51.

So a block holds one or two sub-blocks, not always a mixer plus an FFN.

### Weights by storage type

| Type | Tensors | GiB | Use |
|---|---:|---:|---|
| Q2_K | 37 | 63.74 | `ffn_down_exps` [7168, 1536, 512] per MoE block, and the MTP one |
| IQ2_XXS | 37 | 50.08 | `ffn_up_exps` [1536, 7168, 512] per MoE block, and the MTP one |
| Q8_0 | 530 | 16.34 | every dense projection, token embedding, output head |
| F32 | 850 | 0.42 | router weights [5632, 512], norms, convolutions, residual vectors |

Largest dense classes: `gdp_k` 3.42 GiB, `gdp_v` 1.71, token embedding 1.46, output head 1.46,
shared experts 2.88 (up and down), `gdp_q` 1.14, `gdp_gate` and `gdp_out` 0.57 each, attention
q and output 0.55 each, dense FFN 1.00, latent projections 0.62, router 0.39.

One routed expert is 2.707 MiB (up, IQ2_XXS) plus 3.445 MiB (down, Q2_K), 6.152 MiB in all, and
every expert has the same size. There are 18,432 routed experts (110.74 GiB) plus 512 MTP
experts (3.08 GiB). Dense weights: 13.57 GiB inside the blocks (about 0.25 GiB per block,
evenly spread) and 3.19 GiB outside (embedding, head, MTP).

### Memory plan for this PC (arithmetic only, not measured)

| Where | Budget | Contents |
|---|---|---|
| RTX PRO 4000, 24 GiB | 0.4 headroom, 2 state and workspace | blocks 0-35 dense (8.7 GiB); about 12.8 GiB of experts (about 2,080) |
| RTX 5080, 16 GiB | 1.2 desktop and headroom, 2 state and workspace | blocks 36-55 dense (4.8), output head (1.46), MTP dense (0.27); about 6.3 GiB of experts (about 1,020) |
| Pinned RAM | about 96 GiB of the 106-110 free | the other 15,330 experts (94.3 GiB), token embedding (1.46, row lookups only) |
| SSD | none planned | spill only if the measured RAM budget is smaller |

About 17% of the routed experts fit in VRAM. The MTP experts (3.08 GiB) and the vision encoder
(3.16 GiB) are not in the table: with both in RAM the reserve is 4-8 GiB, the lower bound the
user asked for. The split point, the state and workspace sizes and the pinned-RAM ceiling
are assumptions until phase 5 measures them.

Per token, 36 MoE blocks x 10 experts read 360 x 6.152 MiB = 2.16 GiB of expert weights,
close to the 2.0 GiB of DeepSeek-V4.1-Flash-1214 (40 x 6 x 8.6 MiB) that this branch decodes at
20-23 tok/s. That is a reason to expect the same order of magnitude, not a prediction.

### Differences from the DeepSeek port that shape the work

- All experts have one size and two matrices, so the expert size classes collapse to one, and
  "up" can be computed before "down" arrives.
- The router of a block runs before its mixer: misses can be staged one sub-block earlier than
  in DeepSeek.
- No Engram table: no per-token SSD row reads.
- 40 recurrent sub-blocks carry fixed-size state; only 12 sub-blocks keep KV rows. The prefix
  cache needs recurrent-state snapshots, as the Qwen3.5 hybrid cache already does.
- IQ2_XXS and Q2_K experts are 3-D stacked tensors `[in, out, 512]`: one GGUF tensor per block
  and matrix, expert `e` at a fixed stride. The external-GGUF records need a stride form.

### Operation mapping

`C:\AI\infernix\mistral5-run\inventory\m5-forward-reference.md` transcribes DwarfStar's CPU
reference operation by operation, with DwarfStar line numbers and the closest Lightning-Infer
op for each. It was produced by a read-only agent; its sections D and E are second-hand and
only the items marked "checked" below were confirmed against this tree.

Model facts taken from it (to be re-read in the code when each op is written):

- Pattern: `M` recurrent mixer, `*` attention, `E` an MoE fused into the block of the preceding
  mixer character, `-` a block with only a dense FFN. Flash is 16 `M`, 24 `ME`, 12 `*E`, 4 `-`.
- Wide residual: read `sum_k sigmoid(read_k) * R_k`; write
  `R_k = (1 - 0.1 * sigmoid(-retain_k)) * R_k + 2 * sigmoid(write_k) * u`. No mixing across
  streams.
- MoE: the router reads the residual from before the block's mixer, the shared expert reads it
  after. The bias only affects selection; weights are `3.16 * softmax(logsigmoid(logit))` over
  the top 10. Expert activation `relu(16 * tanh(x / 16))^2`, two matrices.
- Attention: no positional encoding, no sinks, no window, separate K and V rows of 256. The
  index only matters above 2,048 rows of context.
- Recurrent mixer: one decay then three sequential delta updates per token; state
  40 x 128 x 64 FP32 per layer; gate applied before the grouped RMS.
- Norms: RMS at 1e-5, except the two index LayerNorms (bias, 1e-6).
- The CPU reference is pure FP32; DwarfStar's CUDA path quantises input activations only in its
  fast Q8_0 and MXFP4 products.
- State: 30,720 bytes per token plus about 66 MB fixed.
- MTP: one greedy draft token, verified in a two-row pass; on rejection the recurrent state is
  swapped back to a snapshot.

Gaps in Lightning-Infer:

| Gap | Status |
|---|---|
| No `QType` for GGUF Q2_K (`src/core/weight.h`); the down experts are Q2_K | checked: the DwarfStar GPU kernel header in `ds4_experts.cu` already serves Q2_K, the type and the loader path are missing |
| No AVX2 CPU expert kernel for Q2_K (only the ggml-quants reference dequantiser) | checked; without it RAM-tier experts must be uploaded, not computed on the CPU lane |
| Expert paths assume gate + up + down SwiGLU; Mistral 5 has up + down with squared ReLU | from the agent |
| Gated-delta op has fixed 128 x 128 state and one update per token; Mistral 5 needs 128 x 64 and three updates | from the agent |
| Router op capped at top-8; Mistral 5 uses 10 | from the agent |
| `sparse_mqa` reuses K as V and always adds a sink | from the agent |
| Reusable as is: `manifold_hc_pre_norm_fp32`, `manifold_hc_post`, `projection_fp32`, `weighted_relu_scores`, `prefix_topk` | from the agent |

Not determined yet: whether the MTP attention history is rebuilt after prefill or restore; the
bodies of DwarfStar's IQ2_XXS and Q2_K float expert kernels and its Q8_1 activation rounding;
DwarfStar's pre-tokeniser against `mistral-common`; Lightning-Infer's `dynamic_grouped_conv`,
`candidate_selector` and `offloaded_sparse_moe` against the Mistral 5 shapes.

### Order of work after the inventory

1. Loader: `GGUF_Q2_K` type, stride records for the stacked expert tensors, metadata-only
   converter recipe `mistral5_gguf`, Tekken tokenizer and chat template.
2. Oracle: DwarfStar's CPU forward built as a test tool; FP64 per-op oracles.
3. `src/models/mistral5/` with new ops for the mixer, the dense attention with index, the
   wide residual and the two-matrix expert; one GPU, slow.
4. Q2_K CPU expert kernel, then residency on two GPUs.

## Phase 2: loader and frontend (2026-12-19)

Nothing in this phase loads the model or touches a GPU. The model file was still downloading,
so every check below ran against a sparse file holding the real 5,662,848-byte header of the
`IQ2_XXS+Q2_K` release and zeros for the tensor data.

### Converter recipe `tools/convert/mistral5_gguf.py`

Metadata-only artifact over the unchanged GGUF, as `deepseek_v41_gguf.py` does:

- Config derived from the `mistral5.*` keys only (no Hugging Face directory is needed). The
  `hybrid_layer_pattern` is parsed into 56 block records `{mixer, ffn}`.
- 1,380 dense parameters bound as objects inside one external file record (17,995,424,684
  bytes: Q8_0 matrices as `gguf_q8_0` / `gguf_blocks_v1`, F32 vectors as `fp32`).
- 36 expert pairs plus the MTP pair as byte extents in `gguf_storage.json`, each with
  `expert_bytes` (up 2,838,528, down 3,612,672; pair 6,451,200). Routed expert bytes
  118,908,518,400; MTP expert bytes 3,303,014,400.
- The recipe fails if the tensor table holds a tensor it does not bind or lacks one it expects:
  on the real header all 1,454 tensors are accounted for.
- `tekken_vocabulary` resource: the 262,144 GGUF token strings, length-prefixed.
- The appended vision GGUF is located at the next 64 KiB boundary and recorded; on the sparse
  file that probe reads zeros, so it is **not exercised yet**.

Run: `--plan` prints the report; a real write produced a 4,845,568-byte artifact. The C++
reader for this storage record does not exist yet.

### Tekken tokenizer `src/models/mistral5/frontend/tekken.{h,cpp}`

Hand-written scanner after DwarfStar's `bpe_tokenize_tiktoken` (tekken branch) and rank BPE
over the vocabulary; ids below 1,000 can never come out of text.

- Oracle: `tests/models/mistral5/tekken_reference.py`, one `regex` pattern plus the tiktoken
  BPE over a bytes-to-rank dict. It is an independent implementation of **this project's reading
  of DwarfStar**, not `mistral-common`: the true `tekken.json` pattern has not been compared.
- Result: 4,979 texts, 101,331 tokens: split offsets, ids and byte round trip all equal.
- Found on the way: `text::is_whitespace` omits U+0085 (NEL), which `\s` includes; the scanner
  adds it. utf8proc here is Unicode 17.0.0 and the `regex` module is newer: on 12,860 code
  points unassigned in 17.0 the two classify differently, so the random cases draw only from
  code points assigned in Python's Unicode 14 data. Code points added in 15 to 17 are covered
  only by the fixed cases.
- Vocabulary facts from the real file: no duplicate byte strings, all 256 single bytes present,
  control ids as DwarfStar lists them plus `[PREFIX]` 14, `[MIDDLE]` 15, `[SUFFIX]` 16,
  `[TOOL_CONTENT]` 19, `[AUDIO]` 24, `[BEGIN_AUDIO]` 25, `[CALL_ID]` 33.

### Chat layout `src/models/mistral5/frontend/chat.{h,cpp}`

Renders messages straight to ids (control tokens by id, text runs through the tokenizer) and
splits generated ids into reasoning, content and tool calls. The expected sequences in
`test_chat.cpp` are written from DwarfStar's `render_mistral5_chat_prompt_text`; there is no
`mistral-common` oracle. Media parts are rejected until vision exists. Effort mapping: none
omits settings and the `[THINK]` prefix; minimal/low render `low`; max renders `max`;
everything else, including xhigh, renders `high` (DwarfStar has no xhigh; this choice is mine).

### Basalt dry plan for the Nano

`basalt --gpu-plan` on the complete Nano file accepts the preset flags (peer mode on both
cards, int8 KV, 262,144 context) and returns `memory: null`, reason "mistral5: this model's
start sizes its memory as it allocates, with no dry run". The preset can only be sized by a
real start.

### Config and expert storage `src/models/mistral5/{config,gguf_storage}.{h,cpp}`

`parse_text_config` reads the converter's config; `GgufStorage` reads `gguf_storage.json` and
slices one expert out of the stacked tensors at the uniform stride (no gate matrix; one size
class for the whole model, 6,451,200 bytes for Flash). It refuses overlapping extents, stacks
inside the header, formats other than Q2_K / IQ2_XXS / MXFP4, experts at a block without MoE,
and a byte count that is not `expert_bytes x experts`.

### Build and test record

Build directory `F:\infernix-build\mistral5`, MSVC + CUDA 13.3, 6 jobs at below-normal
priority, driver `C:\AI\infernix\mistral5-run\build.ps1`.

| Step | Result |
|---|---|
| Base build of the branch point `cf442a90` (`infernix_ops`, `infernix_model_runtime`, two tests), 987 steps | exit 0 |
| `infernix_artifact_gguf_formats_test` (Q2_K added: type, name, 256-value / 84-byte block) | pass |
| `infernix_mistral5_tekken_test` on the real vocabulary and 4,979 reference texts | pass (also under g++ 15 UCRT) |
| `infernix_mistral5_chat_test` | pass |
| `infernix_mistral5_gguf_storage_test`, synthetic and with the real Flash records | pass |
| `infernix_linear_gguf_test --cpu-oracle` (exact Q2_K dequantisation against the transcribed ggml row oracle; rebuild of 111 steps after the `core/weight.h` change) | pass, 280,584 blocks across Q6_K / IQ3_S / Q2_K |
| `infernix_deepseek_v41_gguf_storage_test` after the type-map change | pass |
| `infernix_linear_gguf_test` full run on the RTX PRO 4000 (device 0, under `gpu.lock`): CUDA block decode and the public Linear FP64 qualification with Q2_K in the format list | pass ("GGUF public Linear FP64 qualification: PASS") |

This is the only GPU run made on this branch so far. No model has been loaded.

## Phase 3: reference forward, GPU program, CPU expert lane (2026-12-19)

Nothing here has run on the real Flash file yet (download in progress); every check below is on
DwarfStar's synthetic mini model (`gguf-tools/mistral5_convert.py --synthetic-mini --with-dsa
--with-moe-mtp --bias-space logit`, 8.7 MB, FP32 experts) or on random blocks at the real shapes.

**Device order correction.** CUDA's default order on this machine is fastest-first: CUDA device 0 is
the RTX 5080 and device 1 the RTX PRO 4000, the opposite of `nvidia-smi`. Runs before this note
that say "PRO 4000, device 0" (the Q2_K linear qualification, the first program tests) actually ran
on the 5080. `mistral5-run/gpu-run.sh` now sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` (as the DeepSeek
run scripts do), so device 0 is the PRO 4000 from here on.

| Piece | Files | Check | Result |
| --- | --- | --- | --- |
| CPU reference forward (FP64, exact block decode) | `src/models/mistral5/reference/forward.*` | `infernix_mistral5_reference_test` against DwarfStar's pure-Python `reference_forward` logits, 12 positions, index top-k path exercised | PASS, worst abs diff 2.6e-7, argmax equal |
| Model-owned CUDA kernels + loader + one-token program | `kernels.{h,cu}`, `model.*`, `program.*` | `infernix_mistral5_program_test` against the CPU reference: hidden, logits, routed experts per position | PASS, one device and two devices (split at block 3): worst relative error hidden 1.7e-6, logits 2.8e-6 |
| GPU run tool | `tests/models/mistral5/run.cpp` | `--check` against a dump of `infernix_mistral5_reference_run`, prefill + 6 generated tokens | greedy tokens equal, worst 2.0e-6 |
| Q2_K AVX2 dot (`ggml_vec_dot_q2_K_q8_K`, imported verbatim from llama.cpp f2b957af, see `third_party/ggml-cpu-kernels/IMPORTS.md`) + CPU expert lane | `src/models/mistral5/cpu/expert*` | `infernix_mistral5_cpu_expert_test`: random valid IQ2_XXS up / Q2_K down blocks at the Flash shape (1536 -> 7168 -> 1536), 10 experts, against FP64 over exactly decoded weights; 1 worker vs 11 workers bitwise | PASS; relative L2 error 2.7e-4 (Q8_K activation quantization, as in llama.cpp/DwarfStar CPU inference); FP32 experts 3.7e-7; worker count does not change bits |
| Host-RAM tier in the program (`ProgramOptions::cpu_experts`): experts not resident on the device run on the CPU from the mapped GGUF | `program.cpp` | program test with a device cache of 0, 200 kB and 1 MB (all / most / half of the experts on the CPU) | PASS, same errors as the all-GPU run |

Timing of the CPU lane at the Flash shape, 10 experts, 11 workers, weights warm in cache:
1.7 ms per MoE block (IQ2_XXS + Q2_K). This is a kernel-only number; real decode reads cold RAM
(about 61 MiB per block), which will dominate. Not measured yet.

Design of the first real run (stage 1, correctness first):
- activations FP32, every dense product through `ops::projection_fp32` over the stored Q8_0 blocks;
- token embedding read row by row from the file (never in VRAM); MTP and vision not loaded;
- blocks split over the two devices by `--split`; the residual crosses through the host;
- experts: device cache filled first-come until its budget, the rest on the CPU from the mapped
  file (page cache = the RAM tier; cold experts are read from the SSD by page faults);
- prefill is the decode step repeated. Batched prefill, a frequency-based device cache, expert
  prefetch and the MTP draft are the open performance work for both prefill and decode.

Known limits: the CPU lane does not read MXFP4 experts (the chosen file has none); the device
cache policy does not promote hot experts once full; `sqrelu` on the CPU uses scalar `tanh`.

## Phase 4: first runs of the real Flash file (2026-12-19)

File: `NemoChonk-Flash-422B-A24B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf`, 143,609,595,264 bytes, SHA-256
verified by Plancia after download. Artifact: `C:\AI\models\mistral-5-flash-gguf\flash.infernix`
(metadata only, 4.8 MB). Tool: `infernix_mistral5_run`, devices in PCI order (0 = PRO 4000,
1 = RTX 5080), `--split 36` (blocks 0-35 on device 0, 36-55 and the head on device 1).

Changes made on the way:
- Model-owned one-token kernels `matvec_q8_0` / `matvec_fp32` (one warp per row) replace
  `ops::projection_fp32` for Q8_0 and FP32 matrices. On the real geometry with zero weights the
  generic path cost 2.4 ms per router call (512 x 5632 FP32) and 65-110 GB/s on Q8_0; the new
  kernels reach about 250-285 GB/s. Decode went from 3.4 to 6.8 tok/s in that timing-only setup.
  Both paths pass the program test on the FP32 mini and on a Q8_0 re-encoding of it
  (`mistral5-run/tools/requant_dense_q8.py`), `--generic-matvec` keeps the old path.
- Device expert cache: one allocation cut into equal slots (per-expert `cudaMalloc` ran out of
  memory on the real model).
- Expert residency. Reading experts through the mapped file while generating was unusable on this
  machine: 0.45-1.7 tok/s decode, prefill 0.15-0.25 tok/s, the CPU lane spending 340-1030 ms per
  token in page faults, and `PrefetchVirtualMemory` of the whole expert range (110.7 GiB in 57 s)
  did not keep the pages resident. `ProgramOptions::host_experts` now builds a static residency at
  load: the first experts of each block fill the segment's device pool, every other expert is
  read into process memory with unbuffered 64 MiB reads (one file handle per reading thread:
  sharing one overlapped handle between threads returned short reads).

Measured, real weights, `--host-experts`, prompt "Explain in three sentences why the sky is blue."
(13 prompt tokens, 200 generated, greedy):

| | |
| --- | --- |
| load | 125.6 s, of which 114.4 s reading experts (18.1 GiB to the devices, 92.6 GiB to RAM) |
| prefill | 12 tokens in 2.33 s = 5.2 tok/s (the decode step repeated, no batching) |
| decode | 200 tokens in 33.0 s = 6.05 tok/s |
| experts per token | 360 routed: 59 on the devices, 301 on the CPU |
| CPU lane | 60.4 ms per token |

The text is coherent and correct (reasoning block, then a three-sentence Rayleigh-scattering
answer). One run each; no repeat, so no spread is known.

Where the decode time goes (165 ms per token): about 60 ms CPU lane (memory-bound: 301 experts x
6.15 MiB = 1.8 GiB of RAM read per token), the rest dense Q8_0 products (14.7 GiB of weights read
per token on the GPUs) and the device experts through the generic kernel (about 105 us per expert).

Open performance work, in the order I would take it:
1. Device cache by measured expert frequency instead of "first experts of each block": only 16% of
   routed experts hit the devices now, which is exactly the 16% of experts that fit.
2. Batched prefill (dense products once per batch instead of once per token).
3. The MTP draft head (not loaded yet).
4. One-token IQ2_XXS / Q2_K device kernels; AVX2 `tanh` in the CPU lane.

### Parity on the real file, and a race found there (2026-12-19)

`infernix_mistral5_reference_run` (CPU, FP64, about 21 s per token) wrote a dump for the raw prompt
"The capital of France is" + 3 generated tokens (8 positions); `infernix_mistral5_run --check`
compares every position. Both produce " Paris. The".

- First comparison with every expert on the devices: hidden-state error up to 0.38, different on
  every run, though position 0 matched. Cause: `ops::projection_fp32` (still used for the IQ2_XXS
  / Q2_K device experts) is not ordered against the model-owned kernels queued on the same
  stream. With a stream wait before and after each such call the result is identical on every
  run. The synthetic models never showed it (too small for the overlap to matter).
- After the fix, experts all on the devices (exact arithmetic): worst relative error hidden
  3.5e-6, logits 9.9e-7, identical on two runs, greedy tokens equal.
- Configuration of use (`--host-experts`, 301 of 360 experts per token on the CPU lane): worst
  relative error hidden 2.3e-2, logits 1.2e-2, greedy tokens equal. This is the Q8_K activation
  quantization of the llama.cpp integer dots: on real experts the lane is about 1e-2 off per
  expert (`infernix_mistral5_expert_check`, 7 experts in 7 blocks: GPU 1.5e-7 to 2.1e-7, CPU lane
  8.4e-3 to 1.3e-2), against 2.7e-4 on the random blocks of the unit test. Whether that costs
  quality is not measured (no perplexity run yet); an exact FP32 CPU kernel is the alternative.

Speed after the fix, same prompt as above, one run: prefill 5.3 tok/s, decode 5.9 tok/s
(200 tokens in 33.8 s), CPU lane 59 ms per token. Load 248 s in that run (201.7 s reading experts,
against 114 s in the earlier run: the QLC drive's read rate varies).

Not done: serving (no OpenAI endpoint for this model yet, so the Plancia preset stays disabled),
MTP, vision, batched prefill, sampling (the run tool is greedy only), tool calls end to end.

## Phase 5: decode speed (2026-12-19)

Baseline, real Flash, `--host-experts --split 36`, PCI order (device 0 = RTX PRO 4000, 1 = RTX
5080): prefill 5.3 tok/s, decode 5.9 tok/s. The workload below is six chat prompts
(`F:\infernix-tmp\m5-prompts`: four "t", two "e"), effort none, 200 generated tokens each, greedy,
context 2,048; one run per configuration, so differences of a few percent are not resolved.

| Change | prefill tok/s | decode tok/s | CPU lane ms/token | experts on devices / CPU per token |
|---|---|---|---|---|
| before | 5.3 | 5.9 | ~60 | 59 / 301 |
| routing first + new kernels (below) | 9.99 | 9.95 | 58.4 | 59 / 301 |
| + devices filled by route frequency | 11.85 | 11.27 | 32.6 | 210 / 150 |

What changed:

- **Routing before the mixer.** A block's router and routed experts read the block entry, not the
  mixer output. `moe_route` now runs first; the mixer and shared expert are queued on the GPU and
  run while `moe_finish` computes the host experts on the CPU. Same arithmetic, same order of
  additions (the program test errors are unchanged to the printed digits).
- **Q8_0 one-token product with the inputs in registers** (`matvec_q8_0_wide_kernel`): a warp owns
  32 column blocks and walks 8 rows, each 34-byte block read as nine aligned 32-bit words. Against
  the previous one-warp-per-row kernel at 5632 x 5632: 44 vs 216 us on the PRO 4000, 31 vs 159 us
  on the 5080 (`infernix_mistral5_kernels_test`, FP64 oracle over exactly decoded weights,
  relative L2 error 1.3e-7 for both). Needs an even block count and a 4-byte aligned matrix,
  otherwise the old kernel runs.
- **One-token IQ2_XXS and Q2_K products** for device experts (27 and 25 us per expert matrix on the
  PRO 4000, errors 1.0e-7 and 2.9e-7 against the same oracle). The sync-wrapped
  `ops::projection_fp32` path is no longer used for Flash.
- **Residency by use.** `ProgramOptions::expert_priority` lists experts most wanted first;
  `infernix_mistral5_run --placement FILE` builds it from a route-count file written by
  `--routes-out` ("M5RC", blocks, experts, u32 counts). Counts from the four "t" prompts (969
  tokens): the 2,040 + 975 device slots then cover 62.5% and 69.3% of those prompts' routed calls
  (16% with the old first-experts fill); 302 to 508 of a block's 512 experts were used at all.
  On the two held-out "e" prompts the measured device share is part of the 210 / 150 average
  above (not separated per prompt in that run).
- **Warming** (`expert_swaps_per_token`, `--warm N`): after a token, up to N experts per device
  that ran on the CPU and are hotter than the device's coldest expert (heat = uses, halved every
  2,048 tokens; hysteresis 1.5x + 2) change places with it. Host frames and device slots hold each
  expert once, so an exchange needs no extra RAM. Program test with exchanges: PASS.
- Host experts now live in fixed frames of 128-expert chunks instead of per-block stacks; reading
  is 16 experts per unbuffered read on four threads (117 s to 188 s for the 110.7 GiB in the two
  runs above; the SSD's rate varies run to run).

Adverse and open:

- The frequency fill saved 26 ms of CPU lane per token but only 12 ms of wall time. One kernel
  launch costs about 9 us on both cards (measured: 2,000 small launches), a token issues roughly
  1,900 of them, and the CPU lane of a block starts only after the main thread has queued that
  block's mixer. Fusing the per-expert launches, fewer mixer launches or CUDA Graphs, and starting
  the lane from another thread are the next decode steps.
- The CPU lane is bound by memory bandwidth: 139, 98 and 94 ms per token with 4, 8 and 11 workers
  on the zero-weight geometry.
- The text generated with the frequency fill differs from the baseline run's text: experts moved
  between the exact device kernels and the Q8_K CPU lane (about 1% per expert), and greedy
  decoding diverges after some tokens. The quality effect of the CPU lane is still unmeasured.
- Prefill is still the decode step repeated: no batching.

## Context length

The model's context is 1,048,576. The Plancia preset said 32,768 only as a placeholder; it is now
262,144. In the program the attention caches cost 30.7 KB of device memory per context row in
FP32 (12 attention blocks x (256 key + 256 value + 128 index key) floats), 7.9 GiB at 262,144.
`ProgramOptions::half_caches` stores them as FP16 rows (3.8 GiB at 262,144): program test PASS at
2.6e-4 hidden / 3.7e-4 logits against the FP64 reference (tolerance 5e-3 for this mode), tokens
and routes equal. The expert cache is now sized after the context caches (`kAllFree`). The
index top-k on the host uses `nth_element` instead of a full sort; at long context it is still a
1 MB copy and a host selection per attention block and token, not measured yet.

### Warming and 262,144 rows on the real model (same six prompts, one run each)

| Configuration | prefill tok/s | decode tok/s | notes |
|---|---|---|---|
| `--warm 2`, cold start (no route file) | 9.25 | 9.73 | first prompt 6.4 decode tok/s while exchanging (971 exchanges), 11.1 to 11.5 from the fourth prompt; 3,328 exchanges in all |
| `--placement` + `--warm 2`, context 262,144, `--half-caches` | 11.32 | 11.44 | expert cache 15.3 GiB (18.97 GiB at context 2,048), 95.5 GiB of experts in RAM, 179 / 181 experts per token on devices / CPU |

Adverse: an exchange is slow (two synchronous pageable copies each way; the cold first prompt
lost about a third of its speed to them), and with 95.5 GiB of experts plus the rest of the
process the machine's 128 GiB leaves little room at 262,144 rows. Long contexts themselves (rows
beyond the index top-k of 2,048) were not exercised: only the allocation and short prompts.

## Phase 6: batched prefill (2026-12-19)

`Program::prefill` advances `ProgramOptions::prefill_tokens` tokens per pass (`--prefill-tokens`).
Activations are token-major; `Program::step` is the same code with one token.

- `kernels::matmat`: out[t] = W x[t] over the stored blocks (FP32, Q8_0, IQ2_XXS, Q2_K), a lane
  per token, 32 inputs of a column block in registers, 16 rows per CUDA block. FP64 oracle
  (`infernix_mistral5_kernels_test`, 5 / 64 / 512 tokens, with a row indirection): relative L2
  error 1.3e-7 to 1.8e-7. Throughput at 64+ tokens: Q8_0 5632 x 5632 1.7 (PRO 4000) and 2.2
  (5080) T products/s, i.e. 18 and 14.5 us per token, against 44 and 31 us for the one-token
  kernel; 5-token calls are 3 to 7 times less efficient per token.
- The mixer's conv, normalisation and delta update take a token count (the update walks the
  tokens in order inside one launch). Attention writes all cache rows, then attends one token at
  a time with the existing kernels.
- Routed experts: (token, expert) pairs grouped by expert; device experts run one job each
  (up, squared ReLU, down, weighted scatter-add). A host expert routed by at least
  `prefill_upload_min` tokens is uploaded to one of 24 transient device frames for that block;
  the rest run on the CPU lane, token by token.
- Program test, `prefill=N` (N positions per pass, then one stepped position compared with the
  FP64 reference): PASS on mini and mini-q8, one and two devices, dynamic cache, CPU tier, static
  residency with uploads, warming and FP16 caches; errors 1.7e-6 to 2.7e-6 (2.0e-4 with FP16
  caches), tokens and routes equal.

Real Flash, `--prefill-tokens 512 --placement --warm 2`, context 8,192, FP16 caches, three long
prompts (2,968 / 1,611 / 2,968 tokens), one run: **prefill 15.5 / 16.8 / 15.7 tok/s** (15.8
overall, against about 11.8 one token at a time), decode 9.2 to 9.4 tok/s at those context
lengths (11.3 on the short prompts). The answers summarise the prompt documents sensibly.

This is far from what an agentic workload needs, and the run says why:

- Uploading host experts took 182 of the 476 prefill seconds: 99,784 uploads, 571 GiB, about
  3.1 GB/s. `nvidia-smi` reports the RTX PRO 4000 on a PCIe x4 link (generation 3 at most, 2 when
  read idle) while the RTX 5080 is on generation 4 x16; segment 0 with 24 of the 36 MoE blocks is
  on the PRO 4000.
- The remaining 39 ms per token is GPU work, well above the dense products' 8 to 9 ms: expert
  jobs average about 11 tokens and the batched kernels are inefficient at that size (a 1536-row
  Q2_K product fills 96 CUDA blocks).
- The dense batched kernels use no tensor cores.

Next steps for prefill, in order: one launch per block for many expert jobs (job table);
upload threshold per device from its measured transfer time, pinned staging on the fast link,
CPU pairs grouped by expert on the slow one; larger passes with less scratch per token; a
tensor-core product for the dense matrices.

### Host to device transfer rate (2026-12-19, `infernix_mistral5_kernels_test`, 1 GiB, best of 3)

| Device | pageable | pinned |
|---|---|---|
| RTX PRO 4000 (PCIe x4 link) | 2.88 GiB/s | 2.90 GiB/s |
| RTX 5080 (PCIe 4.0 x16) | 11.5 GiB/s | 26.3 GiB/s |

One-thread host memcpy: 16 GiB/s. Consequence for prefill: host experts must reach a GPU through
the RTX 5080 from pinned memory (nine times the PRO 4000's rate), whichever device holds the
block; a block's latents and expert outputs are small enough to cross devices.

## Phase 7: prefill toward 500-1,000 tok/s (2026-12-19)

Target set by the owner: at least 500 to 1,000 tok/s of prefill.

### What other engines do (read, not measured here)

Five read-only surveys (DwarfStar `origin/main`; this workspace's other families; Strata, NInfer,
qwengine, Delta; llama.cpp and the Unsloth fork; Basalt) agree on one recipe for MoE models whose
experts do not fit in VRAM:

1. Passes of 4K to 16K+ tokens, or layer-major spans, so the non-resident experts cross the bus
   once per span (Flash Next F4 "layer walk", hy4 `ExpertPipe`, llama.cpp #33946, Basalt 0.10).
2. Non-resident experts streamed from pinned RAM into a device ring one or two layers ahead, on
   a copy stream, without waiting for the routing; no CPU lane and no promotions in prefill.
3. On this machine's layer split the slow card's MoE runs on the RTX 5080 (Flash Next WP23,
   hy4-prefill): 565 -> 3,061 tok/s for Flash Next, 65 -> 1,506 tok/s for hy4, both on
   RTX PRO 4000 + RTX 5080.
4. Tensor-core products grouped by expert (int8 MMQ in llama.cpp / NInfer / Basalt; FP16 or FP4
   MMA in this workspace). DwarfStar's Mistral 5 path uses FP32 kernels for IQ2_XXS / Q2_K and
   names them as its bottleneck (Flash on a DGX Spark: 128 tok/s at 2,048 tokens).

Nobody has published a Flash 422B prefill figure on discrete NVIDIA cards. `ops/gguf_prefill` in
this tree is an exactness experiment (no Q8_0, no Q2_K, never timed), not a fast path. Windows
caps page-locked memory near half of RAM (Basalt, NInfer, llama.cpp #30449), so pinning all
92 GiB of host experts is not an option; a pinned staging ring is.

### Done so far

- `kernels::matmat(..., tensor)` / `matmat_slices`: 64-row x 64-token tiles on
  `mma.sync m16n8k16` FP16 operands with FP32 sums; weights are decoded per 32-column step into
  shared memory and rounded to binary16, as are the activations. Against the FP64 oracle:
  relative L2 error 2.0e-4 to 2.6e-4, bit-stable over 300 repeats. Throughput at 512+ tokens
  (PRO 4000 / 5080, T products/s): Q8_0 5632x5632 5.5 / 6.3 (packed kernel 1.8 / 2.0), IQ2_XXS
  7168x1536 14.2 / 17.0 (1.4 / 1.8), Q2_K 1536x7168 6.1 / 6.6 (1.1 / 1.4).
- Expert jobs of a block run from a slice table: a few launches per batch of pairs instead of
  four per expert; the weighted sum is a per-token gather (`gather_axpy`), since several experts
  of one batch name the same token and a scatter-add raced.
- Bug found and fixed: a synchronous `cudaMemcpy` of a small pageable buffer returns before its
  transfer and is not ordered against the segment's non-blocking stream. On the mini models
  (experts of a few KiB) uploaded experts were sometimes read before they arrived: 1 run in 4
  wrong with transient uploads. All host-to-device copies the kernels depend on are now on the
  segment's stream; 62 repeated runs over six configurations give identical results. The real
  model's 6 MiB copies were not affected by this, as far as the mechanism goes.
- `ProgramOptions::tensor_prefill` (`run` default on, `--exact-prefill` off), program test `tc`
  mode: 3e-3 to 5e-3 relative on the mini models (a near-tie can change an argmax there).
- `ProgramOptions::prefill_helper`: uploaded host experts run on the segment with the fastest
  measured host link; a slower segment sends latents and takes summed rows back.

Real Flash, tensor cores, 512-token passes, experts still uploaded per segment (before the
helper): prefill 20.8 / 22.6 tok/s (was 15.5 / 16.8), uploads 103 of 214 s. The same first
answer text as the FP32 run.

### Prefill passes on real Flash (2026-12-19, one run each, greedy, prompts `long1` 2,968 and `long2` 1,611 tokens)

All with `--host-experts --split 36 --context 8192 --half-caches --placement flash.routes`,
tensor-core products, 15.6 GiB of experts on the devices, the rest in pageable RAM.

| Step | Prefill tok/s (long1 / long2) | Notes |
|---|---|---|
| FP32 packed kernels, 512-token passes | 15.5 / 16.8 | uploads 182 of 476 s (three prompts) |
| tensor-core products, 512 | 20.8 / 22.6 | uploads 103 of 214 s |
| + host experts on the RTX 5080 (helper), 2,048 | 44.9 / 65.5 | uploads 18.5 s for 29,541 experts (9.8 GiB/s) |
| + register scan for the recurrent mixer, 2,048 (profiling on) | 54.8 / 69.4 | |
| + batched attention with GPU top-k, 2,048 (profiling on) | 87.2 / 90.2 | |

The first answer's opening text is the same in every row. Decode in these runs is 6.5 to 11
tok/s: lower than the 11.4 measured with warming because `--profile` waits on the stream at
every projection and the runs are short.

- **Helper.** `choose_helper` times a pageable copy into each segment's transient frames:
  2.87 GiB/s on the PRO 4000, 9.5 to 11.1 on the 5080. A bug in the first helper version (the
  helper's sums replaced the CPU lane's rows instead of adding to them) showed as a 0.57
  relative error on the mini model whenever a pass had both CPU-lane and helper experts; fixed,
  3.5e-6 again in all helper / split combinations.
- **Recurrent mixer.** The plain kernel walked the 128 x 64 state in device memory with FP64
  sums and FP64 `exp` per column thread: 130 us per token per block. `gdp_scan_kernel` gives one
  warp per (value column, head), keeps the column's 128 state values in registers for the whole
  pass, and takes decay factors and gates from a prepare kernel: 2.8 to 4.2 us per token per
  block at 512+ tokens (18 at 7 tokens; one token is not faster). Against the plain kernel:
  1.6e-7 relative on outputs and state.
- **Attention.** `attention_tokens` serves a chunk of tokens with five launches: index scores,
  radix select of each token's top-k rows (ties to the earlier row, ascending order, as the
  reference), scores for every query head from one read of each key row, softmax, mix from one
  read of each value row. It replaced a per-token loop with a host round trip for the top-k. It
  is also the single-token path now. Program parity on the mini models (index top-k 4, so the
  selection runs at nearly every position): 2.3e-6.
- **Spans.** `ProgramOptions::span_tokens`: a forward takes a span, and each block runs over the
  span in chunks of `prefill_tokens` (route every chunk, start resident experts, mix every
  chunk, run uploaded and CPU experts for the whole span, finish every chunk). A block's
  non-resident experts cross the bus once per span. Parity with spans of 6 to 24 tokens in
  chunks of 1, 2 and 5: 1e-6 to 3.5e-6 (FP32 kernels), 2.7e-3 with tensor cores.

### Long prompt, spans of 8,192 (2026-12-19, `long3` = this document then, 10,868 tokens, one run each)

`--context 40960 --half-caches --prefill-tokens 1024 --span-tokens 8192 --profile`, 15.1 GiB of
experts on the devices, 95.7 GiB in pageable RAM. The answer's opening text is the same in
every run.

| Step | Prefill tok/s | Largest phases, ms per token |
|---|---|---|
| spans (FP32 attention kernels, generic Q8_0 tensor kernel) | 120.3 | host experts 2.64, mixer 2.47, attention 1.87, ffn 1.29 |
| + Q8_0 tile kernel (see the next row for why this run is void) | 34.0 | attention 21.9 |
| + tensor-core attention | 127.0 | host experts 2.58, mixer 1.52, route + device experts 0.72, ffn 0.69, attention 0.41 |

- **The 34 tok/s run is not a regression of the Q8_0 kernel.** Its attention phase took 12 times
  longer with identical attention code and inputs, the artifact took 172 s to read instead of
  61, and the RTX 5080 held 640 MiB more of other applications' memory than in the run before.
  The likely cause is device memory evicted to system memory under WDDM once other applications
  grew into the 2 GiB reserve (not proven: no counter was read during the run). The reserve on
  the display card is too thin for a machine in use; open.
- **Q8_0 tile** (`q8_tc_kernel`, the 64 x 64 x 64 tile of hy4's `q8_gemm` reading GGUF's
  34-byte blocks as nine aligned words): int8 codes exact in binary16, block scale applied to
  each 32-column partial sum in FP32, next step fetched while the current one multiplies.
  16.6 to 25.8 T products/s at 512 to 4,096 tokens (the generic tensor kernel: 5.5 to 6.5),
  2.1e-4 relative to the FP64 oracle (the activations' binary16 rounding). Used for dense
  projections with direct token rows and `cols % 64 == 0`; `INFERNIX_M5_Q8_TILE=0` turns it off.
- **Tensor-core attention** (`AttentionBatch::tensor`, prefill passes of 4+ tokens): index
  scores as 64 rows x 8 tokens tiles with the heads' ReLU sum in the epilogue, attention scores
  as 64 selected rows x 32 heads, mix as 32 heads x 256 columns over 64 rows per step. Kernel
  test at Flash's geometry (32 heads, 256 / 256, index 8 x 128, top-k 2,048), RTX 5080 /
  PRO 4000, per token per block: 1.0 / 1.4 us with 70 rows, 6.9 / 7.9 us at 2,040 rows,
  11.3 / 12.1 us at 30,000 rows; the FP32 kernels take 5.0, 92 to 111 and 187 to 238 us.
  Output 2.2e-4 to 3.5e-4 relative to the FP32 kernels.
- **Index precision.** With queries rounded to one binary16 term the top-k moved: 4 of 409,564
  picks at 2,040 rows and 114 of 524,288 at 30,000 rows on random data, 2.1e-2 relative on the
  output of the affected tokens' batch. With the query as two binary16 terms (rounding plus
  remainder) and FP16 caches: 0 picks moved in every case. The tensor index is therefore used
  only with FP16 caches; FP32 caches keep the FP32 index kernel. The FP32 selection itself
  matches a host top-k exactly (0 errors).

### Overlapped expert uploads, mixer rows, Q2_K decode (2026-12-19, same prompt and options, one run each)

| Step | Prefill tok/s | host experts | mixer | route + device experts | ffn | attention | embedding |
|---|---|---|---|---|---|---|---|
| tensor attention (above) | 127.0 | 2.58 | 1.52 | 0.72 | 0.69 | 0.41 | not timed |
| mixer normalisations and convolution as many rows per launch, full phase timers | 213.5 | 2.44 | 1.03 | 0.63 | 0.46 | 0.29 | 0.28 |
| expert uploads in overlapped waves, token rows decoded once | 270.0 | 1.67 | 1.02 | 0.63 | 0.46 | 0.29 | 0.08 |
| Q2_K decode by table | 242.8 | 1.52 | 1.03 | 0.54 | 0.46 | 0.29 | 0.72 |

Phases in ms per token. Decode stayed at 6.5 to 6.8 tok/s (40 tokens, profiling on).

- **127 to 213 tok/s was mostly launch count, not arithmetic.** `l2_normalize_rows` and
  `group_rms` ran one 256-thread block per 64- or 128-value row (per pass of 1,024 tokens:
  163,840 and 40,960 blocks per mixer block), and `conv_silu` walked the tokens serially per
  channel. They now run one warp per row (FP32 sums in a fixed order, the square root in
  FP64) and one slice of 16 tokens per block; the block-per-row forms remain for fewer than
  64 rows, so one-token decode is unchanged. Parity on the mini models is unchanged to the
  printed digits (2.3e-6 FP32, 2.4e-3 tensor). About 30 s of that run's 85 s were outside
  every timer before; the timers now cover the embedding and the residual's transfers.
- **Expert uploads** (`moe_experts_span`): the 64 transient frames are two halves used in turn.
  A wave's 32 experts are gathered into page-locked memory by a small worker pool, cross the bus
  on the device's transfer stream and are multiplied on the segment's stream behind an event;
  the host waits only for the kernels of the wave before last. `run_jobs` no longer waits for
  the stream per batch: its slice tables and pair lists are copied from a page-locked 8 MiB
  area that is recycled when it fills. Host time spent gathering: 9.8 to 10.5 s for 24,353
  experts (150 GiB, about 15 GiB/s), now beside the kernels instead of before them. The bus
  is no longer the limit for this prompt; host memory bandwidth is.
- **Q2_K** (`DecodeQ2K::half16`): a sub-block has four possible weights, built once with the
  same expression as before and picked four codes per aligned word. Values are identical
  (kernel test errors unchanged to every digit). 1536 x 7168: 13.4 to 16.0 T products/s
  at 512 to 4,096 tokens (before: 4.2 to 6.7); the PRO 4000 at 4,096 tokens measured 6.5 once,
  as it did for Q8_0 earlier (not investigated).
- **The 242.8 run is slower only in the embedding phase** (7.8 s against 0.9 s): token rows are
  read from the artifact one by one through the page cache, which this process's 96 GiB of
  experts keep evicting; its read of the artifact also took 104 s against 64 to 84. Without
  that phase the run is at about 287 tok/s. Open: read the rows of a pass in parallel or keep
  the rows a conversation has used.
- **Where the time is now** (about 3.5 ms per token): the two devices still work one after the
  other (a pass runs blocks 0 to 35 on the PRO 4000, then 36 to 55 on the RTX 5080, which also
  multiplies every host expert). Running consecutive spans on the two devices at once needs
  the per-pass state split from `Impl` and a helper context of its own on the RTX 5080;
  estimated from the phase shares at 450 to 500 tok/s, not measured.

### Two segments at once (2026-12-19, same prompt, no `--profile`, one run each)

`Program::prefill` of more than one span on two segments now runs the last segment over span
k on a second host thread while the calling thread runs the first segment over span k + 1
(`ProgramOptions::parallel_segments`, default on; `--serial-segments` in the run tool). Each
segment still takes the spans in order, so the arithmetic and its order are unchanged.

- **State.** Everything a thread needs while it runs a segment (chunk and span sizes, routing
  tables, pair lists, host rows, the CPU lane, counters, profile) moved from `Impl` into
  `Scratch`; the calling thread uses `scratch0`, the second thread `scratch1`, whose counters,
  timings and last routes are merged when prefill returns. One-token decode is unchanged.
- **Helper contexts.** Uploaded host experts no longer run on a segment's own stream and
  scratch but on a helper context per device (its own stream, latents, pair buffers, transient
  frames, page-locked tables), taken under a lock by one span at a time, so the RTX 5080
  multiplies the PRO 4000's host experts beside its own blocks. A segment's latents always
  reach the helper through the host now, also on its own device.
- **Parity** (mini models, PRO 4000 + RTX 5080, spans of 3 to 6 tokens in chunks of 2 to 3 so
  a 23-token prefill is 4 to 8 spans): 1.3e-6 to 2.3e-6 FP32 with helper 0, automatic and
  local; 3.8e-4 tensor + FP16 caches + warming; the serial cases are unchanged.

| Spans | Segments | Prefill tok/s | Decode tok/s | Experts uploaded |
|---|---|---|---|---|
| 8,192 + 2,675 | serial | 315.2 | 10.0 | 24,460 |
| 8,192 + 2,675 | at once | 393.3 | 9.8 | 24,460 |
| 5,504 + 5,363 | at once | 336.2 | 9.8 | 24,808 |
| 4,096 x 2 + 2,675 | at once | 294.6 | 9.9 | 35,115 |

- Decode reads 9.8 to 10.0 tok/s here against 6.5 to 6.8 in the tables above only because
  those runs had `--profile`, which waits for the stream at every projection.
- More, shorter spans overlap the devices longer but upload more: every span uploads nearly
  every host expert its blocks route to. The helper is the shared resource; gathering experts
  into page-locked memory took 10.5 to 15.3 s of host time per prompt (about 15 GiB/s).
- The serial figure is above the 270 of the previous table: that run had `--profile`.

| Variant (spans 8,192 + 2,675, segments at once) | Prefill tok/s | Gathering, s | Artifact read, s |
|---|---|---|---|
| as in the table above | 393.3 | 10.6 | 76 to 104 |
| streaming-store copy into staging, 8 workers, stage clocks | 332.1 | 10.4 | 160 |
| the same + 32 GiB of the experts' RAM page-locked (`--pin-gib 32`) | 423.5 | 6.6 | 180 |

- **Run-to-run spread is large.** The first two rows are the same work (the streaming copy
  did not change the gathering time) and differ by 18%; the slower one followed a 160 s
  artifact read, i.e. a machine under memory and disk pressure. Single runs do not resolve
  changes below about 20% here; nothing in this table is a qualified gain.
- **Page-locking** (`ProgramOptions::pinned_expert_bytes`, off by default): the first chunks of
  the experts' RAM are registered with CUDA; their experts go from where they are to the
  helper's frames on the copy stream, with no staging copy. Locked pages cannot be paged out
  by Windows, so this takes memory from everything else on the machine while the engine runs.
- **Stage wall time** (42 passes: 2 prefill spans and 40 one-token steps): first segment
  (PRO 4000, 36 blocks) 23.7 to 24.0 s, later segment (RTX 5080, 20 blocks) 12.3 to 12.5 s.
  The first segment is now the longer stage by 2 to 1; it includes its waits for the helper.

### Repeated prefill and expert transfers (2026-12-19)

Flash IQ2_XXS/Q2_K, 10,868 prompt tokens (10,867 timed in prefill), FP16 caches,
40,960 context, split 36, 1,024 rows per chunk, spans 8,192 + 2,675, flash.routes.
Compare the median after the first pass within each process, report every pass and
the final 20-token decode separately. Target at least 500 prefill tok/s. These
short-context measurements do not establish throughput or quality at 262,144.

| Change | First prefill tok/s | Later tok/s | Warm median | Decode tok/s |
|---|---:|---|---:|---:|
| Concurrent segments, before parallel embedding reads | 330 to 393 across runs | unavailable | unavailable | unavailable |
| Parallel embedding reads from the mapping, no expert pinning | 375.0 | 406.3, 402.6, 412.3, 411.1 | 408.7 | 10.08 |

The earlier variance fell after parallelizing embedding reads. On the five-pass
run (flash-rep2), staging 122,300 expert uploads took 54.67 s total, about
147 GiB per pass at 13.4 GiB/s. Each staged byte crosses RAM as a read, a
write and a DMA read. Streaming stores alone gave no clear gain. Per pass the
first segment held the helper for 11.53 s and waited 2.75 s. The later segment
held it for 6.11 s. These times overlap staging and must not be added to it.

With a 64 GiB request (flash-pin2), registration reached 63.8306 GiB and
construction completed. The first reported failure was cudaErrorMemoryAllocation
at device fill synchronization. Reset clears existing recurrent buffers before
the first prefill. The error location does not establish a failed allocation
in reset. The earlier 32 GiB measurement above predates the embedding change.

### Ranked host frames and overlapping direct uploads (2026-12-19)

Same long3 workload as above. GPU placement remains unchanged. When pinning
is requested, host frames now follow the remaining expert priority list.
Unranked experts fill the tail in block order. Each wave starts direct DMA
before gathering the pageable frames, merging up and down when the device
layout needs no intermediate padding. Slot, job and reduction order stay
unchanged. Fully direct waves skip the worker barrier. Pinning remains opt-in.

| Requested / registered GiB | Implementation | First tok/s | Later tok/s | Warm median | Decode tok/s | Gather s/pass |
|---|---|---:|---|---:|---:|---:|
| 40 / 39.9902 | previous, block order | 427.4 | 470.6, 468.2, 469.6 | 469.6 | 10.03 | 5.87 |
| 48 / 47.6807 | ranked + early DMA | 453.6 | 494.4, 505.4, 507.7 | 505.4 | 9.87 | 5.42 |

The 48 GiB run sent 56,692 of 97,840 uploads directly (57.9%). The combined
change improved the warm median by 23.7% over unpinned. The two rows change
both budget and code, so they cannot isolate the contribution of either.
The 20-token output files were byte-identical. This does not test agreement
against exact prefill. Logs in F:/infernix-tmp/m5-{40,48}-8192-36-40960.err.
Both budgets completed reset and all four passes. The cause of the earlier
64 GiB failure remains open. Do not infer a safe system-wide pinning limit.

Mini Q8, two devices, split 3, 24 tokens, prefill 23, chunk 2, span 6,
cache 200000, warm, M5_UPMIN=1, M5_REVERSE_PRIORITY=1. With M5_PIN=100000000
and M5_REQUIRE_DIRECT=1 all uploads bypassed staging. Against FP64 at position
23, FP32 hidden/logit errors were 2.41e-6/2.49e-6 both with and without
pinning. Tensor + half with pinning gave 3.39e-4/2.59e-4. All picked 42
and made one swap. Flash exercised mixed waves.

Decode measurement plan for this workspace is in C:/AI/infernix/MISTRAL5-DECODE-PLAN.md.
The runner accepts --decode-repeat N. It resets and replays the prompt outside
each timed interval, preserves expert heat, checks greedy IDs across repetitions
and reports median decode steps/s including any EOS step. The ordinary output
token rate excludes EOS. CPU and router times use counter differences across
decode alone. Profiling by projection remains separate.

### Decode baseline with 262,144 rows allocated (2026-12-19)

Run m5-dec-2, --split 36 --half-caches --context 262144 --warm 2 --decode-repeat 5
--prefill-tokens 128 --span-tokens 128 --max-tokens 24, flash.routes, no expert
pinning. Device experts 14.1672 GiB and RAM experts 96.575 GiB. E1 then E2 in
one process. The short prompts do not exercise a populated 256k context.

| Prompt | Decode tok/s, 24 steps each | Median | CPU experts/step first to last | CPU ms/step first to last |
|---|---|---:|---|---|
| e1 C++ | 9.84, 10.95, 10.53, 11.28, 11.27 | 10.95 | 166.6 to 105.4 | 36.60 to 21.07 |
| e2 TCP/UDP | 10.53, 10.97, 11.20, 11.21, 11.70 | 11.20 | 140.5 to 88.0 | 30.98 to 18.20 |

Greedy IDs were equal across the five runs of each prompt. The router wait
was 1.16 to 1.33 ms per decode step. The CPU times overlap GPU work. A matched
control with no promotions is still needed to estimate the benefit of warming.

### Span comparison protocol

Use --span-tokens 10867 --bench-span 8192 --bench-span 10867 --repeat 4 with
the long3 parameters and --pin-gib 48. The runner alternates order and excludes
each variant's first pass from its median. The allocation cap stays fixed.
It reports the next greedy ID after each trial outside the timer, then runs
ordinary generation once at the allocated capacity. The mini test with
M5_SPAN_LIMIT=5 inside capacity 6 produced FP32 relative hidden/logit errors
1.40e-6/1.68e-6 with and without pinning, tensor + half 3.39e-4/2.57e-4.

Results from m5-48-10867-36-40960.err (14.3234 GiB device experts, 47.6807 GiB locked).

| Span | First tok/s | Later tok/s | Warm median | Uploads / direct | Warm gather s |
|---|---:|---|---:|---|---|
| 8192 | 456.34 | 505.47, 496.20, 498.88 | 498.88 | 24575 / 14172 | 5.34 to 5.42 |
| 10867 | 493.99 | 504.56, 506.03, 504.89 | 504.89 | 13589 / 7508 | 2.99 to 3.00 |

All eight trials picked ID 34. Final ordinary single-span generation gave
505.06 tok/s prefill and 9.28 tok/s decode, with the same 20-token output
bytes as the earlier 8192 allocation. The single span cut uploads by 44.7%
but improved median throughput only 1.2% within this process. This difference
is too small to recommend a default change. The larger allocation also costs
about 0.49 GiB of resident experts. Next compare splits 32 and 36 at fixed
span and budget before changing kernels. The 151.3 versus 76.7 segment seconds
are cumulative across all trials and decode, including waits.

### Decode iterations (2026-12-19)

The matching --warm 0 control (m5-dec-0.err) gave 12.3829 tok/s e1 and
12.5434 e2 with 186.17 and 163.83 CPU experts per token. Output files were
byte-identical to --warm 2. Compared with 10.9547 and 11.1979 in a different
process, this suggests that the cost of synchronous exchanges matters.

Cycle 1 uses the same inputs and --warm 0. The repeated --decode-mode flags
0, 1, 2, 3, 7 rotate through all starting positions in five rounds. Bit 0
dispatches host experts to the existing worker pool before the mixer and joins
after shared projections. Bit 1 reads router logits and latents into pinned
memory with one stream wait, then partial-sorts the top ten, breaking ties by
expert ID. Bit 2 tests four rows instead of eight in the wide Q8_0 matvec.
Readback timing now includes the latent transfer and any GPU work ahead of
it. Earlier router timings excluded the latent transfer and are not comparable.
The first/later counters measure segment wall time including waits, not GPU
kernel time. CPU join is the elapsed time waiting for the result on the caller.

Both device kernel suites passed. At 5632 x 5632, four vs eight rows took
63.58 vs 43.62 us (PRO 4000), 43.47 vs 31.03 us (5080), both at 1.25e-7
relative L2 vs FP64. The mini Q8 test, 24 decode positions, two devices,
cache 200000, warm, M5_FAST_DECODE=1 passed with worst hidden/logit errors
2.11e-6/2.72e-6, two swaps and identical routes and argmax vs FP64.

| Mode | e1 C++ median tok/s | e2 chat median tok/s |
|---|---:|---:|
| 0 original scheduling | 12.7848 | 12.4758 |
| 1 earlier CPU dispatch | 12.9167 | 13.0999 |
| 2 pinned router and partial sort | 13.2023 | 13.3276 |
| 3 earlier CPU + router | 13.3281 | 13.5484 |
| 7 mode 3 plus four-row tiles | 13.2902 | 13.6331 |

All five modes produced the same greedy IDs across all five repetitions per
prompt, and the same output bytes as both prior controls. Mode 3 improved
throughput 4.2% and 8.6% over mode 0. Mode 7 changed throughput by less
than 1% in opposite directions and is kept for experiments only.

Cycle 2 reuses one pinned victim buffer per segment. Bit 3 (8) overlaps the
first segment's promotions with the second segment during a single-token
step. A worker sees a snapshot of the first segment routes. The two segments
own disjoint expert frames, heat ranges and slots. A join precedes heat decay
and the next forward. A failed stage also waits before releasing its buffers.
The runner defaults to mode 11 with --host-experts, and --warm N still controls
the swap budget. Mini Q8 now uses M5_DECODE_MODE=11, matching the first
cycle's error and route checks on 24 consecutive steps with two swaps.

Cycle 2 (--warm 2, same short prompts and 24 steps, m5-dec-cycle2.err):

| Prompt | Five decode rates tok/s | Median | Earlier --warm 2 median |
|---|---|---:|---:|
| e1 | 12.96, 13.06, 13.53, 13.71, 13.85 | 13.53 | 10.95 |
| e2 | 13.24, 13.52, 13.66, 13.78, 13.97 | 13.66 | 11.20 |

The new schedules and pinned victim buffers together improved medians by 23.5%
and 22.0% across processes with the same placement and swap counts. The first
segment spent 9.33 and 9.20 ms/step warming in the background on run 5. The
foreground time for second segment exchanges plus any outstanding join was
2.18 and 0.95 ms/step. The output files matched byte for byte. This is a
short-context measurement, with 262144 rows allocated, not filled.

Cycle 3 (mode bit 16) batches resident IQ2_XXS/Q2_K pairs over the grid's
second dimension. Up includes clamped squared ReLU. Down writes separate
rows. One warp per dot and one ordered FMA chain per latent element preserve
the serial accumulation order. Three launches serve each nonempty group.
The grouped path uses static residency, prefill scratch large enough for
the routed experts, and at most ten pairs. Other formats, generic matvec
and projection profiling use the serial path.

Both cards passed the independent full FP64 check over decoded stored weights
and bitwise comparisons to serial for counts 1, 3 and 10 (relative L2 errors
9.85e-8, 6.42e-8 and 8.58e-8). Count 3 uses Flash dimensions 1536/7168.
Mini Q8 checks the fallback and scheduling; its experts are not the Flash
format. Both full kernel suites passed.

With fixed placement and rotating order, grouping (mode 19 vs 3) raised e1
from 13.2406 to 14.4568 tok/s (+9.19%) and e2 from 13.5288 to 15.1392
(+11.90%). Per step, 173.83 and 196.17 resident experts ran in 35.29 and
35.54 groups. This removes about 589 and 678 expert kernel launches per
step, derived from four launches per expert vs three per nonempty group.
These are not counts of all token launches. The generated bytes matched
the controls. In the combined test the runner default for --host-experts
changes from 11 to 27. Warm budget remains explicit (--warm 2).

To compare subsequent cycles use py -3.11 C:/AI/infernix/mistral5-run/compare-decode.py
with one or more .err logs from these two prompts and their matching .out
files. The first log's first mode is the baseline. The script checks at least
five trials per mode, 24 decode steps, printed medians and output equality.
Within each process the runner separately compares greedy token IDs. Match
input settings and promotion policy before interpreting changes across runs.

### Combined decode check (2026-12-20)

m5-dec-cycle4.err, default mode 27 with --host-experts, --warm 2, same e1/e2
benchmark as above, five 24-step runs per prompt, 262144 allocated rows.
The model kept 14.1672 GiB of experts in VRAM and 96.575 GiB in pageable RAM.

| Prompt | Original median | Combined median | Range | Change | Decode swaps |
|---|---:|---:|---|---:|---:|
| e1 C++ | 10.9547 | 15.309 | 14.443-15.690 | +39.75% | 479 |
| e2 chat | 11.1979 | 15.673 | 14.981-16.060 | +39.96% | 449 |

Same swap counts and output bytes as the original --warm 2 baseline. All
greedy IDs matched across repetitions per prompt. Different processes for
the original and final builds. No long-context speed claim. In the last
e2 trial, first/later segments took 42.28/19.88 ms, including 14.92 ms CPU
join and 26.26 ms router readback across segments. Readback includes queued
GPU work. The next measurement should separate GPU work from transfer time
with deferred CUDA events before changing the router again.

### Q8 vector loads and scheduling, cycle 5 (2026-12-20)

Same 262144-row, split 36, e1/e2, 24 steps x 5 benchmark. Fixed
placement, --warm 0. First mode rotates between rounds. Six variants in
five rounds, so the rotation is incomplete. CPU time varied substantially
(e2 mode 179 first trial 79.98 ms CPU vs 37.37 in trial 3).

| Mask | Variant | e1 median | e2 median |
|---|---|---:|---:|
| 19 | control | 14.169 | 14.613 |
| 51 | queue independent mixer and shared work before router event wait | 13.399 | 14.539 |
| 83 | stream query and pinned host result | 13.264 | 14.391 |
| 147 | vector loads for wide Q8 | 14.495 | 15.292 |
| 179 | vector loads and early mixer | 15.096 | 13.996 |
| 275 | diagnostic events on control | 13.538 | 13.330 |

All token IDs matched within each prompt. The vector kernel uses three
aligned 16-byte loads per Q8 record, eight float4 loads for the activation
and the original warp reductions. The fallback covers unaligned inputs,
widths larger than 8192 and widths not divisible by 256. Both device suites
passed bitwise against the previous wide path and against FP64, including a
71-row tail. Cached 5632-square matvec took 27.795 vs 43.42 us on device 0
and 19.455 vs 30.995 us on device 1. For 32768 x 5632 it was 324.81 vs
332.90 and 221.95 vs 232.88 us. Repeated small matrices do not measure DRAM
bandwidth. The mini test with mode 507 passed all 24 positions, worst
relative hidden/logit errors 2.11e-6 and 2.72e-6.

Bit 256 records events on each segment's stream and resolves them after its
existing final wait. Across ten diagnostic runs the median GDP intervals were
16.78 and 6.91 ms/step, host result gaps 10.30 and 6.72, shared 5.46 and
2.03, resident experts 5.59 and 1.94, output head 1.90 on the last card.
Intervals include GPU idle time. Bit 512 tests capture of the independent
GDP and shared projections with one graph per block and Q8 variant. Attention,
expert pointers and all multi-token forwards remain dynamic.

### MTP qualification, 2026-12-20

The optional head in the Flash GGUF is loaded by the MTP test only.
On mini and mini-q8, two 16-step runs agreed with the independent FP64
reference on routes and argmax, worst relative L2 4.01e-7 across both.
For the 64-token real-model teacher traces we freed the target expert
cache before loading the predictor. With only generated history in its
KV cache the predictor matched 42/63 adjacent tokens on e1 and 45/63 on e2.
Skipping the already accepted rows gives 27/37 and 26/37 simulated hits,
respectively, with one trailing single on e2. Isolated head costs were
3.09 and 3.25 ms/row. These numbers exclude verification and rollback.
The historical decode medians did not use this head.

### Paired target verification, 2026-12-20

The standalone MTP driver now has an opt-in `--paired` experiment. Target
and predictor stay loaded together. Context capacity 8192, FP16 target
caches, 128-row prefill, split 36, fixed frequency placement, no expert
swaps. Each prompt starts from reset, with only generated history in the
predictor. Timings include the final prompt token, both heads, verification,
cache updates and any rollback. The harness alternates serial and paired
order and checks every emitted greedy ID against serial. Five 24-token
runs per variant and prompt, including the first run.

| run | e1 serial | e1 paired | e2 serial | e2 paired |
|---|---:|---:|---:|---:|
| m5-paired20 | 14.118 | 14.929 | 14.604 | 14.631 |
| m5-paired21 | 13.465 | 16.102 | 14.948 | 16.867 |

The original paired path reused dense Q8 records, executed host expert
rows separately, checkpointed recurrent state with device copies, and
hid rejected KV writes by restoring the cursor. The second version also
used pinned transfers, one host team dispatch for both route lists, and
GDP graphs. The serial control in the second experiment also enabled
vector Q8 and graphs. Expert capacity changed slightly because checkpoint
space was reserved up front (96.209 vs 96.287 GiB of host experts).
The comparison within a run is stronger than the comparison across runs.

Both experiments accepted 10/12 on e1 and 10/13 on e2. All generated IDs
matched. The second run included an e1 outlier at 9.583 tok/s and 186.75
ms per verification. Median verification was 108.60 ms on e1 and 101.05
ms on e2. At 40 tok/s and 10/12 acceptance the entire cycle would need
to fit in 45.83 ms before accounting for single steps. This experiment
does not qualify 256k, warming, sampling or the server. In particular,
40 heads times 2 crossed a normalization dispatch threshold on Flash.
The recorded ID checks do not prove bit-identical hidden states on Flash.
The next version preserves the one-token normalization dispatch.

### Exact paired kernels and routing, 2026-12-20

The follow-up run m5-paired22 added a shared AVX2 weight decode and two
accumulators for common IQ2_XXS and Q2_K routes. It submitted the paired
host job before the grouped resident launches, captured GDP graphs,
checkpointed row zero inside the GDP and convolution kernels, and matched
the single-row dispatch for normalizations. The mini test checked forced
acceptance, rejection, state, logits and route counts. Worst hidden and
logit relative L2 vs FP64 were 2.17e-6 and 2.67e-6. The head matched the
oracle on four recursive drafts and after discarding the speculative rows.

On the synthetic fully shared CPU case, 10 quantized experts with 11
workers took 1.568 ms for a single row and 1.616 ms for two in the best
trial. Both outputs matched independent serial runs bitwise. Worst relative
L2 vs the dequantized reference was 3.86e-4. On 192 real teacher tokens,
adjacent target routes shared only 40.5 percent of their expert IDs.
The test logs do not establish this same overlap on speculative misses.

The kernel suites on both cards passed. Snapshot checks for key dimensions
32, 64 and 128 were bitwise equal to the serial states and within 6.03e-8
relative L2 vs FP64. The experimental two-plane Q8 layout preserved the
serial bits but regressed on 5632-square pairs. Device 0 went from 73.58
to 78.94 us and device 1 from 51.69 to 55.88 us. It stays benchmark-only.
An eleven-AXPY graph took 16.40 and 11.52 us median per replay on the two
cards. This synthetic graph excludes route readback and host synchronization.

| prompt | serial | MTP | logit gap 1 | spin 1500 us | context + MTP |
|---|---:|---:|---:|---:|---:|
| e1, 24 | 14.72 | 17.57 | 16.45 | 17.40 | |
| e2, 24 | 14.77 | 17.36 | 18.59 | 14.84 | |
| e3, initial 64 | 13.48 | 14.60 | | | 15.32 |

Every row passed five alternating trials per variant with matching IDs.
Separate forced-rejection, acceptance and continuation audits compared the
full hidden and logit arrays bitwise on each of the three real prompts.
The short trials do not cover the sparse index beyond 2048 tokens. The
first 64 tokens on e3 were dominated by reasoning. The later policy run
times a different interval on the same editing task.

Design references were [ds4 GDP snapshots](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4_mistral5_cuda.cuh#L279-L445),
[vLLM Mistral 5 MTP](https://github.com/vllm-project/vllm/blob/4ad0b8659f1b8583722b5b0ca9e1d2fc05e669af/vllm/models/mistral/mistral5/nvidia/mtp.py#L270-L294)
and [Strata Q8 packing](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/kernels/cuda/native_mmvq.cu#L4281-L4289).
No external inference engine is required at runtime.

### Ten proposal policies, 2026-12-20

m5-paired23, MTP test with --policies, split 36, 8192 capacity, fixed
frequency placement, five rotated trials each. Prefill is excluded.
A prefix checkpoint keeps recurrent state on the host and rolls back
the cursor over an immutable KV prefix. It is valid only on the same
program with fixed host experts and is invalidated on reset. e1 and e2
measure the first 24 tokens. e3 measures 64 after 96 untimed target
steps. The index is the geometric mean of the three median ratios.

| policy | code | chat | C++ edit | index |
|---|---:|---:|---:|---:|
| hybridgate | 19.641 | 18.241 | 15.305 | 1.232 |
| gated | 18.133 | 18.010 | 15.606 | 1.202 |
| hybrid | 19.215 | 16.983 | 15.421 | 1.197 |
| calibrated | 17.820 | 17.733 | 15.443 | 1.185 |
| paired | 17.831 | 17.584 | 15.561 | 1.185 |
| recycle | 17.647 | 17.475 | 15.234 | 1.170 |
| savings | 17.938 | 17.002 | 15.395 | 1.170 |
| ucb | 17.385 | 17.782 | 15.037 | 1.166 |
| prompt | 16.440 | 15.997 | 13.638 | 1.070 |
| suffix | 16.482 | 15.925 | 13.645 | 1.069 |
| serial | 14.803 | 15.430 | 12.835 | 1.000 |

All 165 runs matched the control's greedy IDs for their prompt. A separate
bitwise state and logit probe passed on each prompt. The probe rebuilds the
edit prefix via prefill. Both 192-token teacher traces (22 and 23) also
matched on all teacher IDs and all draft IDs. The combined history + MTP
margin policy was fastest overall on these short prompts, with 11/11,
10/11 and 30/32 accepted proposals. UCB never switched to serial and no
rejected successor matched again. These measurements do not establish
the benefit of recycling or an advantage on long contexts. The regular
runner remains unchanged with respect to speculative decode.

### Persistent coding session (2026-12-20)

The clean short replica m5-paired24 passed all 165 greedy comparisons
plus three state audits. Hybridgate was 1.222x serial by geometric mean.
Short prompts are regression controls only. Use the 15-turn jobqueue-long
task with a cap of 4096 generated tokens per reply and natural EOS.

The MTP benchmark supports --conversation FILE --live hybridgate
--turn-warm 48. A single target keeps the recurrent state and KV across
turns, appending only new prompt IDs. The proposal head resets per reply.
Live runs can promote up to 48 experts per segment every 128 tokens and
between turns. Only committed routes count. Window rates exclude promotions,
reply rates include in-reply promotions. Report aggregate tokens divided
by elapsed generation time and also include between-turn promotion time.
Changing placement can change rounding because CPU and device expert
arithmetic differ. Compare token IDs at fixed placement and report any
divergences separately. Never infer greedy parity from acceptance alone.

### Optimization protocol

For each performance decision investigate at least five alternatives.
Use the same inputs, warmup boundaries, exactness checks and elapsed-time
denominator. Record rejections and the evidence for the selected option.
Keep exploratory runs separate from speed claims. Compare complete
multi-turn sessions, flag reasoning-only and capped turns, and include
promotions in sustained throughput.

The CPU matrix crosses three IQ2 implementations (scalar table indexing,
AVX2 gather and SIMD parity) with two activation schedules (separate and
fused). The CUDA Q2 matrix crosses two and four lanes per thread with
64, 128 and 256 threads, plus the single-lane baseline. For placement,
compare fixed, scalar and pinned batch promotion, lower frequency, and a
cost gate based on expected reuse per link. The short decode policy sweep
also covers ten alternatives, documented in the benchmark directory.

Research leads, pending direct validation on this system

* [Strata 5765](https://github.com/Niko1221/Strata/pull/5765) and
  [llama.cpp 31420](https://github.com/ggml-org/llama.cpp/pull/31420)
  motivate AVX2 parity and explicit unrolling on MSVC.
* [Basalt 3406](https://github.com/jesdga95/basalt/pull/3406) motivates
  measuring Q8_K zeros before changing Q2_K memory layout. The upstream
  kernel targets a different format and ISA.
* [Basalt 3100](https://github.com/jesdga95/basalt/pull/3100) motivates
  staging only confirmed expert identities at the next prefill layer.
* [FlashInfer 10072](https://github.com/flashinfer-ai/flashinfer/pull/10072)
  is a candidate reference for the DeepSeek indexer, subject to exact
  candidate selection and architecture checks.

### IQ2 and Q2 qualification (2026-12-20)

First exploratory persistent run, jobqueue-long.json, hybridgate with
48 exchanges per device per 128 tokens and per turn. 42,505 generated
tokens across 15 turns gave 13.193 tok/s including all promotions, 13.505
from turn six onward and 13.064 including incremental prompt ingestion.
This run overlapped web research on the host. Several replies reached
the 4096 limit inside reasoning. Do not compare it as an A/B control
against the longer low-effort fixture.

CPU synthetic Flash shapes, 10 experts on 11 workers, medians of 20
rounds in milliseconds (single / fully shared pair). Binary samples
matched the baseline for all six modes. Worst relative L2 against the
FP64 reference was 0.000386397 for IQ2_XXS/Q2_K with Q8_K activations.

| IQ2 implementation | separate quantization | fused up and quantization |
|---|---:|---:|
| Original | 1.667 / 1.864 | 1.461 / 1.644 |
| AVX2 gather | 1.996 / 2.303 | 1.820 / 2.056 |
| SIMD parity and unrolling | 1.351 / 1.716 | 1.273 / 1.607 |

CUDA grouped IQ2_XXS up, squared ReLU, Q2_K down and weighted sum,
3 resident experts at Flash dimensions, median microseconds across five
sets of 100 launches. All grouped sums matched the serial kernels bit
for bit and passed the independent FP64 test on both devices.

| Q2 mode | virtual lanes | threads | PRO 4000 | 5080 |
|---|---:|---:|---:|---:|
| 0 | 1 | 256 | 131.158 | 92.320 |
| 1 | 4 | 256 | 111.644 | 75.898 |
| 2 | 4 | 128 | 104.875 | 74.730 |
| 3 | 2 | 256 | 110.804 | 77.511 |
| 4 | 2 | 128 | 107.333 | 73.838 |
| 5 | 4 | 64 | 103.352 | 73.804 |
| 6 | 2 | 64 | 108.150 | 73.827 |

Mode 5 and fused SIMD IQ2 selected for the next opt-in live trial.
The differences among the fastest modes on the 5080 are within noise.
The two-device mini program exercised two batched promotions and prefix
replay with worst logit error 2.80e-6. MTP FP64 worst L2 was 4.02e-7.

### Extended coding task and sparse Q2_K experiment

The extended 15-turn session used low effort, 8192 tokens per reply,
split 36, 69632 context capacity, 512/2048 prefill, full MTP residency,
hybridgate, 48 promotions per segment per window and at turn boundaries,
batched pinned exchanges, SIMD parity IQ2 with fused quantization and
Q2 GPU mode 5. All 15 turns ended at EOS. Across 46,551 generated tokens,
15.133 tok/s including promotions, 15.204 from turn six, 14.988 including
incremental prefill. Timings omit all side trials and model load.

Each turn had 11 side trials starting from the same prefix. All 165 matched
the live prefix and serial IDs. On these windows only, serial measured
12.092 tok/s, MTP 13.297, gated 13.783, hybrid 13.312, prompt 12.258,
suffix 12.389, UCB 13.092, savings 12.416, recycle 13.196, calibrated
13.569, hybridgate 13.756. The two leaders differ by about 0.2 percent.
These checks do not certify every token of every full answer.

Q8_K samples across both trials and live generation had 12.864 percent
nonzero entries but only 18.457 percent of groups of 16 were all zero.
The CPU sparse-down test uses 36 matrices with identical data and distinct
addresses. Six experts per dispatch, 11 workers, medians of 24 dispatches.
Three panel heights each ran with and without skipping groups of four
zero inputs. At 13 percent density and in microseconds per expert, original
77.75, 32 rows 74.91/82.12, 64 rows 77.08/74.27, 128 rows 76.93/85.46
(dense/sparse). At 5 percent density 128-row sparse reached 55.88 versus
79.93 original. Outputs matched the original dot bitwise and FP64 relative
L2 stayed below 6e-8 for 5, 13, 25 and 50 percent density. Excludes layout
conversion. The gain at realistic density does not justify a duplicate
layout or format changes. The test stays separate from live inference.

### Streaming the MTP experts and scheduling the join

Reducing the MTP cache to 32 slots and the prefill chunk to 128 left
1875 and 791 resident target slots. The predictor used 3.076 GiB of pinned
RAM and target host experts used 94.7245 GiB. The live task generated
47,756 tokens (18,719 in answers) across 15 natural EOS replies. Throughput
was 16.206 tok/s with promotions, 16.345 after turn five, 16.049 including
incremental prefill. The CPU join averaged 22.92 ms per token and the
router wait 25.42 ms. The latter includes outstanding prior GPU work.
Placement and prefill chunk changed from the earlier task, so the answers
differ and this is not an isolated cache speedup.

Replaying the actual draft routes at 10/16/32/64/128/256/512 slots gave
22.28/20.97/18.38/14.80/10.00/4.13/0 MiB of uploads per generated token.
At 32 slots all 142,640 uploads were accounted for. These are replayed
volumes, not measured runtimes at the other capacities. The tiny MTP
models also compared all predicted logits and routes against full device
residency with capacity equal to top-k and forced evictions.

With target slots fixed, a subsequent run alternated seven synchronization
modes in 128-token windows. All 47,756 IDs, MTP routes and upload counts
matched the previous run. Overall 16.098 tok/s. In 46 complete cycles,
the original, query, stream wait, record, record/query, event wait and
poll modes gave 16.614, 16.550, 16.152, 16.162, 16.252, 16.442, 16.288
tok/s respectively excluding warm transfers. Keep the original schedule.
Waiting early moves cost between counters and does not improve throughput.

### Paired Q8_0 decode loads (2026-12-20)

Keep the FP32 accumulation order, warp tree and group order. Compare
six aligned load schedules with the scalar kernel. Each entry below is
the geometric mean of per-shape elapsed time divided by the control.
Ten shapes per GPU, including a partial row tile and a 22528-wide input,
five batches of 20 calls per shape, median elapsed time. All variants
matched the verified control bitwise on both cards. The control checks
serial Q8_0 and the independent FP64 reference.

| INFERNIX_M5_PAIR_LOAD | vector reads | rows | PRO 4000 | 5080 |
|---|---|---:|---:|---:|
| 0 | neither | 8 | 1.000 | 1.000 |
| 1 | activations | 8 | 0.714 | 0.692 |
| 2 | weights | 8 | 1.093 | 1.079 |
| 3 | both | 8 | 0.740 | 0.740 |
| 4 | both | 4 | 0.808 | 0.787 |
| 5 | both | 12 | 0.732 | 0.693 |
| 6 | both | 16 | 0.755 | 0.734 |

Select mode 1 in the fixed-placement profile. The combined loads were
less consistent. Weight vectorization alone regressed on average. Keep
the original fallback for other layouts and the environment switch for
other GPUs.

One full 15-turn comparison per configuration, same 1875/791 placement,
32 MTP slots, 128-token prefill chunk, hybridgate, 48 promotions per
boundary and original CPU join. Mode 1 won on every turn. Including
promotions, elapsed time fell from 2946.72 to 2807.94 seconds, or 16.206
to 17.007 tok/s (+4.94%). Turns 6 through 15 reached 17.168 tok/s and
the full conversation including incremental prefill reached 16.836.
The 366 complete 128-token windows exclude the following swaps. Of these
41 reached 20 tok/s versus two previously. Peak 21.337 tok/s.

All 47,756 greedy IDs (18,719 answer tokens), predictor routes and upload
counts matched. Each turn emitted EOS. The hybrid accepted 19,031 of
24,165 proposals. Router wait including outstanding device work fell
from 25.42 to 22.80 ms/token. Host join stayed at 22.92 ms/token.
Both counters are host wall intervals. This leaves 58.80 ms/token total
against the 25 ms target. Even eliminating the entire measured host join
in isolation would leave 35.88 ms/token with all other costs unchanged.

### Full serial quality check and longer history proposals

Ran the same binary and fixed-placement profile with --live serial. The
head remains allocated so the serial run has the same target capacity.
The serial generator never asks it for proposals. All 15 turns, prompt
boundaries and 47,756 greedy IDs matched hybridgate with paired load 1.
This verifies exact greedy output on this fixture, including reasoning
and EOS. It says nothing about code correctness, sampling or 256k quality.

| mode | seconds with swaps | tok/s | turns 6-15 | with prefill |
|---|---:|---:|---:|---:|
| serial | 3656.54 | 13.060 | 13.045 | 12.961 |
| hybridgate load 0 | 2946.72 | 16.206 | 16.345 | 16.049 |
| hybridgate load 1 | 2807.94 | 17.007 | 17.168 | 16.836 |

The full hybrid path won all 15 turns versus serial, saving 848.60 s
(+30.22% throughput). Serial router wait and host join were 37.75 and
23.65 ms per token. This is one full session per mode. Repetition and
thermal variance remain open. The hybrid combines MTP and history lookup.

Replayed serial IDs using bench/replay-suffix.py with minimum suffixes
1, 2, 3, 4, 6, 8 and widths 2, 3, 4, 6, 8, 16 including the bonus token.
Only committed assistant tokens are visible, including reasoning. No
user text, MTP or future target tokens enter proposals. Truncate at the
128-token swap boundary. The minimum length of one won on tokens per
pass at every width, with 1.347, 1.492, 1.571, 1.649, 1.686 and 1.734.
At width 16 the replay accepted 20,215 out of 329,247 proposed IDs.
Even pricing a wide verification at one average serial step gives only
22.644 tok/s under this cost model. This is a projection, not a GPU
measurement or a bound on learned drafts. Defer a history-only wide
verifier. A 40 tok/s result at the same per-pass cost would require
over 3.06 tokens per pass, or a substantial reduction in pass latency.

### Optional INT8 caches and temporary expert slots

The Flash runner accepts `--int8-caches` instead of `--half-caches`.
Each cache row stores signed bytes and one FP32 scale. This is a lossy
choice and is off by default. `--kv-experts N` permits up to N extra
GPU experts per device in unused contiguous KV rows. Enable the host tier and disable per-token exchanges
with `--host-experts --warm 0`. Host copies remain available.
The placement is ranked at load and retirement is monotonic. Reserve
the complete comparison interval before comparing speculative trials.
Reset and prefix restore do not refill retired slots.

On the two-device Windows test machine the kernel test modes `int8` and
`int8-long` passed on both devices, including the last four rows at
262144 capacity. On device 1 the long tensor test measured worst
relative L2 0.000357 against FP64 on the decoded rows, with no incorrect
index selections. Program test mode `kv` passed on both mini fixtures,
including parallel prefill and context overflow. The full 422B checkpoint
has not been timed or quality-qualified with these options.

## Parallel route ranking and forced decode replay

The 422B Windows test used a PRO 4000 Blackwell followed by a 5080, split at
36, 40960 capacity, half caches, frequency placement, 48 GiB pinned and a
10868-token prompt. Four processes ran control, parallel, parallel, control.
Each interleaved two spans for four passes apiece. Excluding the first pass
per span per process, median prefill over six samples was 499.73 vs 504.60
tok/s at span 8192 and 497.24 vs 509.85 at span 10867. All spans produced
top-1 ID 34 and all four 64-token outputs matched byte for byte. Set
`INFERNIX_M5_PARALLEL_ROUTE=1` to rank independent token rows when the pool
is idle. Serial weighting and token-order bookkeeping are retained.

A separate serial replay fed identical sequences of 882, 1536 and 1536
tokens at 262144 capacity with INT8 caches and fixed expert slots. Record
one array of token IDs per turn in `replay_ids` and use `--live serial`.
Compare `predicted_ids` separately from `fed_ids`. These are teacher-forced
measurements and do not measure speculative acceptance or free generation.

| Configuration | Combined tok/s | Predictions differing from control |
|---|---:|---:|
| Control | 12.233 | 0 |
| PAIR_LOAD=8, PARALLEL_WARM=1, CPU_Q8_AVX2=1 | 12.307 | 0 |
| 300 borrowed KV slots | 12.317 | 72 |

All three environment names above take the INFERNIX_M5_ prefix. The paired
projection check passed on both GPUs. Single-run differences below one
percent are inconclusive. The borrowed-slot path changed 7, 22 and 43
predictions respectively. A separate live hybrid run measured 14.78 vs
14.33 tok/s with different generated sequences. Do not select lending
by default from these results. These runs do not establish full-window
quality or equivalence to unquantized caches.
