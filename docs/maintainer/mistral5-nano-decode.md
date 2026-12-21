# Nano decode comparison with Basalt 0.10.0

## What the measured server ran

The Basalt tag resolves to [a4cfc94](https://github.com/jesdga95/basalt/tree/a4cfc94f798402d9895a55a68fdd3fafcc6ec429).
The installed server reported 0.10.0. Its startup log identified a 5080
primary running dense layers and KV, 6,931 experts on the PRO 4000,
10 expert copies per layer on the primary and an 11-worker CPU pool.
GPU peer access failed the startup probe, so exchanges went through the
host. Main weights were 4.28 GiB and on-card expert storage was 22.48
GiB. Reordering two contiguous layer ranges cannot reproduce this layout.

The [coding replay](mistral5-nano-formats.md) ran one sequence. The
three Basalt requests reported 981, 904 and 1,001 windows for 2,047
decoded tokens each. That is 2.13 output tokens per verification window
and about 21 ms per window on average. The timing includes drafting.
In this server the reasoning cap can split a request into two engine
runs. The [timing formatter](https://github.com/jesdga95/basalt/blob/v0.10.0/serve/service_core.py#L154-L181)
uses the last draft counters, so do not divide the reported accepted
drafts by the full request length. The engine log shows both runs.

## Five mechanisms to compare

1. **Verify multiple rows.** A default [four-row window](https://github.com/jesdga95/basalt/blob/v0.10.0/docs/models/mistral5.md#L164-L168)
   verifies one anchor and up to three chained candidates. The target
   retains only the accepted prefix. Compare greedy IDs, all rejection
   positions, subsequent logits and committed routing statistics.
2. **Reduce draft work.** The installed server loaded 33,280 vocabulary
   rows and a 30 MiB two-bit screening copy. [Draft selection](https://github.com/jesdga95/basalt/blob/v0.10.0/src/models/mistral5/session_mtp.cpp#L150-L196)
   uses an approximate pass, then rescores candidates. The
   [screening contract](https://github.com/jesdga95/basalt/blob/v0.10.0/include/basalt/kernels/mx_screen.hpp#L1-L5)
   permits a different proposal. The target must still pick across the full
   vocabulary. LI accepts a local ID list and packs the selected BF16
   rows. The supplied text file alone contained 32,768 IDs. No third-party
   vocabulary, binary, or weights are bundled.
3. **Overlap experts.** Basalt [routes before the mixer](https://github.com/jesdga95/basalt/blob/v0.10.0/src/models/mistral5/session_forward.cpp#L272-L305)
   and [forks device experts](https://github.com/jesdga95/basalt/blob/v0.10.0/src/models/mistral5/session_forward.cpp#L357-L391).
   CPU and peer dispatch use mapped queues. Expert copies follow the
   [previous window](https://github.com/jesdga95/basalt/blob/v0.10.0/src/models/mistral5/experts.hpp#L25-L34).
   LI still reads router scores to the host. Its experimental overlap
   submits the mixer and shared work behind the readback and launches
   resident experts for all rows on a separate stream.
4. **Reduce weight traffic.** Basalt uses [MXFP8 for most large projections](https://github.com/jesdga95/basalt/blob/v0.10.0/docs/models/mistral5.md#L27-L35)
   and [Q8_1 activations](https://github.com/jesdga95/basalt/blob/v0.10.0/src/models/mistral5/session_forward.cpp#L101-L109)
   in decode. LI retains BF16 weights and FP32 accumulation. Changing
   target precision requires a separate quality test. The Basalt pack
   and the local NVFP4 checkpoint are different quantizations.
5. **Remove host launches.** The single-window path caches [CUDA graphs by shape](https://github.com/jesdga95/basalt/blob/v0.10.0/src/models/mistral5/session_forward.cpp#L45-L85)
   and captures the [draft chain](https://github.com/jesdga95/basalt/blob/v0.10.0/src/models/mistral5/session_mtp.cpp#L211-L235).
   LI captures GDP subgraphs. Its greedy verification can return the
   winning IDs directly instead of copying each full logit row.
   Full graph capture would also require moving routing and expert task
   submission out of the host launch loop.

## Verification

Run the existing paired benchmark with `--window4` instead of `--paired`
and optionally `--draft-vocab PATH` (whitespace-separated unique token IDs,
hash comments). Use `--overlap-nano` to test the separate stream. The
unmodified 128-token coding prompt with three repetitions measured
37.66 tok/s serial and 39.80 tok/s with three proposals and the reduced
head before the stream and on-device selection changes. All IDs matched.
64 of 186 offered drafts were accepted in 63 windows. Draft generation
took about 2.6 ms per window, verification 47?48 ms. The earlier
single-proposal median of 44.12 tok/s was faster. Window length alone
does not account for the difference from Basalt.

### Multi-turn validation

Use the same frozen JSONL recording and expert profile as the original
benchmark. Both stay local. Run `infernix_mistral5_run` with these arguments:

```text
nano-compact.infernix --host-experts --split 26 --context 24576 --cache-gib 14,5
--half-caches --prefill-tokens 1024 --span-tokens 8192 --reuse-prefix
--max-tokens 2048 --effort high --chat-jsonl requests.jsonl
--placement coding.routes --decode-mode 659 --mtp-window 2 --mtp-check
--draft-vocab mistral5-mtp.txt
```

The check restores the prefix and compares every greedy ID against serial
execution outside the speculative timer. Global counters include both
passes. The draft state resets on each request. Accepted drafts advance
the private cache with verified hidden states. Final target logits always
span the full vocabulary. Keep the 19 GiB fixed target cache for both
passes because the resident predictor also needs memory on the 5080.

| Turn | Serial tok/s | Pair tok/s | Accepted / offered | Matched |
|---|---:|---:|---:|---:|
| Ledger | 26.46 | 35.08 | 826 / 1,220 | 2,048 |
| Rollback | 26.34 | 35.51 | 834 / 1,213 | 2,048 |
| Snapshots | 26.63 | 34.38 | 782 / 1,264 | 2,048 |

The initial two-row run used host logit selection and sequential GPU
expert submission. Aggregate 34.99 tok/s versus 26.47 serial. Of
175.62 s in speculative decode, the verifier consumed 168.57 s.
Only 6.30 s went into proposal generation. Speeding up the draft alone
cannot close the measured gap.

### Four rows, concurrent resident experts and GPU selection

Replace `--mtp-window 2` with `--mtp-window 4 --overlap-nano` in the
replay above. The target now sends only the greedy IDs back for selection.
The mixer and shared path can run before the CPU finishes ranking the
experts. The transfer stream processes all the local resident experts in
three launches, joining the main stream before the final reduction.

| Turn | Serial tok/s | MTP tok/s | Accepted / offered | Windows | Matched |
|---|---:|---:|---:|---:|---:|
| Ledger | 26.41 | 38.07 | 1,150 / 2,686 | 896 | 2,048 |
| Rollback | 26.59 | 38.17 | 1,150 / 2,688 | 897 | 2,048 |
| Snapshots | 26.74 | 35.71 | 1,070 / 2,929 | 977 | 2,048 |

Total 6,144 tokens in 164.796 s, 37.28 tok/s versus 26.58 serial
(+40.3%). Load was 81.03 s and is excluded. The initial prefill ran
at 978.33 tok/s. The next two turns reused 11,866 and 12,399 tokens.
The combined changes gained 6.6% over the earlier pair trial. Do not
attribute the gain to window size alone. Serial parity here refers to
the LI target on the same saved prefix, not to the Basalt checkpoint.

The verifier used 150.99 s, drafts 13.15 s and advances 0.49 s. Overall
time per window was approximately 59.5 ms versus 21.0 ms on Basalt,
including a small number of unpaired boundary steps. Effective yield
was around 2.22 versus 2.13 tokens per window. This points to verifier
latency as the priority. Separate hardware placement from quantization
in follow-up experiments. Retain the current path as the exact reference.

### Blackwell block-scaled expert experiment

Add `--nano-fp4 2` or `--nano-fp4 8` to the four-row replay.
Omitting the flag keeps the SIMT path. Resident target and draft experts
use native E2M1 ? E2M1 with UE4M3 scales. The B columns encode successive
residuals of the same finite activation vector. This is specific to the
Nano NVFP4 layout. It does not convert an IQ codebook, Q2_K or BF16 dense
weights. The Windows sm_120a group-test binary contains
`OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`.

With distinct inputs, an empty token and ten jobs on the last token, the
independent FP64 oracle measured relative L2 0.012808 for two terms and
4.19e-7 for eight. Tests overwrite all scratch before each call and check
the activated intermediate too. The earlier uniform-input test could
reuse stale intermediate values. The timed case remains four rows with
six jobs, 200 iterations after warmup, in microseconds per window.

| GPU | SIMT | MMA 2 | MMA 8 |
|---|---:|---:|---:|
| PRO 4000 | 66.58 | 68.17 | 73.88 |
| 5080 | 47.59 | 50.69 | 51.30 |

| Turn | Serial tok/s | MTP tok/s | Accepted / offered | Matched |
|---|---:|---:|---:|---:|
| Ledger | 25.26 | 33.30 | 1075 / 2915 | 2048 |
| Rollback | 25.75 | 38.95 | 1157 / 2668 | 2048 |
| Snapshots | 25.83 | 36.63 | 1081 / 2898 | 2048 |

Two terms generated 6144 tokens in 170.005 s (36.14 tok/s). Cold prefill
was 961.57 tok/s. Load took 233.86 s, excluded. The previous SIMT replay
was 37.28 tok/s. Single runs cannot establish a small speed difference.
The MMA path requires two additional packing launches. Keep it opt-in.
All ID checks compare against serial at the same precision and placement.
The two-term path can change the text and expert routing. The oracle
error is a projection error, not a model quality score.

### Short windows on Blackwell

The fixed-placement three-turn replay exercises saved conversation prefixes
with frozen assistant answers. The benchmark does not feed its generated
answer into the next request. The decoder verifies every token against
serial greedy decoding from the same recurrent checkpoint.

The original BF16 kernel and four variants were compared at 32768 by
3072, reusing rows across four tokens. Four 32-column stripes and four
warps per block reached 580/845 GB/s on PRO 4000/5080, versus 522/756
for the original. Eight stripes dropped to 469/606. No meaningful gain
at one token. The single-row path remains unchanged. Run
`infernix_mistral5_nano_dense_test DEVICE bench` to repeat the isolated
measurement. Each tested variant is checked against the reference
accumulation and the latter against an independent double dot product.

The short-window attention dispatch exposes 16 independent heads and
separate output dimension tiles. Only the Nano geometry is eligible.
Softmax, index order and FP32 accumulation order stay the same. GDP scan
state and rollback snapshots use consecutive keys within each value.
Verification batches normalization launches but chooses the reduction
tree using the same row count as a single step. Run
`infernix_mistral5_kernels_test DEVICE windows` to check windows of one
through four rows including selection, FP64 attention and GDP state.

The first combined run returned 45.58, 46.68 and 43.82 tok/s. The weighted
rate was 45.33 tok/s over 6144 tokens. Serial replay matched every token.
Initial prefill measured 964.94 tok/s. These are single runs. Load and
the extra serial correctness check are excluded from the decode time.

The next run includes a single AVX2 worker round for three or four
tokens, matching common experts in pairs without changing the order of
the weighted sum. The CPU test compares one and eleven workers against
serial calls including empty routes, reversed lists and distinct inputs.
The GPU now caches route and feed-forward tail graphs by block, window
size and presence of host results. Rollback graphs depend on the accepted
depth. Dynamic expert pointers stay outside these graphs. The short
attention mapping also runs on the draft head. The four-head index
specialization is limited to Nano FP16 caches.

| Turn | Serial tok/s | MTP tok/s | Windows | Accepted / offered | Matched |
|---|---:|---:|---:|---:|---:|
| Ledger | 37.12 | 52.04 | 896 | 1150 / 2686 | 2048 |
| Rollback | 37.23 | 52.56 | 897 | 1150 / 2688 | 2048 |
| Snapshots | 37.51 | 49.17 | 977 | 1070 / 2929 | 2048 |

Total 6144 in 119.966 s, 51.21 tok/s. Cold prefill 964.61 tok/s.
This includes first-use graph capture. The first turn took 39.35 s
and the second 38.97 s. These workloads differ, so the difference
does not measure graph setup in isolation. Verification used 111.25 s
and proposals 8.07 s. At the same yield of 2.22 tokens/window the
100 tok/s target needs 22.2 ms/window including drafts, compared with
43.3 ms measured here. No loss of greedy parity in this replay. The
benchmark uses the default SIMT experts without the residual MMA flag.

## Native MXFP8 experiment (SM120, CLI only)

Pass `--nano-mx8` to the Nano runner. The checkpoint, the server and the default
BF16 path are unchanged. During load the runner packs large BF16 block matrices
into E4M3 fragments with one UE8M0 scale per 32 weights. For windows of 1?4
tokens each activation uses a high part and a separately scaled residual.
One m16n8k32 instruction covers all four token pairs. Long prefill stages the
quantized weights in a reusable BF16 buffer (72 MiB per device). The original
BF16 output head remains available for MTP draft vocabulary gathering. A
separate 792 MiB packed head handles short target windows. The routed experts
still use NVFP4 weights with the default SIMT path.

The dense test checks packed products against independent FP64 dots on the
original BF16 data. Relative L2 was 2.33?2.58% on both GPUs, including
per-row/per-tile range changes, zero rows and zero activation blocks. This
is lossy. Greedy matches below compare MTP to serial **within the same
precision**. They do not establish parity to BF16 or assess coding quality.

Four-token dense microbenchmark, 50 iterations per kernel. Effective GB/s
uses original BF16 weight bytes, not measured physical memory traffic.

| GPU | BF16 mode 1 | MXFP8 | Ratio |
|---|---:|---:|---:|
| PRO 4000 | 580.4 | 878.5 | 1.51x |
| RTX 5080 | 845.5 | 1588.5 | 1.88x |

A discarded pilot kept all BF16 originals too. The extra 4051 MiB forced
a 12+3 GiB expert budget. It managed only 45.65, 41.24 and 44.57 tok/s
over three 256-token turns. With packed blocks replacing the originals and
the usual 14+5 GiB expert budget, three 512-token turns reached 54.36, 53.64
and 54.71 tok/s (1536 tokens in 28.322 s, 54.23 tok/s). All 1536 IDs
matched serial. Different lengths and prefill precision prevent attributing
that difference solely to expert residency.

### Long replay with adaptive cache allocation

Same frozen prompts, 24,576 context, split 26, mode 659 and MTP window 4.
Add --nano-mx8 and omit --cache-gib. The allocator reserved 1 GiB and
2 GiB respectively and placed 23.45 GiB of experts in VRAM. Placement
remained fixed through the replay. The first prefill reached 915.91 tok/s,
down from 964.61 on BF16. No speed claim for prefill.

| Turn | Serial tok/s | MTP tok/s | Windows | Accepted / offered | Matched |
|---|---:|---:|---:|---:|---:|
| Ledger | 41.89 | 61.17 | 909 | 1138 / 2726 | 2048 |
| Rollback | 41.93 | 58.27 | 970 | 1077 / 2907 | 2048 |
| Snapshots | 42.08 | 58.37 | 984 | 1063 / 2950 | 2048 |

6144 tokens in 103.7194 s, 59.24 tok/s (+15.7% vs BF16 with 19 GiB).
This measures the combined configuration. At 2.146 tokens per window,
100 tok/s requires 21.46 ms/window instead of 36.23 ms. Target verification
alone took 94.15 s, about 32.89 ms/window. CPU join times were 10.50?10.99
ms/window and router waits 15.55?15.80 ms/window. These are host waits
that can include concurrent GPU work. They are not additive savings.
Serial checks ran after each timed decode and are excluded from throughput.
The replay supplies recorded conversation history and does not feed generated
replies into the next prompt. No claim of end-to-end task completion.

### Submission before CPU join

Repeat --decode-mode with each mask below, --decode-repeat 2, --reuse-prefix
and --max-tokens 192, omitting --mtp-check. Each trial restores the same
prefix and resets the predictor. Two passes rotate the starting mode by
one. All 42 generations matched the first generation for their prompt.

| Mask | Before joining CPU | Ledger | Rollback | Snapshots |
|---|---|---:|---:|---:|
| 659 | none | 58.33 | 57.77 | 56.67 |
| 1683 | stream query | 59.88 | 59.23 | 57.24 |
| 2707 | stream sync | 58.67 | 57.40 | 55.25 |
| 3731 | record event | 60.37 | 59.01 | 57.11 |
| 4755 | record and query | 60.37 | 58.92 | 57.27 |
| 5779 | record and sync | 58.27 | 56.95 | 55.37 |
| 6803 | record and poll | 58.08 | 57.06 | 55.05 |

Medians in tok/s. The first baseline trial includes graph setup. Nonblocking
variants were close, and blocking did not help consistently. These short
diagnostics do not justify changing defaults or claiming a Windows penalty.

## Dedicated expert GPU (experimental Nano runner)

Replace --split 26 with --nano-offload in the adaptive-cache MXFP8 run.
PCI_BUS_ID device 1 (5080) now owns the full target, recurrent state,
KV and predictor. Device 0 (PRO 4000) holds 21.44 GiB of resident NVFP4
experts. The CPU handles the remaining routes during decode. In prefill
the 5080 still processes transient experts. This is fixed placement,
with 24,576 context and no expert promotions. It is not a server preset.

The PRO reuses the latent vectors already read back for routing and sends
one weighted sum per row through portable pinned memory. It runs while
the CPU lane and the 5080 process independent work. The next router
readback fences the pinned buffer reuse. A cross-device CUDA event
variant reached only 65.16 tok/s versus 67.45 for an explicit join on
three 512-token turns. Both passed serial comparison. Keep the explicit
join. The first prefill fell to 819 tok/s on this short trial.

Add --lookup-min 6 to try committed prompt or generated continuations
when six or more tokens match. The MTP cache advances on the anchor,
and target verification and rejection handling are unchanged. Only 67
of 2866 windows used history, accepting 127 tokens in total. The
following result measures the combined configuration, not an isolated
effect of retrieval.

| Turn | Serial tok/s | MTP tok/s | Windows | Accepted / offered | Matched |
|---|---:|---:|---:|---:|---:|
| Ledger | 40.20 | 70.35 | 927 | 1119 / 2778 | 2048 |
| Rollback | 40.24 | 69.81 | 971 | 1076 / 2911 | 2048 |
| Snapshots | 40.44 | 71.06 | 968 | 1078 / 2903 | 2048 |

Total 6144 tokens in 87.2713 seconds, 70.40 tok/s. Cold prefill 815.53
tok/s. Mean CPU experts per window by turn were 144, 144 and 142.
Serial equality checks only validate speculation relative to this target
and placement. They do not prove BF16 parity or equivalent task quality.

### Add a second expert cache

Replace --nano-offload with --nano-dual-cache. After the PRO cache fills,
the next most frequent experts occupy 5080 slots with 2 GiB reserved at
allocation. This run held 930 additional experts, for 24.51 GiB across
both devices. Decode dispatches both device groups beside the CPU group
and adds their results in a fixed order (PRO, 5080, CPU). This changes FP32
association, so different placements can produce different greedy strings.

| Turn | CPU experts/window | Serial tok/s | MTP tok/s | Matched |
|---|---:|---:|---:|---:|
| Ledger | 93.67 | 40.80 | 83.78 | 2048 |
| Rollback | 97.67 | 40.77 | 80.11 | 2048 |
| Snapshots | 92.43 | 40.90 | 80.56 | 2048 |

Total 6144 in 75.4315 s, 81.45 tok/s. First prefill 821.88 tok/s.
The outer PowerShell session reported status 1 after redirected output.
All three serial checks printed PASS and the runner printed totals. The
wrapper's explicit child-failure handler did not run. Subsequent runs
explicitly propagate the numeric child exit code.

### Compact head and mapped transfers

--compact-head keeps the original 1.5 GiB BF16 output head in host RAM
for MTP shortlist gathering. The target uses the same full MXFP8 matrix
in VRAM as before. On this run the 5080 held 1386 experts instead of 930.
Total expert residency was 26.01 GiB. Keep --nano-dual-cache and --lookup-min 6.
Use --decode-repeat 2 without --mtp-check and pass all four modes. Each
turn used 320 generated tokens. All 24 sequences matched the corresponding
first trial. The runner explicitly exited 0.

| Mode | Transfer and submission | Ledger | Rollback | Snapshots |
|---|---|---:|---:|---:|
| 659 | pinned DMA | 85.07 | 74.16 | 84.22 |
| 8851 | mapped | 88.99 | 76.92 | 84.88 |
| 17043 | pinned DMA with query | 86.50 | 75.00 | 83.70 |
| 25235 | mapped with query | 88.30 | 75.98 | 86.06 |

Mapped verification reads the pinned router inputs via the SMs and writes
the final weighted expert sums directly into the pinned result. A stream
join still fences the reader. These are short diagnostic medians in tok/s,
not serial equivalence checks. The first baseline trial includes graph setup.

### Proportional placement and draft argmax

Replace --nano-dual-cache with --stripe-cache, retain --compact-head,
--lookup-min 6 and --decode-mode 8851. The frequency-ordered slots
are distributed in proportion to each GPU's capacity. On the compact
path the draft head now returns one ID instead of 32,768 floats.
The target still covers the full vocabulary.

| Turn | CPU experts/window | Serial tok/s | MTP tok/s | Matched |
|---|---:|---:|---:|---:|
| Ledger | 73.41 | 41.50 | 83.74 | 2048 |
| Rollback | 73.61 | 41.53 | 83.65 | 2048 |
| Snapshots | 66.85 | 41.68 | 82.97 | 2048 |

Total 6144 in 73.6235 s, 83.45 tok/s, exit 0. First prefill 833.61
tok/s. The run used 1385 local expert slots and 26.01 GiB total.
Placement, draft selection implementation and cache capacity changed
together. The timing does not isolate a gain from striping.

### Fused expert return and router readback

Use --nano-dual-cache (PRO first), --compact-head, --lookup-min 6 and
--decode-mode 41619. Bit 15 enables one mapped readback of router scores
and latents, plus an ordered sum of the remote, optional local and optional
host rows in the captured tail. Each combination of active sources has a
separate graph key. Both GPUs passed the independent host reduction and
router layout tests. Resident slots on device 1 numbered 1385.

| Turn | CPU experts/window | Serial tok/s | MTP tok/s | Matched |
|---|---:|---:|---:|---:|
| Ledger | 69.59 | 41.29 | 94.47 | 2048 |
| Rollback | 73.31 | 41.26 | 87.58 | 2048 |
| Snapshots | 70.81 | 41.30 | 88.30 | 2048 |

Total 6144 in 68.2583 seconds, 90.01 tok/s, exit 0. Cold prefill 824.26
tok/s. The run did not retain proportional placement. It is not a
controlled attribution to the two kernels alone. At 2841 windows the
100 tok/s budget is 21.63 ms/window including drafts.

### Fixed-width expert dot products and active CPU worker

Use mode 107155, adding bit 16. The CPU window runs on one dedicated
dispatcher which spins briefly between layers, then parks. The receiver
also spins briefly before parking. The GPU specializes windows to K=768
and K=4096, unrolling four stripes with the same per-lane FMA order.
The isolated SIMT group test went from 66.46 to 55.10 us/window on
the PRO and from 45.37 to 36.24 on the 5080, with both oracle checks
passing. These microbenchmarks reuse matrices.

| Turn | Serial tok/s | MTP tok/s | Windows | Matched |
|---|---:|---:|---:|---:|
| Ledger | 41.41 | 96.98 | 901 | 2048 |
| Rollback | 41.53 | 90.23 | 968 | 2048 |
| Snapshots | 41.40 | 90.69 | 972 | 2048 |

Total 6144 in 66.3982 seconds, 92.53 tok/s, exit 0. First prefill 821.55
tok/s. The same 1385 local slots, proposal counts and accepted counts
as the preceding replay. The combined improvement does not isolate the
worker's contribution. No production preset was changed.

### Shorter MTP vocabulary

With mode 107155 and `--draft-limit 12288` the same replay took 67.9007 s
for 6144 tokens (90.49 tok/s, turns 91.70, 91.85, 88.01). All three
serial greedy checks passed. Draft time fell to 6.50 s but verification
required 2941 windows vs 2841. Local capacity also changed to 1421 slots,
so this comparison includes a placement change. Keep the full draft list.

### Remote GPU scheduling with fixed residency

Use the previous dual-cache command with `--local-slots 1385`, the full
draft vocabulary and the five `--decode-mode` flags in table order.
Bit 17 replays a CUDA graph on the PRO, reading a small job table from
a stable buffer. Bit 18 offloads submission and synchronization to a
dedicated host thread. Neither is enabled by default. The fixed slot
count must fit after the normal desktop reserve.

| Mode | Ledger | Rollback | Snapshots | Total tok/s |
|---|---:|---:|---:|---:|
| 107155 active worker | 95.44 | 89.91 | 90.94 | 92.04 |
| 41619 pool | 97.79 | 90.91 | 91.48 | 93.29 |
| 238227 active + graph | 99.42 | 92.62 | 92.83 | 94.85 |
| 369299 active + thread | 97.86 | 90.59 | 91.51 | 93.22 |
| 500371 active + graph + thread | 98.43 | 91.71 | 92.38 | 94.08 |

Each row counts 6144 output tokens over summed decode seconds. One
process, fixed order, first mode pays for a colder cache. All 15 ID
sequences match, with a separate serial check per turn. Both GPUs
passed the device-table FP64 test and the attention and dense tests.
Mini Nano and Flash and the AVX2 regression passed. The thread did
not beat direct graph submission. Use 238227 for the next experiment.

### Adaptive MTP verification on Nano

The draft GPU returns both the greedy ID and its probability within the
draft vocabulary. Stop extending the chain when the product of those
probabilities falls below the requested threshold. Always verify at
least the first proposal. This heuristic only sizes the speculative
window. History matches still use a full window and every committed
token must pass the full target vocabulary check. Zero disables the
extra softmax reduction. The probability test uses an independent
double-precision sum on the host and includes ties and a uniform row.

The following PowerShell command assumes the same GPU reservation and
preflight checks as above. Supply paths to the runner, checkpoint,
frozen chat requests, frequency counts and draft ID list. The local
slot limit is specific to the measured workstation. Reduce it if the
normal desktop reserve leaves fewer slots. That changes placement.

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:INFERNIX_DEEPSEEK_CPU_SPIN_US = '1200'
& $runner $checkpoint --host-experts --nano-dual-cache --compact-head `
  --lookup-min 6 --context 24576 --nano-mx8 --half-caches --prefill-tokens 1024 `
  --span-tokens 8192 --reuse-prefix --max-tokens 2048 --effort high `
  --chat-jsonl $requests --placement $routes --ram-embedding --local-slots 1385 `
  --decode-mode 238227 --chain-threshold 0.65 --mtp-window 4 --overlap-nano `
  --mtp-check --draft-vocab $vocabulary
```

The optional RAM embedding adds about 1.5 GiB of host storage during load.
The AVX2 window reduction preserves expert order with FP64 accumulators.
Its outputs matched the serial implementation byte for byte with one
and eleven workers. The spin setting is process-local and can increase
CPU usage. No production settings changed.

Repeat the mode and threshold pair in the order below to compare the
same saved prefixes. This is a fixed-order sweep, one sample per cell.
Every row has the same CPU settings and RAM embedding. All twelve
generations matched the serial target for their respective prompts.

| Threshold | Ledger | Rollback | Snapshots | Total tok/s |
|---|---:|---:|---:|---:|
| 0 | 100.15 | 91.43 | 92.65 | 94.59 |
| 0.25 | 101.80 | 95.48 | 95.74 | 97.59 |
| 0.45 | 105.16 | 99.11 | 99.36 | 101.14 |
| 0.65 | 108.35 | 100.40 | 101.11 | 103.16 |

The best row produced 6144 tokens in 59.5553 seconds. On the first
turn it used 945 verification windows instead of 901, but reduced
CPU expert work from 69.59 to 54.52 routes per window. Verification
fell from 18.10 to 17.14 seconds and drafting from 2.15 to 1.57 seconds.
The initial prefill of 11866 tokens ran at 830.45 tok/s.

The [Basalt reference](mistral5-nano-formats.md) measured 101.45 tok/s
and 101.28 on its recorded repeat. Treat these as comparable throughput
on this task. The engines use different weight representations and
token accounting. Greedy equality is checked against the same LI MXFP8
target and fixed expert placement. It does not establish accuracy against
BF16, identical output to Basalt, or task success. This replay reuses
recorded history and fixed expert slots. It does not measure live expert
promotion or performance at 1M context.

### Fresh-process confirmation

Run just the 0.65 command above. Exit 0. Load took 90.87 s and the
first prefill processed 11866 tokens in 14.3269 s (828.23 tok/s).
The next two turns reused 11866 and 12399 prompt tokens respectively.

| Turn | New prompt tokens | Serial tok/s | Adaptive tok/s | Verified IDs |
|---|---:|---:|---:|---:|
| Ledger | 11866 | 41.09 | 108.16 | 2048 |
| Rollback | 533 | 41.08 | 101.37 | 2048 |
| Snapshots | 536 | 41.21 | 100.96 | 2048 |

Total decode was 6144 tokens in 59.4242 seconds, **103.39 tok/s**.
Only generated tokens count. Model load, prefill and serial checks
are outside decode timing. The three window counts (945, 1021, 1039)
and accepted proposal counts (1102, 1026, 1007) matched the sweep.

### 1,048,576 configured rows on two devices

On the same replay, setting `--context 1048576` and dropping the local slot
limit failed at cudaMalloc with the dense-on-5080 configuration. After
loading dense weights the 5080 reported 8.09 GiB free. The eight FP16
attention caches alone require 10 GiB (256 + 256 + 128 half values per
row per block).

For the successful run use the fresh-process command above with
`--context 1048576`, replace `--nano-dual-cache` with `--split 26`, omit
`--local-slots 1385` and use `--decode-mode 659`. Keep the compact head,
RAM embedding, adaptive threshold 0.65 and serial checks. Load took
155.72 s. Expert residency was 15.28 GiB on devices and 31.97 GiB on CPU.
First-turn CPU routes per window rose from 54.52 to 224.86. Both the
placement and execution mode changed, so the difference cannot be
attributed solely to the context setting.

| Turn | Prompt tokens | Fresh tokens | Prefill tok/s | Adaptive tok/s | Serial tok/s |
|---|---:|---:|---:|---:|---:|
| Ledger | 11867 | 11866 | 862.41 | 57.25 | 39.33 |
| Rollback | 12400 | 533 | 281.98 | 55.15 | 39.25 |
| Snapshots | 12936 | 536 | 284.18 | 54.48 | 38.90 |

Exit 0. All 6144 IDs matched serial with this placement. Decode took
110.5039 s (55.60 tok/s). This tests allocation of the 1M window and
decode with about 12k prompt tokens, not a fully populated 1M history.

### INT8 KV cache at 1,048,576 configured rows

The opt-in `--int8-caches` format stores each Nano key, value and index
key with a separate FP32 scale (maximum absolute value divided by 127)
and signed bytes. A zero row has scale and codes zero. The eight blocks
use 5.09375 GiB for these caches. The MTP predictor retains its own
history. Quantizing the target cache can change greedy IDs relative to FP16.
Independent host checks cover reconstruction, index scores and attention.
The AVX2, dense, grouped and mini program regression checks passed.

Start with the 24k fresh-process command. Set context to 1048576,
use `--int8-caches` instead of `--half-caches`, drop the local slot limit,
set prefill to 256 and span to 4096. This restores the 5080 dense and
PRO expert topology, mode 238227. It changes several variables compared
to the split FP16 run. Resident experts occupied 21.48 GiB on GPU and
25.77 GiB on host. Model load took 95.24 s.

| Turn | Fresh tokens | Prefill tok/s | Adaptive tok/s | Serial tok/s |
|---|---:|---:|---:|---:|
| Ledger | 11866 | 567.48 | 82.29 | 33.92 |
| Rollback | 533 | 262.21 | 80.09 | 34.40 |
| Snapshots | 536 | 267.76 | 82.70 | 33.63 |

Exit 0. 6144 IDs matched the serial INT8 target. Aggregate decode was
81.68 tok/s in 75.2229 s. First prefill was slower than split FP16
(862.41 tok/s). This is the short replay with a large allocation.

## Borrowing unwritten INT8 rows for Nano experts

With the INT8 command above, add `--kv-experts 1536` and set
`--chain-threshold 0.9`. This is opt-in. The model still owns its entire
1,048,576-row allocation. Only the unused ends of the append-only key,
value and index buffers may store replicas. Slot boundaries are aligned
to 256 bytes. The most popular experts get the slots that can survive
the most rows. Every replica keeps its original packed weights in RAM.

The alternatives considered were fixed FP16, fixed INT8, a smaller
advertised window, a paged allocator, and lending contiguous tails.
FP16 and INT8 alone leave too little room for experts at startup.
A smaller window changes the request contract. Paging would require
different kernel addressing and more rollback state. Lending keeps
existing addresses and attention kernels, but commits extra RAM for
backups and can slow down as the context grows.

Before a write, reserve through the last possible row including draft
tokens. Fence both streams before withdrawing a slot. The high-water
mark never retreats, even on reset or rejected drafts. There is no
refill after a shorter request. During decode a retired replica stages
from host into a transient frame on the same GPU in the same route
order. Prefill has its own execution policy. The verification runner
reserves the complete timed turn before comparing against serial.

An early sweep at thresholds 0.65, 0.8 and 0.9 reached 99.55, 103.84
and 104.57 tok/s. These runs did not qualify. Reassigning retired
experts to CPU changed the anchor logits at the forced half-window
boundary (relative L2 0.001813). A first staging attempt missed the
backup index initialization and reproduced the failure with 66 CPU
routes instead of 50. The regression check now requires identical
logits and CPU route counts after restoring the same saved prefix.

### Validated three-turn replay

| Turn | Fresh tokens | Prefill tok/s | Adaptive tok/s | Serial tok/s |
|---|---:|---:|---:|---:|
| Ledger | 11866 | 602.70 | 107.06 | 38.57 |
| Rollback | 533 | 300.33 | 105.82 | 38.25 |
| Snapshots | 536 | 310.19 | 100.04 | 38.16 |

Exit 0. All 6144 greedy IDs matched the same serial INT8 target. Adaptive
decode took 58.9549 seconds, or 104.22 tok/s. GPU expert residency was
26.5452 GiB and host storage was 25.7674 GiB. Load took 228.48 seconds.
The single replay is above the 101.28 tok/s Basalt reference, with different
weights and runtime settings. The margin is too small to claim a repeatable
win. No cross-precision quality equivalence was established.

After timing, reserving 0 additional rows, then through 524288 and 1048576,
left 8022, 7278 and 6518 total slots. The anchor required 1, 17 and 35
temporary uploads respectively, 49 CPU routes each time, identical logits
and zero relative L2 error. This exercises memory ownership at full capacity.
Only about 13k prompt tokens were actually processed per turn including
the reused prefix. The standalone 1M attention check used synthetic rows.
Throughput at a filled 1M window is unknown.
