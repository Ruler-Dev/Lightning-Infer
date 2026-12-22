#pragma once

#include "models/deepseek_v41/model.h"
#include "models/deepseek_v41/expert_residency.h"
#include "models/deepseek_v41/cpu_miss_policy.h"
#include "infernix/types.h"

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace infernix::models::deepseek_v41 {

struct LayerTrace {
    std::uint32_t position, segment, layer;
    std::span<const float> residual;
};

struct SublayerTrace {
    std::uint32_t position, layer;
    bool attention;
    std::span<const float> before, input, output, pre, post, comb, after;
    std::span<const std::int32_t> routes;
    std::span<const float> route_weights;
};

inline constexpr std::uint32_t dspark_tap_history = 129;

struct DSparkTap {
    std::uint32_t position = 0;
    std::array<std::vector<float>, 3> means;
};

struct DSparkTargetTaps {
    std::uint32_t begin = 0, tokens = 0;
    std::vector<float> values;
};

// Exact execution-schedule switches (WP3). Each one changes only when the host waits and where an
// expert is computed, never which experts are routed or how any value is computed: every expert
// output is produced by the same kernels/canonical CPU code from the same bytes, and the routed sum
// is accumulated in the same route order. All default to the previous behaviour and may be changed
// between calls with Program::set_toggles (in-process A/B gates).
// Fusions of ProgramToggles::fast_layer (bits of ProgramToggles::fast_layer_mask).
enum class FastLayerBit : std::uint32_t {
    hc_pre         = 1U << 0, // HC coefficients + sinkhorn + sublayer input norm, one launch
    grouped_qkv    = 1U << 1, // query_a + kv in one grouped GEMV v2 launch
    qkv_norm       = 1U << 2, // query/kv norms + kv rope + E4M3 round + window write
    rope_fp32      = 1U << 3, // query / indexer-query rotary from FP32 (no cast launch)
    sparse_mqa     = 1U << 4, // FP32 partitioned attention + output rope/round epilogue
    projection_f32 = 1U << 5, // FP32-weight projections (HC fn, router, indexer, compressor)
    combine        = 1U << 6, // routed combine + HC post in one launch
    engram_gemv    = 1U << 7, // Engram projection on GEMV v2
};

// Expert-major prefill MoE tunables (ProgramToggles::prefill_expert_major); environment keys
// INFERNIX_DEEPSEEK_PREFILL_EM_*. Rates only steer the placement (prefill_expert_major.h); they
// never change a value. Per-device arrays are indexed by segment; 0 = default.
struct PrefillExpertMajorOptions {
    static constexpr std::size_t max_devices = 8;
    // CPU lane: host experts may run on the CPU (canonical_expert_avx2 with the decode CPU
    // kernel and workers). _CPU (default 1).
    bool cpu = true;
    // Generation only. Zero keeps the Engine chunk. Native VRAM planning still subdivides.
    std::uint32_t span = 0;
    // CPU expert seconds per job row; 0: 0.28 ms x 11 / workers (ggml, 5900X, measured
    // 2026-12-16: linear in the rows from T = 1). _CPU_ROW_US.
    double cpu_row_seconds = 0;
    // A GPU with a faster host link than the layer's owner computes host experts of that layer
    // (input and FP32 result rows cross the owner's link). _REMOTE (default 1).
    bool remote = true;
    // Remote row buffer of such a GPU, in rows per chunk column (of top_k): bounds the rows it
    // computes for one layer of another segment. _REMOTE_ROWS (0..top_k, default 3).
    std::uint32_t remote_rows_per_column = 3;
    // Grouped kernel seconds per job row; 0: 5 us (GeForce) / 10 us (PRO), plus a fixed 10 / 15 us
    // per expert (tile 4, measured 2026-12-16 on the RTX 5080 / RTX PRO 4000). _GPU_ROW_US[_n].
    std::array<double, max_devices> gpu_row_seconds{};
    // Host -> device bytes/s; 0: CPU_MISS PCIE_BYTES_PER_SECOND[_n], else 3.1e9 (PRO) / 25e9.
    // _LINK_GBPS[_n].
    std::array<double, max_devices> link_bytes_per_second{};
    // Staging ring per uploading GPU (two halves; batches of uploaded experts). _STAGING_MIB.
    std::uint64_t staging_bytes = 256ULL << 20;
    // Rows of one expert per CTA (4 | 8) and down-kernel output rows per half-warp (1 | 2 | 4).
    // _TILE, _DOWN_ROWS.
    int tile_tokens = 4; // 8 measured 1.5-2x slower (register pressure)
    int down_rows   = 1;
    // GPU expert kernel: -1 auto (grouped ds4 kernels when INFERNIX_DEEPSEEK_DS4_EXPERTS=1, else
    // the exact ExpertBlock path), 0 exact, 1 grouped. _KERNEL = auto | exact | ds4.
    int gpu_kernel = -1;
    // Shared expert through the grouped kernel too (grouped kernel only). _SHARED (default 1).
    bool shared_grouped = true;
    // One deepseek_prefill_em line per chunk (also with INFERNIX_DEEPSEEK_PROFILE). _PROFILE.
    bool profile = true;
};

struct ProgramToggles {
    // timed() scopes record CUDA event pairs that are read once per step/prefill instead of
    // synchronizing the device twice per scope (INFERNIX_DEEPSEEK_EVENT_PROFILE).
    bool event_profile = false;
    // Per-step attribution line (wall vs traced scopes) when profiling
    // (INFERNIX_DEEPSEEK_STEP_PROFILE; also printed whenever event_profile is on).
    bool step_profile = false;
    // record_layer keeps the first non-finite layer index on the device and reads it once per
    // step/prefill segment instead of one sync plus residual download per layer
    // (INFERNIX_DEEPSEEK_DEVICE_FINITE_CHECK). Layer traces keep the synchronous path.
    bool device_finite_check = false;
    // Routing ids are copied asynchronously into pinned memory; the host waits for that copy only,
    // so the shared expert keeps running (INFERNIX_DEEPSEEK_ASYNC_ROUTING).
    bool async_routing = false;
    // CPU lane: one pinned download of the layer input per layer for all CPU experts, outputs packed
    // into pinned memory and returned with one asynchronous upload, no device synchronization per
    // expert; routed contributions are combined after all routes in route order
    // (INFERNIX_DEEPSEEK_CPU_LANE_IO).
    bool cpu_lane_io = false;
    // CPU lane overlap: the first CPU expert of a layer runs on a helper thread while the host
    // launches the layer's VRAM-resident experts (implies cpu_lane_io;
    // INFERNIX_DEEPSEEK_CPU_LANE_OVERLAP).
    bool cpu_lane_overlap = false;
    // Layer-walk prefill computes the owner segment's shared expert and its VRAM-resident routed
    // experts on the owner device; only the other experts and activations cross the link. Used
    // for a chunk only when the owner's extra routed slots do not shrink that chunk
    // (INFERNIX_DEEPSEEK_PREFILL_LOCAL_MOE).
    bool prefill_local_moe = false;
    bool verify_cpu_experts = true;
    // Verification MoE: with verify_cpu_experts, every non-VRAM expert of a layer runs on the
    // CPU lane (grouped columns) while this thread launches the shared expert and the VRAM
    // experts; outputs and combine order unchanged (INFERNIX_DEEPSEEK_DSPARK_VERIFY_OVERLAP,
    // default: the value of INFERNIX_DEEPSEEK_DSPARK_BATCHED).
    bool verify_cpu_overlap = false;
    bool cpu_batch_reuse = false;
    bool attention_batch_fp64 = false;
    // Lean decode (Program::step only; INFERNIX_DEEPSEEK_LEAN_DECODE). Implies async_routing,
    // cpu_lane_io and the device finite guard for the step, and further:
    //   - expert loads release the previous VRAM lease without a device synchronization
    //     (ExpertResidency::load(..., true)); every later frame write is stream-ordered;
    //   - every CPU expert of a layer runs on the lane while this thread launches all GPU routes
    //     (VRAM hits first) and the borrowed batch; contributions are still added in route order;
    //   - Engram rows of all the segment's Engram layers are read once per token at its start and
    //     uploaded with one asynchronous copy (no per-layer synchronization);
    //   - the CPU-output reuse wait, the finite guard words and the logits readback become event
    //     waits (the logits through pinned memory); the sender of a segment handoff is flushed.
    bool lean_decode = false;
    // Sync-lean decode (with lean_decode; INFERNIX_DEEPSEEK_SYNC_LEAN). The host no longer waits
    // for the CPU lane of a layer: a device-side gate (lane_gate.h) holds the upload of the CPU
    // outputs and the combine until the lane publishes them, and the host goes on enqueueing the
    // next layer; it joins the lane after the next routing readback (or at the segment end). Used
    // only when no residency work can touch a released host frame meanwhile (CPU_MISS=host with
    // CPU_HOST_UPLOAD_ADVANTAGE=0, no expert prefetch, no miss staging, no background
    // promotions, no trace/audit); otherwise the lean schedule runs unchanged. Same kernels, same
    // bytes, same route-order combine: outputs are bitwise those of lean_decode.
    bool sync_lean = false;
    // Lane prefetch (with sync_lean; INFERNIX_DEEPSEEK_LANE_PREFETCH). Layer L+1's routes are
    // predicted on the device from layer L's post-attention residual (the miss-lookahead router)
    // and, once the CPU lane has published layer L, its workers read the predicted host-tier
    // experts of L+1 row-partition by row-partition (the compute's item split, claimed per L3
    // domain) while the device runs layer L+1's attention. Reads only: outputs unchanged.
    bool lane_prefetch = false;
    // Decode-shaped DSpark verification (Program::verify_columns only;
    // INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN). The C <= 6 columns of a verification pass run the
    // lean decode step generalized to C consecutive positions instead of the prefill-shaped
    // path: per layer one batched attention (projections for all columns, one causal
    // sparse_mqa_prefill call; FP32 or partitioned FP64 attention, otherwise the per-column
    // decode attention), one routing readback of all C x top_k ids, every routed expert of the
    // union computed once for the columns that selected it (VRAM experts on this segment's GPU,
    // the worker's VRAM experts on the worker as in decode, every other expert on the CPU lane
    // concurrently, behind the sync-lean lane gate when sync_lean applies), the shared expert
    // once for all columns, Engram rows of all columns staged once per pass, one logits readback.
    // Placement follows the decode step (CPU_MISS=host: no uploads); kernels are the decode
    // kernels or their T-independent batched forms, so outputs equal C decode steps (except with
    // INFERNIX_DEEPSEEK_DS4_EXPERTS=1, whose multi-column kernels quantize activations).
    bool verify_lean = false;
    // INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN_COLUMN_ATTENTION=1: verify_lean keeps the per-column
    // decode attention (A/B check of the batched attention; the rest of the pass unchanged).
    bool verify_lean_column_attention = false;
    // INFERNIX_DEEPSEEK_FAST_LAYER=1: decode (T=1) attention/HC kernels of decode_layer_fast.h,
    // bitwise identical to the reference path: HC coefficients + sinkhorn + the sublayer input
    // norm in one launch per site, FP32 HC/router/indexer/compressor projections on a faster
    // exact kernel, grouped query_a+kv GEMV v2 (with GEMV v2 on), query/kv norms + kv rope +
    // E4M3 round + window write in one launch, FP32-input rotary (no cast launch), the FP32
    // sparse attention (ATTENTION_FP32=1) as a partition-major kernel with the output rope +
    // E4M3 round epilogue, the routed combine + HC post in one launch, Engram on GEMV v2.
    bool fast_layer = false;
    // INFERNIX_DEEPSEEK_FAST_LAYER_MASK (decimal or 0x hex, default all): the fusions of
    // fast_layer that are used, one FastLayerBit each (bisection of the fast layer).
    std::uint32_t fast_layer_mask = 0xFFFFFFFFu;
    // INFERNIX_DEEPSEEK_FAST_LAYER_CHECK=1 (debug, synchronizes): every fast sparse_mqa (0x10)
    // is shadowed by the reference (sparse_mqa + output rope/round into separate buffers) and
    // compared bitwise; mismatches are logged (`fast_layer_check` lines) and the first one's
    // inputs are written to INFERNIX_DEEPSEEK_FAST_LAYER_CHECK_DUMP (a directory), if set.
    bool fast_layer_check = false;
    // INFERNIX_DEEPSEEK_PREFILL_ATTENTION_BATCHED=1 (default 0): prefill attention (not the
    // verify_lean pass) with multi-column GGUF projections that decode each weight block once per
    // 16 or 32 columns (prefill::gguf_gemm, bitwise gguf::linear_dispatch) and the HC coefficients,
    // input norm and HC post of a tile in one launch each (bitwise the per-column launches).
    bool prefill_attention_batched = false;
    // INFERNIX_DEEPSEEK_PREFILL_ATTENTION_FAST=1 (default 0, needs PREFILL_ATTENTION_BATCHED):
    // prefill attention variants that change rounding (not token-exact with the decode step).
    bool prefill_attention_fast = false;
    // INFERNIX_DEEPSEEK_CPU_LAYER_BATCH=1 (default 0): the deferred CPU lane computes all CPU
    // experts of a layer in one canonical_experts_avx2 call (one team round: the shared input is
    // quantized once, no per-expert round start/barriers) instead of one call per expert. Each
    // expert's arithmetic is unchanged (bitwise the same outputs).
    bool cpu_layer_batch = false;
    // INFERNIX_DEEPSEEK_ATTENTION_GRAPH=1 (default 0): decode layers (not the Engram layers)
    // capture their HC pre + attention + FFN pre kernels each step and run them as one CUDA
    // graph (same kernels, same arguments: bitwise the same; no per-kernel launch gaps). With
    // the event profile the graph is booked as attention_ms (pre_ms then covers Engram layers).
    bool attention_graph = false;
    // INFERNIX_DEEPSEEK_INDEX_SCORE_INT=1 (default 0): the indexer's weighted ReLU scores sum each
    // head's BF16 products exactly in integer fixed point when the FP64 path is provably exact
    // (bitwise the same scores), FP64 otherwise (ops::set_weighted_relu_scores_exact_integer).
    bool index_score_int = false;
    // INFERNIX_DEEPSEEK_ROUTED_GROUPED=1 (default 0; needs GEMV v2): a decode layer's
    // VRAM-resident GPU routes run as one grouped gate+up launch, one SwiGLU over their columns
    // and one grouped down launch (GEMV v2 grouped results are bitwise the per-expert ones).
    bool routed_grouped = false;
    // INFERNIX_DEEPSEEK_PREFILL_COLUMNS_BATCHED=1 (default 0; needs PREFILL_ATTENTION_BATCHED):
    // prefill's per-column FFN front (HC ffn coefficients, FFN norm, router, top-k) and HC post
    // run over 128-column tiles, one launch per op (per-column independent kernels: bitwise).
    bool prefill_columns_batched = false;
    // INFERNIX_DEEPSEEK_HC_TAIL_PARALLEL=1 (default 0; FAST_LAYER hc_pre): the fused HC pre's
    // coefficient tail (softmax + Sinkhorn of the 4x4 comb) on 16 lanes instead of one thread,
    // each element with the same operations in the same order (bitwise the same).
    bool hc_tail_parallel = false;
    // INFERNIX_DEEPSEEK_HEAD_GEMV_V2=1 (default 0; needs GEMV_V2): the decode vocabulary head
    // projection (Q5_K, 129280 x 5120) on GEMV v2 instead of the generic GGUF linear kernel.
    bool head_gemv_v2 = false;
    // INFERNIX_DEEPSEEK_PREFILL_INDEXER_BATCHED=1 (default 0; needs PREFILL_ATTENTION_BATCHED):
    // the prefill indexer (query rope/round, weighted ReLU scores, candidate blocks, top-k) runs
    // per 32-column sub-tile after the tile's per-column compressor (bitwise per column).
    bool prefill_indexer_batched = false;
    // Use existing positions and frame fields in the batched compressor/indexer loop.
    bool prefill_direct_columns = false;
    // Pool complete groups and finish the compressed KV bank per prompt tile.
    bool prefill_compressor_batched = false;
    bool prefill_pair_mqa = false;
    bool prefill_mma_mqa = false; // opt-in BF16 tensor cores, changes accumulation order
    bool prefill_q5 = false;
    bool prefill_early_engram = false;
    bool prefill_early_upload = false;
    bool prefill_balance = false;
    bool prefill_skip_carry = false;
    bool prefill_prompt_skip = false; // truncate distant internal chunks after the last KV source
    // Use packed direct Engram rows in the batched prefill front only.
    bool prefill_engram_batched = false;
    // INFERNIX_DEEPSEEK_PREFILL_ATTENTION_TILED=1 (default 0; needs PREFILL_ATTENTION_BATCHED):
    // prefill attention runs front, sparse MQA and output per 128-column tile, so the chunk keeps
    // no query/output of all its columns (-128 KiB per column: larger chunks fit; bitwise).
    bool prefill_attention_tiled = false;
    // INFERNIX_DEEPSEEK_EXPERT_CPU_COST_RANK=0|1|2 (default 0, read at construction): the
    // initial tier fill (initialize_experts) ranks experts by routing count x their CPU cost
    // (1) or count x CPU cost / bytes (2) instead of count alone (rank_experts_by_cpu_cost,
    // expert_cpu_seconds). Placement only: every expert's arithmetic is unchanged, but which
    // experts run on the GPU vs the CPU changes, and those differ in rounding.
    std::uint32_t expert_cpu_cost_rank = 0;
    // Engram rows that miss the hot-row cache are read with unbuffered reads of exactly their 4 KiB
    // pages at queue depth (EngramDirectReader) instead of page faults on the file mapping; in
    // decode the reads of every Engram layer start at step start and each layer waits for its own
    // rows, in prefill every column's rows are gathered in one batch per layer when the prompt
    // pass starts (INFERNIX_DEEPSEEK_ENGRAM_DIRECT). Same bytes.
    bool engram_direct = false;
    // Speculative Engram reads for the next token (direct mode, lean decode): at the start of
    // layer `engram_spec_layer` of the last segment the output head runs once more on the hidden
    // state reached so far (early exit), the top `engram_spec_topk` tokens of it become
    // candidates for the next token, and the hot-cache misses among the candidates' rows of the
    // first Engram layer (every Engram layer with engram_spec_all) are read into the hot cache
    // while the step finishes. 0 disables (INFERNIX_DEEPSEEK_ENGRAM_SPEC_LAYER, _SPEC_TOPK,
    // _SPEC_ALL). The step's own rows and outputs are unchanged (the cache only holds file bytes).
    std::uint32_t engram_spec_layer = 0;
    std::uint32_t engram_spec_topk  = 3;
    bool engram_spec_all            = false;
    // Speculative reads in flight per Engram file (demand reads always go first and are never
    // queued behind more than this many speculative ones) (INFERNIX_DEEPSEEK_ENGRAM_SPEC_QD).
    std::uint32_t engram_spec_qd = 4;
    // At the end of a decode step the argmax of the final logits is taken as the next token: its
    // early prefetches are promoted to demand reads, the other candidates' are dropped, and its
    // remaining Engram rows are read at demand priority before the next step starts. Exact for
    // greedy decoding; with sampling a wrong guess costs reads only
    // (INFERNIX_DEEPSEEK_ENGRAM_SPEC_FINAL).
    bool engram_spec_final = false;
    // A demand Engram read still in flight after this many microseconds gets one duplicate read;
    // the first to complete delivers the rows (0: off) (INFERNIX_DEEPSEEK_ENGRAM_HEDGE_US).
    std::uint32_t engram_hedge_us = 0;
    // Direct decode: the next Engram layer's row gather + projection run in the device's
    // CPU-lane gate wait of the previous layer when its rows are complete by then; the Engram
    // layer only gates (bitwise; INFERNIX_DEEPSEEK_ENGRAM_PROJECT_EARLY).
    bool engram_project_early = false;
    // Speculation's early-exit head (final norm + output head, ~1.4 ms on the device) is
    // enqueued at the first CPU-lane gate of a layer >= engram_spec_layer, where the device
    // waits anyway, instead of at the start of engram_spec_layer. Changes only the guesses
    // (INFERNIX_DEEPSEEK_ENGRAM_SPEC_GATE).
    bool engram_spec_gate = false;
    // Prompt-adaptive expert placement (Program::replace_experts, called by the engine after a
    // turn's prefill). The VRAM tiers are re-ranked by alpha% of this turn's prefill route
    // shares + (100 - alpha)% of the initial (frozen) profile's shares, and same-size swaps move
    // the newly wanted RAM experts into VRAM (at most max_mib per turn), but only when the
    // predicted saving pays for the copies: (routes/token before - cross-validated routes/token
    // after) * transfer% * route_us * max_tokens > 2 * bytes / gbps. Placement only (CPU vs GPU
    // rounding may change the tokens; the decision uses counts and constants only, so runs are
    // reproducible). 0 = off (INFERNIX_DEEPSEEK_EXPERT_REPLACE_AFTER_PREFILL, _MAX_MIB,
    // _ROUTE_US, _GBPS, _TRANSFER_PCT, _MIN_TOKENS).
    std::uint32_t expert_replace_alpha        = 0;
    std::uint32_t expert_replace_max_mib      = 8192;
    std::uint32_t expert_replace_route_us     = 300;
    std::uint32_t expert_replace_gbps         = 10;
    std::uint32_t expert_replace_transfer_pct = 50;
    std::uint32_t expert_replace_min_tokens   = 16;
    // Expert-major prefill MoE (Program::prefill without verification logits;
    // INFERNIX_DEEPSEEK_PREFILL_EXPERT_MAJOR, default 0). Per layer of a chunk: every routed
    // expert of the union is computed once over all its columns; a VRAM expert on the GPU that
    // holds it (never moved, never peer-copied), every other expert either uploaded once from its
    // RAM frame into a staging ring of a GPU (the owner's or a faster-link GPU's) or computed on
    // the CPU from its RAM frame, by a deterministic cost model (prefill_expert_major.h); nothing
    // is promoted, demoted or read from the source unless no tier holds it. GPU experts use the
    // grouped ds4 kernels (each row equal to the decode ds4 kernel's) or the exact ExpertBlock
    // path; the combine keeps the route order. See PrefillExpertMajorOptions.
    bool prefill_expert_major = false;
    PrefillExpertMajorOptions prefill_em;

    void validate_attention_batch_fp64(bool prefill_batch, bool fp64_partitioned,
                                       bool fp32) const {
        if (attention_batch_fp64 && (!prefill_batch || !fp64_partitioned || fp32)) {
            throw std::invalid_argument(
                "DeepSeek ATTENTION_BATCH_FP64 requires ATTENTION_PREFILL_BATCH=1, "
                "ATTENTION_FP64_PARTITIONED=1 and ATTENTION_FP32=0");
        }
    }
};

struct ProgramOptions {
    ProgramToggles toggles;
    ExpertCacheOptions experts;
    CpuMissOptions cpu_miss;
    std::vector<CpuMissOptions> segment_cpu_miss;
    std::optional<std::uint64_t> engram_hot_bytes;
    // Reads in flight per Engram source file in direct mode (INFERNIX_DEEPSEEK_ENGRAM_QD).
    std::uint32_t engram_queue_depth = 64;
    // Engram hot-row cache state file: loaded at construction when it exists (checked against
    // the tables), written when the Program is destroyed (INFERNIX_DEEPSEEK_ENGRAM_STATE_FILE).
    std::string engram_state_file;
    // Per-read Engram trace CSV (EngramDirectReader::trace_open), off when empty
    // (INFERNIX_DEEPSEEK_ENGRAM_TRACE=<file>).
    std::string engram_trace_file;
    std::uint64_t host_runtime_bytes     = 3ULL << 30;
    std::uint64_t prefill_scratch_bytes  = 0;
    std::uint64_t prefill_headroom_bytes = 1ULL << 30;
    bool profile                         = false;
    bool profile_attention_ops           = false;
    bool fast_experts                    = false;
    bool fast_dense                      = false;
    std::uint32_t gemv_v2_mode           = 0;
    bool attention_fp64_partitioned      = false;
    bool attention_fp32                  = false;
    bool attention_prefill_batch         = false;
    bool dspark_taps                     = false;
    bool reuse_promotions                = false;
    bool layer_walk_prefill              = false;
    int prefill_moe_device               = -1;
    bool check_layer_finite              = true;
    bool reuse_borrowed_decode           = true;
    bool batch_borrowed_decode           = false;
    std::vector<ExpertCacheOptions> segment_experts;
};

struct AttentionOpTiming {
    std::string label;
    std::uint64_t calls = 0;
    double seconds = 0;
};

struct ProgramStats {
    std::vector<AttentionOpTiming> attention_ops;
    ExpertCacheStats experts;
    // Experts lent the unwritten tails of the compressed KV banks (per segment; all zero when
    // ExpertCacheOptions::kv_tail_experts is off).
    KvTailStats kv_tails{};
    std::uint64_t engram_hot_bytes = 0, engram_hits = 0, engram_misses = 0, engram_mapped_bytes = 0;
    // Direct Engram reads (ProgramToggles::engram_direct): rows read unbuffered, distinct 4 KiB
    // pages and device reads issued (after coalescing), largest / summed queue depth at issue,
    // gathers and how many blocked their consumer, seconds blocked and batch latency seconds.
    std::uint64_t engram_direct_rows = 0, engram_direct_pages = 0, engram_direct_reads = 0;
    std::uint64_t engram_direct_max_depth = 0, engram_direct_depth_sum = 0;
    std::uint64_t engram_direct_gathers = 0, engram_direct_blocked = 0;
    double engram_direct_wait_seconds = 0, engram_direct_batch_seconds = 0;
    // Speculative next-token Engram reads (ProgramToggles::engram_spec_layer): decode steps with
    // candidates issued, steps whose token was a candidate (hit) / was not (miss), steps whose
    // early head was not ready before the step ended (late), rows read speculatively and rows of
    // them that entered the hot cache, seconds waiting for a hit's reads at step start; hot rows
    // loaded from the state file.
    std::uint64_t engram_spec_steps = 0, engram_spec_hits = 0, engram_spec_misses = 0;
    std::uint64_t engram_spec_late = 0, engram_spec_rows = 0, engram_spec_inserted = 0;
    double engram_spec_wait_seconds = 0;
    std::uint64_t engram_loaded_rows = 0;
    // Final-logits reads (engram_spec_final): steps issued / steps whose token was the argmax;
    // prefetches dropped unfinished; deferred rows served by a promoted prefetch (not read
    // twice); speculative reads cancelled in flight; largest speculative depth in flight.
    std::uint64_t engram_spec_final_steps = 0, engram_spec_final_hits = 0;
    std::uint64_t engram_spec_dropped = 0, engram_spec_used = 0, engram_spec_cancelled = 0;
    std::uint64_t engram_spec_max_depth = 0;
    // Hedged duplicate reads issued / duplicates that completed first.
    std::uint64_t engram_hedged_reads = 0, engram_hedge_wins = 0;
    // Engram layers projected early (engram_project_early).
    std::uint64_t engram_early_projections = 0;
    // Direct reader: seconds inside ReadFile (issue; largest single issue) and issue ->
    // completion summed over reads (read_ms / reads = mean device latency).
    double engram_direct_issue_seconds = 0, engram_direct_max_issue_seconds = 0;
    double engram_direct_read_seconds = 0;
    double attention_seconds = 0, shared_expert_seconds = 0, routed_compute_seconds = 0;
    double trace_seconds = 0, handoff_seconds = 0;
    std::uint64_t handoff_bytes = 0;
    std::uint64_t handoff_calls = 0;
    double handoff_boundary_seconds = 0, handoff_borrowed_seconds = 0, handoff_kv_seconds = 0;
    std::uint64_t handoff_boundary_bytes = 0, handoff_borrowed_bytes = 0, handoff_kv_bytes = 0;
    std::uint64_t handoff_boundary_calls = 0, handoff_borrowed_calls = 0, handoff_kv_calls = 0;
    std::uint64_t cpu_misses = 0, cpu_budget_misses = 0, cpu_calibrations = 0;
    std::uint64_t cpu_reuse_promotions = 0;
    std::uint64_t cpu_transfer_bytes = 0, gpu_expert_choices = 0, borrowed_decode_hits = 0;
    double cpu_miss_seconds = 0, cpu_transfer_seconds = 0;
    double predicted_cpu_seconds = 0, predicted_upload_seconds = 0;
    double observed_cpu_load = 0, calibrated_cpu_gflops = 0;
    std::uint64_t prefill_chunks = 0, maximum_prefill_chunk = 0;
    // Attribution (WP3). steps/step_wall_seconds: Program::step calls and their host wall time;
    // span_seconds: per segment, the device-stream span of its layers per step (event profile) or
    // the host time of its layer loop otherwise; host_syncs: blocking host waits issued by the
    // Program itself (device/event synchronizations and blocking copies; residency-internal waits
    // are not included); expert_loads: residency loads (each currently settles the device once);
    // cpu_lane_wait_seconds: host time spent waiting for the overlapped CPU expert after the GPU
    // work of its layer had been launched.
    std::uint64_t steps = 0, host_syncs = 0, expert_loads = 0;
    double step_wall_seconds = 0, span_seconds = 0, cpu_lane_wait_seconds = 0;
    std::uint64_t cpu_lane_overlaps = 0;
    // Route lookahead (ExpertCacheOptions::miss_prefetch): predicted routes scored against the
    // real routing of their layer, and how many of them it selected (precision = hits / routes).
    std::uint64_t route_predictions = 0, route_prediction_hits = 0;
    // Decode-shaped verification (ProgramToggles::verify_lean), per segment: passes, columns,
    // host wall of the segment's part of a pass, and its split (event or host scopes as the
    // other profile counters): attention, shared expert, GPU routed experts (own device),
    // borrowed experts (worker, enqueue span), CPU lane compute (sum of the lane's expert
    // times), host waits for the lane, for the routing readback and for the logits. Union:
    // distinct routed experts per layer summed over layers (cpu / gpu / remote split), and
    // routed jobs (column, expert) summed over layers.
    std::uint64_t verify_passes = 0, verify_columns = 0, verify_layers = 0;
    std::uint64_t verify_union = 0, verify_union_cpu = 0, verify_union_gpu = 0;
    std::uint64_t verify_union_remote = 0, verify_jobs = 0;
    double verify_wall_seconds = 0, verify_attention_seconds = 0, verify_shared_seconds = 0;
    double verify_gpu_seconds = 0, verify_remote_seconds = 0, verify_cpu_seconds = 0;
    double verify_lane_wait_seconds = 0, verify_route_wait_seconds = 0;
    double verify_logits_seconds = 0;
};

class ProgramStateCapacityError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class ProgramState {
public:
    ProgramState() = default;
    std::uint32_t position() const noexcept;
    std::uint64_t bytes() const noexcept;

    explicit operator bool() const noexcept { return bool(impl_); }
private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;

    explicit ProgramState(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
    friend class Program;
};

class ProgramRollbackState {
public:
    ProgramRollbackState() = default;
    std::uint32_t position() const noexcept;
    std::uint64_t bytes() const noexcept;

    explicit operator bool() const noexcept;
private:
    struct Impl;
    std::shared_ptr<Impl> impl_;

    explicit ProgramRollbackState(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
    friend class Program;
};

class Program {
public:
    using Trace = std::function<void(const LayerTrace&)>;
    using Audit = std::function<void(const SublayerTrace&)>;
    Program(const Model& model, DeviceContext& device, std::uint32_t context, Trace trace = {},
            Audit audit = {}, ProgramOptions options = {});
    Program(const Model& model, std::span<DeviceContext* const> devices, std::uint32_t context,
            Trace trace = {}, Audit audit = {}, ProgramOptions options = {});
    ~Program();
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;
    void reset();
    std::uint32_t attention_profile() const noexcept;
    void set_attention_fp32(bool enabled);
    void set_attention_prefill_batch(bool enabled);
    void enable_dspark_taps(bool enabled);
    DSparkTargetTaps dspark_taps() const;
    ProgramState save_state() const;
    void restore_state(const ProgramState& state);
    ProgramRollbackState save_rollback_state() const;
    void restore_rollback_state(const ProgramRollbackState& state);
    std::vector<float> current_logits();
    std::vector<float> step(std::int32_t token);
    std::uint32_t generation_prefill_span(std::uint32_t chunk) const noexcept;
    std::vector<float> prefill(std::span<const std::int32_t> tokens);
    std::vector<std::vector<float>> verify_batch(std::span<const std::int32_t> drafts);
    // Batched DSpark verification with truncation (verification_undo.h): feeds 1..6 columns
    // (the round's unfed anchor, then its drafts) through the verification pass, returns one
    // logit row per column and records what retain_verified needs. Any other state change
    // discards the record.
    std::vector<std::vector<float>> verify_columns(std::span<const std::int32_t> tokens);
    // Keeps the first `keep` (1..n) columns of the last verify_columns pass, as if only those
    // tokens had been fed: no replay. Rollback states saved after the kept prefix are invalid.
    void retain_verified(std::uint32_t keep);
    std::uint32_t position() const noexcept;
    std::uint64_t expert_read_bytes() const noexcept;
    MemorySummary memory_summary() const;
    void reset_memory_peaks() noexcept;
    ProgramStats stats() const;
    std::vector<ProgramStats> segment_stats() const;
    std::vector<ExpertTierUsage> expert_tiers() const;
    ExpertClassCache::SavedState expert_state() const;
    // Routes of every token by phase (0 prefill, 1 decode / verification) since construction:
    // per key (layer * experts + expert) the number of tokens that routed to it, merged over the
    // segments like expert_state(); ranked by count (INFERNIX_DEEPSEEK_ROUTE_COUNTS).
    ExpertClassCache::SavedState route_counts(int phase) const;
    ExpertClassCache::SavedState profile_expert_routes(std::span<const std::int32_t> tokens);
    std::uint32_t initialize_experts(const ExpertClassCache::SavedState& profile = {},
                                     bool preserve_live_counts = false);
    // Prompt-adaptive placement (ProgramToggles::expert_replace_alpha); call between a turn's
    // prefill and its decode. Uses the prefill routes since the previous call.
    struct ExpertReplaceReport {
        bool enabled = false, applied = false;
        const char* reason = "off";
        double prompt_tokens = 0;
        double before = 0, cv_after = 0, target_after = 0; // CPU routes/token
        double saving_ms_per_token = 0, copy_ms_estimate = 0;
        std::uint32_t wanted = 0, moved = 0, failed = 0;
        std::uint64_t bytes = 0;
        double seconds = 0;
    };
    ExpertReplaceReport replace_experts(std::uint32_t max_tokens);
    std::uint32_t warm_start_experts(const ExpertClassCache::SavedState& state,
                                     std::uint32_t count_cap, std::uint32_t max_keys);
    // ---- WP5 runtime option reload (between requests only) --------------------------------
    // Applies the runtime-switchable fields of `requested` (profile, fast_experts, fast_dense,
    // reuse_promotions, check_layer_finite, batch_borrowed_decode, cpu_miss/segment_cpu_miss,
    // toggles via set_toggles, the CPU library's default fused/tile kernel) to the program and
    // every segment, and rebuilds each segment's CPU miss policy from its cost options so
    // calibration restarts from the same state. Every other field is construction-only and
    // ignored (callers reject such changes, see runtime::deepseek_v41_runtime_switchable).
    // Validates before mutating; throws on error.
    void update_runtime_options(const ProgramOptions& requested);
    // ---- end WP5 runtime option reload ----------------------------------------------------
    // ---- WP3 exact schedule switches (between calls only; next step/prefill uses them) -----
    void set_toggles(const ProgramToggles& toggles);
    ProgramToggles toggles() const noexcept;
    // ---- end WP3 ------------------------------------------------------------------------------

private:
    std::vector<float> prefill_impl(std::span<const std::int32_t> tokens,
                                   std::vector<std::vector<float>>* all_logits);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::deepseek_v41
