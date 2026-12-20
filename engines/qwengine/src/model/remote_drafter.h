#pragma once

// DFlash2 drafter on a second CUDA device (--drafter-device, default off).
//
// The target model stays on its own device and keeps one CUDA graph per verify width. A CUDA graph
// cannot span devices, so the drafter half of the round becomes a second graph here:
//
//   target device                         host                         drafter device
//   verify graph (T rows) ... D2H taps -> pinned taps [T][10240] ----> H2D taps (licensed rows)
//   licensed tokens / count / anchor ---> control {anchor,pos0,count,seq} -> context K/V rings
//                                                                          5-layer draft block
//   next verify graph <------------------ 7 drafts (+ distributions) <---- selector walk
//
// What crosses per round: licensed_count x 20,480 B of target hidden taps (5 taps x 2048 BF16; at
// most 8 rows = 160 KiB) one way, 7 draft ids (and, when sampling, 16 x 144 B of proposal
// distributions) the other way. During prefill the last <= 2048 tap rows of each materialized chunk
// cross once (<= 40 MiB).
//
// Resident on the drafter device: the DFlash2 weights (selector codebooks in VRAM), the context
// K/V rings (5 layers x 2 x [2048][256] BF16), a copy of lm_head (FP8) for the draft head and the
// supplement scorer, the token embedding table (anchor/mask rows), and a small workspace.
//
// All methods are called from the engine worker thread whose current device is `home_device`;
// each switches to the drafter device and back.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "core/safetensors.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "model/dflash_weights.h"
#include "model/forward.h"
#include "model/step_kernels.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace qwengine::model {

// Switches the calling thread's current CUDA device for a scope.
class ScopedDevice {
public:
    ScopedDevice(int device, int back);
    ~ScopedDevice();
    ScopedDevice(const ScopedDevice&)            = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;

private:
    int back_;
};

struct alignas(16) DrafterControl {
    int32_t anchor = 0;  // last licensed token (block row 0)
    int32_t pos0   = 0;  // position of the first tap row (decode) / committed length (first token)
    int32_t count  = 0;  // licensed tap rows to add to the context rings
    uint32_t seq   = 0;  // exchange sequence number (draft RNG)
};

class RemoteDrafter {
public:
    static constexpr int32_t kMaxRows       = dims::kMaxGraphWidth;  // tap rows per decode round
    static constexpr std::size_t kTapRowBytes =
        std::size_t(kernels::kDflashNumTaps) * kernels::kDflashHidden * sizeof(__nv_bfloat16);

    RemoteDrafter(int device, int home_device, const SafetensorsModel& model,
                  const std::filesystem::path& dflash_dir, bool use_draft_head, int read_threads);
    ~RemoteDrafter();
    RemoteDrafter(const RemoteDrafter&)            = delete;
    RemoteDrafter& operator=(const RemoteDrafter&) = delete;

    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] const DFlashWeights& weights() const noexcept { return dflash_; }
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept;

    void build_draft_head(const std::vector<int32_t>& vocab);
    // Pre-captures the draft graphs (0..kMaxRows tap rows).
    void warmup();
    // New sequence: zero the context rings.
    void reset();
    void set_sampling(const kernels::SamplingConfig& config);
    void sync_supplement(const int32_t* ids, int32_t count);

    // Prefill: the caller filled prefill_stage() with `rows` tap rows ([rows][10240] BF16, rows <=
    // prefill_stage_rows()) of positions pos0 .. pos0 + rows - 1. Returns after the rings hold them.
    [[nodiscard]] void* prefill_stage() const noexcept { return prefill_stage_.data(); }
    [[nodiscard]] int32_t prefill_stage_rows() const noexcept { return kernels::kDflashRingCapacity; }
    void materialize_prefill(int32_t rows, int32_t pos0);
    // Pipelined variant: the copy into prefill_stage() is still in flight on `home_copy_stream`
    // (a stream of the target device). The rows are materialized by the next flush(), which every
    // other method performs first; the target device keeps prefilling meanwhile.
    void defer_prefill(int32_t rows, int32_t pos0, cudaStream_t home_copy_stream);
    void flush();
    // Blocks until the drafter device is idle (prefill_stage() may then be rewritten).
    void wait_idle();
    [[nodiscard]] bool prefill_async() const noexcept { return prefill_async_; }

    // Decode: pinned host buffer the target device's verify graph copies its T tap rows into.
    [[nodiscard]] void* taps_host() const noexcept { return taps_.data(); }
    // Pinned host copy of the proposal distributions of the last draft (next[i] of draft i); the
    // target device reads it before a sampled verify.
    [[nodiscard]] const kernels::DraftDistribution* dists_host() const noexcept { return dists_host_; }
    [[nodiscard]] static std::size_t dists_bytes() noexcept {
        return sizeof(kernels::DraftDistribution) * kStepMaxTokens;
    }

    // One draft: projects the `rows` tap rows of taps_host() (the verify width) and adds the first
    // `count` of them (the licensed rows) at positions pos0.. to the context rings (rows = 0: first
    // token after a prefill, pos0 = committed length), then drafts 7 tokens after `anchor`. Same
    // kernel calls as the single-device verify graph. Blocks until the drafts are on the host.
    struct Result {
        int32_t drafts[kStepMaxTokens]      = {};
        float conf[kStepMaxTokens]          = {};
        float conf_expected[kStepMaxTokens] = {};
    };
    // Optional head start, called once the verify graph's tap copy landed in taps_host() and while
    // the target device still runs its last layers and lm_head: uploads the `rows` taps and runs
    // the context projection (fc + norm + K/V projections). Does not block. The following draft()
    // call must use the same `rows` and pass begun = true.
    void begin(int32_t rows);
    [[nodiscard]] bool overlap() const noexcept { return overlap_; }
    void draft(int32_t rows, int32_t count, int32_t pos0, int32_t anchor, uint32_t seq, Result& out,
               bool begun = false);

    // Session snapshots: the context rings as one host blob.
    [[nodiscard]] std::size_t ring_bytes() const noexcept { return rings_.bytes; }
    void ring_to_host(void* dst);
    void ring_from_host(const void* src);

private:
    void enqueue(int32_t rows, cudaStream_t s);
    void enqueue_begin(int32_t rows, cudaStream_t s);
    void enqueue_finish(int32_t rows, cudaStream_t s);
    void enqueue_tail(int32_t rows, cudaStream_t s);
    using GraphBank = std::array<std::unique_ptr<DecodeGraphExecutable>, kMaxRows + 1>;
    void run(GraphBank& bank, int32_t rows, void (RemoteDrafter::*body)(int32_t, cudaStream_t));

    int device_;
    int home_;
    bool use_draft_head_;
    bool use_graphs_ = true;
    bool prefill_async_ = true;  // QWENGINE_DRAFTER_PREFILL_ASYNC=0: hand over each chunk synchronously
    struct PendingPrefill {
        bool active       = false;
        int32_t rows      = 0;
        int32_t pos0      = 0;
        cudaStream_t wait = nullptr;
    } pending_;
    bool overlap_    = true;  // QWENGINE_DRAFTER_OVERLAP=0: one serial drafter graph per round
    double draft_seconds_ = 0.0;  // wall time of draft() calls
    std::uint64_t draft_calls_ = 0;
    cudaStream_t stream_ = nullptr;
    cudaStream_t aux_    = nullptr;
    ModelWeights weights_;  // lm_head + embedding (+ draft head) on the drafter device
    DFlashWeights dflash_;
    std::unique_ptr<WorkspaceBuffer> workspace_;
    DeviceBuffer rings_;
    std::array<__nv_bfloat16*, kernels::kDflashLayers> k_ring_{};
    std::array<__nv_bfloat16*, kernels::kDflashLayers> v_ring_{};
    std::unique_ptr<kernels::CublasLtContext> cublas_;
    std::unique_ptr<Forward> forward_;

    DeviceBuffer dev_;  // DrafterControl | StepOutDev | DraftDistribution[kStepMaxTokens] | SamplingConfig
    DrafterControl* ctl_dev_               = nullptr;
    StepOutDev* out_dev_                   = nullptr;
    kernels::DraftDistribution* dists_dev_ = nullptr;
    kernels::SamplingConfig* config_dev_   = nullptr;

    MappedHostBuffer host_;  // DrafterControl | StepOutDev | DraftDistribution[kStepMaxTokens]
    DrafterControl* ctl_host_               = nullptr;
    StepOutDev* out_host_                   = nullptr;
    kernels::DraftDistribution* dists_host_ = nullptr;
    const DrafterControl* ctl_mapped_         = nullptr;
    StepOutDev* out_mapped_                   = nullptr;
    kernels::DraftDistribution* dists_mapped_ = nullptr;

    MappedHostBuffer taps_;           // [kMaxRows][10240] BF16 (portable pinned)
    MappedHostBuffer prefill_stage_;  // [kDflashRingCapacity][10240] BF16 (portable pinned)
    MappedHostBuffer ring_stage_;     // ring_bytes() (portable pinned)
    GraphBank graphs_{};         // serial: taps + context + draft
    GraphBank begin_graphs_{};   // taps + context projection
    GraphBank finish_graphs_{};  // ring write + draft
};

}  // namespace qwengine::model
