#include "model/remote_drafter.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "qwengine/types.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

}  // namespace

ScopedDevice::ScopedDevice(int device, int back) : back_(back) {
    const cudaError_t err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        throw std::runtime_error("cannot select CUDA device " + std::to_string(device) + ": " +
                                 cudaGetErrorString(err));
    }
}

ScopedDevice::~ScopedDevice() {
    const cudaError_t err = cudaSetDevice(back_);
    if (err != cudaSuccess) {
        spdlog::error("cannot return to CUDA device {}: {}", back_, cudaGetErrorString(err));
    }
}

RemoteDrafter::RemoteDrafter(int device, int home_device, const SafetensorsModel& model,
                             const std::filesystem::path& dflash_dir, bool use_draft_head,
                             int read_threads)
    : device_(device), home_(home_device), use_draft_head_(use_draft_head) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || device < 0 || device >= count) {
        throw StartupError("--drafter-device " + std::to_string(device) +
                           " is not a CUDA device (found " + std::to_string(count) + ")");
    }
    if (device == home_device) {
        throw std::logic_error("RemoteDrafter: drafter device equals the target device");
    }
    if (const char* env = std::getenv("QWENGINE_DRAFTER_GRAPH")) use_graphs_ = std::atoi(env) != 0;
    if (const char* env = std::getenv("QWENGINE_DRAFTER_OVERLAP")) overlap_ = std::atoi(env) != 0;
    if (const char* env = std::getenv("QWENGINE_DRAFTER_PREFILL_ASYNC")) {
        prefill_async_ = std::atoi(env) != 0;
    }

    const auto t0 = std::chrono::steady_clock::now();
    ScopedDevice sd(device_, home_);
    {
        // Same scheduling as the target device (spin on synchronize, host-mapped memory). The call
        // fails harmlessly when this device already has an active context.
        const cudaError_t err = cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            spdlog::warn("drafter device {}: cudaSetDeviceFlags: {}", device_, cudaGetErrorString(err));
        }
    }
    std::size_t free_before = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    int least_prio = 0, greatest_prio = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&aux_, cudaStreamNonBlocking,
                                            std::min(least_prio, greatest_prio + 1)));
    try {
        WeightsOptions wopt;
        wopt.drafter_only     = true;
        wopt.load_mtp_experts = false;
        wopt.read_threads     = read_threads;
        weights_              = ModelWeights::load(model, stream_, wopt);
        // No reserve: the selector codebooks go to VRAM whenever they fit.
        dflash_ = DFlashWeights::load(dflash_dir, stream_, /*dense_bf16=*/false,
                                      /*codebook_vram_reserve=*/256ull << 20);

        WorkspaceOptions wsopt;
        wsopt.max_tokens = k::kDflashRingCapacity;  // prefill hands over <= 2048 tap rows at once
        wsopt.logit_rows = 16;
        wsopt.max_blocks = 1024;
        wsopt.has_dflash = true;
        workspace_       = std::make_unique<WorkspaceBuffer>(wsopt);

        const std::size_t ring_elems = std::size_t(k::kDflashRingCapacity) * k::kDflashKvDim;
        rings_ = DeviceBuffer(std::size_t(k::kDflashLayers) * 2 * ring_elems * sizeof(__nv_bfloat16));
        rings_.fill(0);
        auto* p = static_cast<__nv_bfloat16*>(rings_.p);
        for (int i = 0; i < k::kDflashLayers; ++i) {
            k_ring_[std::size_t(i)] = p;
            p += ring_elems;
            v_ring_[std::size_t(i)] = p;
            p += ring_elems;
        }

        cublas_ = std::make_unique<k::CublasLtContext>();
        ForwardContext ctx;
        ctx.weights        = &weights_;
        ctx.state          = nullptr;
        ctx.ws             = &workspace_->get();
        ctx.cublas         = cublas_.get();
        ctx.aux_stream     = aux_;
        ctx.dflash         = &dflash_;
        ctx.dflash_k_rings = k_ring_.data();
        ctx.dflash_v_rings = v_ring_.data();
        forward_           = std::make_unique<Forward>(ctx);

        const std::size_t o_ctl  = 0;
        const std::size_t o_out  = align_up(o_ctl + sizeof(DrafterControl));
        const std::size_t o_dist = align_up(o_out + sizeof(StepOutDev));
        const std::size_t o_cfg  = align_up(o_dist + dists_bytes());
        dev_ = DeviceBuffer(align_up(o_cfg + sizeof(k::SamplingConfig)));
        dev_.fill(0);
        auto* b     = static_cast<unsigned char*>(dev_.p);
        ctl_dev_    = reinterpret_cast<DrafterControl*>(b + o_ctl);
        out_dev_    = reinterpret_cast<StepOutDev*>(b + o_out);
        dists_dev_  = reinterpret_cast<k::DraftDistribution*>(b + o_dist);
        config_dev_ = reinterpret_cast<k::SamplingConfig*>(b + o_cfg);

        host_         = MappedHostBuffer(o_cfg);
        auto* h       = static_cast<unsigned char*>(host_.data());
        auto* m       = static_cast<unsigned char*>(host_.device_ptr());
        ctl_host_     = reinterpret_cast<DrafterControl*>(h + o_ctl);
        out_host_     = reinterpret_cast<StepOutDev*>(h + o_out);
        dists_host_   = reinterpret_cast<k::DraftDistribution*>(h + o_dist);
        ctl_mapped_   = reinterpret_cast<const DrafterControl*>(m + o_ctl);
        out_mapped_   = reinterpret_cast<StepOutDev*>(m + o_out);
        dists_mapped_ = reinterpret_cast<k::DraftDistribution*>(m + o_dist);

        taps_          = MappedHostBuffer(std::size_t(kMaxRows) * kTapRowBytes);
        prefill_stage_ = MappedHostBuffer(std::size_t(k::kDflashRingCapacity) * kTapRowBytes);
        ring_stage_    = MappedHostBuffer(rings_.bytes);

        const k::SamplingConfig c{};
        CUDA_CHECK(cudaMemcpy(config_dev_, &c, sizeof(c), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    } catch (const std::exception& e) {
        const std::string what = e.what();
        if (what.find("out of memory") != std::string::npos ||
            what.find("cudaMalloc") != std::string::npos) {
            throw StartupError("not enough GPU memory on --drafter-device " +
                               std::to_string(device_) + " (" + what + ")");
        }
        throw;
    }
    std::size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
    cudaDeviceProp prop{};
    (void)cudaGetDeviceProperties(&prop, device_);
    spdlog::info("remote drafter on CUDA device {} ({}) ready in {:.2f} s: {:.2f} GiB VRAM "
                 "(lm_head+embedding {:.2f}, dflash2 {:.2f}, workspace {:.2f}, rings {:.1f} MiB); "
                 "device free {:.2f} -> {:.2f} GiB",
                 device_, prop.name,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                 double(vram_bytes()) / double(1ull << 30),
                 double(weights_.vram_bytes()) / double(1ull << 30),
                 double(dflash_.vram_bytes()) / double(1ull << 30),
                 double(workspace_->bytes()) / double(1ull << 30),
                 double(rings_.bytes) / double(1 << 20), double(free_before) / double(1ull << 30),
                 double(free_after) / double(1ull << 30));
}

RemoteDrafter::~RemoteDrafter() {
    if (pending_.active) (void)cudaStreamSynchronize(pending_.wait);
    pending_.active = false;
    if (draft_calls_ > 0) {
        spdlog::info("remote drafter: {} drafts, {:.1f} us mean host wall time per draft on device {}",
                     draft_calls_, 1e6 * draft_seconds_ / double(draft_calls_), device_);
    }
    if (cudaSetDevice(device_) != cudaSuccess) return;
    if (stream_) cudaStreamSynchronize(stream_);
    if (aux_) cudaStreamSynchronize(aux_);
    for (auto* bank : {&graphs_, &begin_graphs_, &finish_graphs_}) {
        for (auto& g : *bank) g.reset();
    }
    forward_.reset();
    cublas_.reset();
    workspace_.reset();
    rings_   = DeviceBuffer();
    dev_     = DeviceBuffer();
    dflash_  = DFlashWeights();
    weights_ = ModelWeights();
    if (aux_) cudaStreamDestroy(aux_);
    if (stream_) cudaStreamDestroy(stream_);
    (void)cudaSetDevice(home_);
}

std::uint64_t RemoteDrafter::vram_bytes() const noexcept {
    return weights_.vram_bytes() + dflash_.vram_bytes() + (workspace_ ? workspace_->bytes() : 0) +
           rings_.bytes + dev_.bytes;
}

void RemoteDrafter::build_draft_head(const std::vector<int32_t>& vocab) {
    ScopedDevice sd(device_, home_);
    weights_.build_draft_head(vocab, stream_);
}

void RemoteDrafter::enqueue_tail(int32_t rows, cudaStream_t s) {
    forward_->dflash_draft_block(&ctl_dev_->anchor, &ctl_dev_->pos0,
                                 rows > 0 ? &ctl_dev_->count : nullptr, &ctl_dev_->seq, config_dev_,
                                 out_dev_->mtp_drafts, dists_dev_, use_draft_head_, s);
    step_draft_confidence(dists_dev_, out_dev_, k::kDflashDraftSlots, s);
    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
    step_copy(dists_mapped_, dists_dev_, dists_bytes(), s);
}

void RemoteDrafter::enqueue(int32_t rows, cudaStream_t s) {
    Workspace& ws = workspace_->get();
    step_copy(ctl_dev_, ctl_mapped_, sizeof(DrafterControl), s);
    if (rows > 0) {
        CUDA_CHECK(cudaMemcpyAsync(ws.dflash_feat, taps_.data(), std::size_t(rows) * kTapRowBytes,
                                   cudaMemcpyHostToDevice, s));
        forward_->dflash_context_materialize(rows, &ctl_dev_->pos0, &ctl_dev_->count, 0, s);
    }
    enqueue_tail(rows, s);
}

void RemoteDrafter::enqueue_begin(int32_t rows, cudaStream_t s) {
    Workspace& ws = workspace_->get();
    CUDA_CHECK(cudaMemcpyAsync(ws.dflash_feat, taps_.data(), std::size_t(rows) * kTapRowBytes,
                               cudaMemcpyHostToDevice, s));
    forward_->dflash_context_proj(rows, s);
}

void RemoteDrafter::enqueue_finish(int32_t rows, cudaStream_t s) {
    step_copy(ctl_dev_, ctl_mapped_, sizeof(DrafterControl), s);
    forward_->dflash_context_kv_write_all(rows, &ctl_dev_->pos0, &ctl_dev_->count, 0, s);
    enqueue_tail(rows, s);
}

void RemoteDrafter::run(GraphBank& bank, int32_t rows,
                        void (RemoteDrafter::*body)(int32_t, cudaStream_t)) {
    if (!use_graphs_) {
        (this->*body)(rows, stream_);
        return;
    }
    auto& g = bank[std::size_t(rows)];
    if (!g) {
        DecodeGraphDefinition def;
        def.capture(stream_, [&] { (this->*body)(rows, stream_); });
        g = std::make_unique<DecodeGraphExecutable>();
        g->instantiate(def);
        g->upload(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    g->launch(stream_);
}

void RemoteDrafter::warmup() {
    if (!use_graphs_) return;
    ScopedDevice sd(device_, home_);
    const auto capture = [&](GraphBank& bank, int32_t rows,
                             void (RemoteDrafter::*body)(int32_t, cudaStream_t)) {
        if (bank[std::size_t(rows)]) return;
        DecodeGraphDefinition def;
        def.capture(stream_, [&] { (this->*body)(rows, stream_); });
        auto g = std::make_unique<DecodeGraphExecutable>();
        g->instantiate(def);
        g->upload(stream_);
        bank[std::size_t(rows)] = std::move(g);
    };
    for (int32_t rows = 0; rows <= kMaxRows; ++rows) {
        capture(graphs_, rows, &RemoteDrafter::enqueue);
        if (rows > 0 && overlap_) {
            capture(begin_graphs_, rows, &RemoteDrafter::enqueue_begin);
            capture(finish_graphs_, rows, &RemoteDrafter::enqueue_finish);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void RemoteDrafter::reset() {
    flush();
    ScopedDevice sd(device_, home_);
    CUDA_CHECK(cudaMemsetAsync(rings_.p, 0, rings_.bytes, stream_));
}

void RemoteDrafter::set_sampling(const k::SamplingConfig& config) {
    flush();
    ScopedDevice sd(device_, home_);
    k::SamplingConfig c = config;
    c.token_counts      = nullptr;  // penalties are applied by the target device's acceptance
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    CUDA_CHECK(cudaMemcpy(config_dev_, &c, sizeof(c), cudaMemcpyHostToDevice));
}

void RemoteDrafter::sync_supplement(const int32_t* ids, int32_t count) {
    flush();
    ScopedDevice sd(device_, home_);
    Workspace& ws = workspace_->get();
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (count > 0) {
        CUDA_CHECK(cudaMemcpy(ws.dflash_supp_ids, ids, sizeof(int32_t) * std::size_t(count),
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(ws.dflash_supp_count, &count, sizeof(int32_t), cudaMemcpyHostToDevice));
}

void RemoteDrafter::defer_prefill(int32_t rows, int32_t pos0, cudaStream_t home_copy_stream) {
    if (rows <= 0) return;
    if (rows > prefill_stage_rows()) throw std::invalid_argument("defer_prefill: too many rows");
    if (pending_.active) throw std::logic_error("defer_prefill: a hand-over is already pending");
    pending_ = PendingPrefill{true, rows, pos0, home_copy_stream};
}

void RemoteDrafter::flush() {
    if (!pending_.active) return;
    const PendingPrefill p = pending_;
    pending_.active        = false;
    CUDA_CHECK(cudaStreamSynchronize(p.wait));  // target device: the taps are in prefill_stage()
    ScopedDevice sd(device_, home_);
    Workspace& ws = workspace_->get();
    CUDA_CHECK(cudaMemcpyAsync(ws.dflash_feat, prefill_stage_.data(),
                               std::size_t(p.rows) * kTapRowBytes, cudaMemcpyHostToDevice, stream_));
    forward_->dflash_context_materialize(p.rows, nullptr, nullptr, p.pos0, stream_);
    (void)cudaStreamQuery(stream_);
}

void RemoteDrafter::wait_idle() {
    flush();
    ScopedDevice sd(device_, home_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void RemoteDrafter::materialize_prefill(int32_t rows, int32_t pos0) {
    if (rows <= 0) return;
    if (rows > prefill_stage_rows()) throw std::invalid_argument("materialize_prefill: too many rows");
    wait_idle();
    ScopedDevice sd(device_, home_);
    Workspace& ws = workspace_->get();
    CUDA_CHECK(cudaMemcpyAsync(ws.dflash_feat, prefill_stage_.data(),
                               std::size_t(rows) * kTapRowBytes, cudaMemcpyHostToDevice, stream_));
    forward_->dflash_context_materialize(rows, nullptr, nullptr, pos0, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void RemoteDrafter::begin(int32_t rows) {
    if (rows < 1 || rows > kMaxRows) throw std::invalid_argument("RemoteDrafter::begin: rows");
    flush();
    const auto t0 = std::chrono::steady_clock::now();
    ScopedDevice sd(device_, home_);
    run(begin_graphs_, rows, &RemoteDrafter::enqueue_begin);
    (void)cudaStreamQuery(stream_);  // flush the submission
    draft_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void RemoteDrafter::draft(int32_t rows, int32_t count, int32_t pos0, int32_t anchor, uint32_t seq,
                          Result& out, bool begun) {
    if (rows < 0 || rows > kMaxRows || count < 0 || count > rows || (begun && rows == 0)) {
        throw std::invalid_argument("RemoteDrafter::draft: rows");
    }
    flush();
    const auto t0 = std::chrono::steady_clock::now();
    ScopedDevice sd(device_, home_);
    *ctl_host_ = DrafterControl{anchor, pos0, count, seq};
    if (begun) {
        run(finish_graphs_, rows, &RemoteDrafter::enqueue_finish);
    } else {
        run(graphs_, rows, &RemoteDrafter::enqueue);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    std::memcpy(out.drafts, out_host_->mtp_drafts, sizeof(out.drafts));
    std::memcpy(out.conf, out_host_->draft_conf, sizeof(out.conf));
    std::memcpy(out.conf_expected, out_host_->draft_conf_expected, sizeof(out.conf_expected));
    draft_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++draft_calls_;
}

void RemoteDrafter::ring_to_host(void* dst) {
    flush();
    ScopedDevice sd(device_, home_);
    CUDA_CHECK(cudaMemcpyAsync(ring_stage_.data(), rings_.p, rings_.bytes, cudaMemcpyDeviceToHost,
                               stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    std::memcpy(dst, ring_stage_.data(), rings_.bytes);
}

void RemoteDrafter::ring_from_host(const void* src) {
    flush();
    ScopedDevice sd(device_, home_);
    std::memcpy(ring_stage_.data(), src, rings_.bytes);
    CUDA_CHECK(cudaMemcpyAsync(rings_.p, ring_stage_.data(), rings_.bytes, cudaMemcpyHostToDevice,
                               stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

}  // namespace qwengine::model
