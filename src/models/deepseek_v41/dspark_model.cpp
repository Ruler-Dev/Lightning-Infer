#include "models/deepseek_v41/dspark_model.h"

#include "artifact/schema.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_guard.h"
#include "core/host_memory.h"
#include "core/read_only_file.h"
#include "core/readonly_mapping_lock.h"
#include "core/weight_view.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

namespace infernix::models::deepseek_v41 {
namespace {

using artifact::Json;
constexpr std::uint64_t max_header_bytes = 64ULL * 1024 * 1024;
constexpr std::uint64_t max_records = 65536;
constexpr std::uint64_t max_host_lock_bytes = 8ULL << 30;
constexpr std::uint64_t min_host_headroom = 4ULL << 30;

[[noreturn]] void residency_failure(const std::string& message) {
    throw std::runtime_error("DSpark host residency: " + message);
}

[[noreturn]] void invalid(const std::string& message) {
    throw std::invalid_argument("DSpark: " + message);
}

std::uint64_t add(std::uint64_t first, std::uint64_t second) {
    if (second > std::numeric_limits<std::uint64_t>::max() - first) {
        invalid("extent overflow");
    }
    return first + second;
}

std::uint64_t multiply(std::uint64_t first, std::uint64_t second) {
    if (first && second > std::numeric_limits<std::uint64_t>::max() / first) {
        invalid("dimension overflow");
    }
    return first * second;
}

std::uint64_t align(std::uint64_t value, std::uint64_t alignment) {
    return add(value, alignment - 1) / alignment * alignment;
}

std::uint32_t dimension(std::uint64_t value) {
    if (!value || value > std::numeric_limits<std::int32_t>::max()) {
        invalid("dimension outside native i32 domain");
    }
    return static_cast<std::uint32_t>(value);
}

class Header {
public:
    explicit Header(std::span<const std::byte> bytes)
        : bytes_(bytes.first(static_cast<std::size_t>(
              std::min<std::uint64_t>(bytes.size(), max_header_bytes)))) {}

    template <class Value>
    Value scalar() {
        static_assert(std::endian::native == std::endian::little);
        Value result;
        const auto bytes = take(sizeof(Value));
        std::memcpy(&result, bytes.data(), sizeof(Value));
        return result;
    }

    std::span<const std::byte> take(std::uint64_t count) {
        if (count > bytes_.size() - position_) { invalid("truncated or oversized GGUF header"); }
        const auto result = bytes_.subspan(position_, static_cast<std::size_t>(count));
        position_ += static_cast<std::size_t>(count);
        return result;
    }

    std::string string() {
        const auto bytes = take(scalar<std::uint64_t>());
        return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
    }

    Json value(std::uint32_t type, bool retain) {
        if (type == 8) {
            if (retain) { return string(); }
            (void)take(scalar<std::uint64_t>());
            return nullptr;
        }
        if (type == 9) {
            const auto element_type = scalar<std::uint32_t>();
            const auto count = scalar<std::uint64_t>();
            if (element_type == 9 || count > max_header_bytes ||
                (retain && count > max_records)) {
                invalid("invalid GGUF metadata array");
            }
            if (!retain && element_type != 8) {
                (void)take(multiply(count, scalar_bytes(element_type)));
                return nullptr;
            }
            Json result = Json::array();
            for (std::uint64_t index = 0; index < count; ++index) {
                auto item = value(element_type, retain);
                if (retain) { result.push_back(std::move(item)); }
            }
            return retain ? std::move(result) : Json(nullptr);
        }
        switch (type) {
        case 0: return scalar<std::uint8_t>();
        case 1: return scalar<std::int8_t>();
        case 2: return scalar<std::uint16_t>();
        case 3: return scalar<std::int16_t>();
        case 4: return scalar<std::uint32_t>();
        case 5: return scalar<std::int32_t>();
        case 6: return scalar<float>();
        case 7: {
            const auto boolean = scalar<std::uint8_t>();
            if (boolean > 1) { invalid("invalid GGUF boolean"); }
            return boolean == 1;
        }
        case 10: return scalar<std::uint64_t>();
        case 11: return scalar<std::int64_t>();
        case 12: return scalar<double>();
        default: invalid("unsupported GGUF metadata type");
        }
    }

    std::uint64_t position() const noexcept { return position_; }

private:
    static std::uint64_t scalar_bytes(std::uint32_t type) {
        switch (type) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: invalid("unsupported GGUF metadata array type");
        }
    }

    std::span<const std::byte> bytes_;
    std::size_t position_ = 0;
};

const Json& required(const Json& values, const std::string& key) {
    const auto found = values.find(key);
    if (found == values.end()) { invalid("missing metadata " + key); }
    return *found;
}

std::uint32_t unsigned_value(const Json& value, const std::string& key, bool zero = false) {
    if ((!value.is_number_unsigned() && !value.is_number_integer()) ||
        (value.is_number_integer() && !value.is_number_unsigned() && value.get<std::int64_t>() < 0)) {
        invalid("metadata is not an unsigned integer: " + key);
    }
    const auto number = value.get<std::uint64_t>();
    if ((!zero && !number) || number > std::numeric_limits<std::int32_t>::max()) {
        invalid("metadata integer outside native domain: " + key);
    }
    return static_cast<std::uint32_t>(number);
}

std::uint32_t integer(const Json& values, const std::string& key, bool zero = false) {
    return unsigned_value(required(values, key), key, zero);
}

float real(const Json& value, const std::string& key) {
    if (!value.is_number()) { invalid("metadata is not numeric: " + key); }
    const auto number = value.get<double>();
    const auto narrowed = static_cast<float>(number);
    if (!std::isfinite(number) || !std::isfinite(narrowed)) {
        invalid("nonfinite metadata: " + key);
    }
    return narrowed;
}

bool boolean(const Json& values, const std::string& key) {
    const auto& value = required(values, key);
    if (!value.is_boolean()) { invalid("metadata is not boolean: " + key); }
    return value.get<bool>();
}

QType format(std::uint32_t type) {
    switch (type) {
    case 0: return QType::FP32;
    case 8: return QType::GGUF_Q8_0;
    case 30: return QType::BF16;
    case 39: return QType::GGUF_MXFP4;
    default: invalid("unsupported GGML weight type " + std::to_string(type));
    }
}

struct Record {
    artifact::Shape shape;
    QType format = QType::FP32;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
    bool bound = false;
};

QuantLayout layout(QType type) {
    return is_gguf(type) ? QuantLayout::GgufBlocks : QuantLayout::Contiguous;
}

std::uint64_t byte_count(QType type, const artifact::Shape& shape) {
    const std::vector<std::uint64_t> row{1, shape.back()};
    const auto row_bytes = weight_geometry(type, layout(type), row).bytes;
    std::uint64_t rows = 1;
    for (std::size_t index = 0; index + 1 < shape.size(); ++index) {
        rows = multiply(rows, shape[index]);
    }
    return multiply(rows, row_bytes);
}

Weight operand(QType type, const artifact::Shape& shape, const std::byte* data) {
    if (shape.empty() || shape.size() > 2) { invalid("operand must be a vector or matrix"); }
    const auto matrix = shape.size() == 1 ? artifact::Shape{1, shape[0]} : shape;
    const WeightParent parent{weight_geometry(type, layout(type), matrix), data};
    const WeightView view{matrix, {{&parent, 0, parent.geometry.elements}}};
    auto result = native_weight(view);
    if (shape.size() == 1) {
        result.ndim = 1;
        result.n = result.shape[0] = result.padded_shape[0] = static_cast<std::int32_t>(shape[0]);
        result.k = result.shape[1] = result.padded_shape[1] = 1;
    }
    return result;
}

artifact::Shape operand_shape(const Weight& weight) {
    if (weight.ndim == 1) { return {static_cast<std::uint64_t>(weight.shape[0])}; }
    return {static_cast<std::uint64_t>(weight.n), static_cast<std::uint64_t>(weight.k)};
}

struct BufferRelease {
    int device = -1;
    void operator()(DeviceBuffer* buffer) const noexcept {
        std::optional<DeviceGuard> guard;
        try {
            guard.emplace(device);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "DSpark weight release failed: %s\n", error.what());
        }
        delete buffer;
    }
};

}

std::uint64_t DSparkLoadOptions::required_host_resident_bytes(
    std::uint64_t mapped_bytes, std::uint64_t page_bytes, std::uint64_t available_bytes) const {
    if (host_residency == DSparkHostResidency::Pageable) { return 0; }
    if (host_residency != DSparkHostResidency::Required) {
        invalid("unknown host residency request mode");
    }
    if (!mapped_bytes || !page_bytes || (page_bytes & (page_bytes - 1))) {
        invalid("host residency requires a nonempty mapping and power-of-two OS page size");
    }
    if (!max_host_resident_bytes || max_host_resident_bytes > max_host_lock_bytes) {
        invalid("required host residency needs an explicit byte cap no greater than 8 GiB");
    }
    if (min_host_headroom_bytes < min_host_headroom) {
        invalid("host residency requires at least 4 GiB of physical memory headroom");
    }
    const auto bytes = align(mapped_bytes, page_bytes);
    if (bytes > max_host_resident_bytes) {
        invalid("page-rounded readonly mapping exceeds the host residency byte cap");
    }
    if (available_bytes < bytes || available_bytes - bytes < min_host_headroom_bytes) {
        residency_failure("insufficient available physical memory for mapping and headroom");
    }
    return bytes;
}

void DSparkConfig::validate() const {
    for (const auto value : {num_hidden_layers, hidden_size, intermediate_size, num_attention_heads,
                             num_key_value_heads, head_dim, rope_dim, q_lora_rank, o_lora_rank,
                             o_groups, sliding_window, context_length, num_experts, experts_per_token,
                             num_shared_experts, block_size, hc_mult, hc_sinkhorn_iters, vocab_size,
                             markov_rank}) {
        (void)dimension(value);
    }
    if (num_hidden_layers > 64 || target_layers.empty() || target_layers.size() > 64 ||
        block_size < 2 || block_size > context_length || sliding_window > context_length ||
        num_key_value_heads != 1 || num_shared_experts != 1 || experts_per_token > num_experts ||
        noise_token_id >= vocab_size || rope_dim > head_dim || rope_dim % 2 ||
        num_attention_heads % o_groups || expert_gating_func != 4 ||
        !normalize_expert_weights || !hc_single_pass) {
        invalid("unsupported or inconsistent drafter geometry");
    }
    for (const float value : {rms_norm_eps, hc_eps, rope_theta, routed_scaling_factor}) {
        if (!std::isfinite(value) || value <= 0.0F) { invalid("invalid numerical config"); }
    }
    for (std::size_t index = 0; index < target_layers.size(); ++index) {
        if (target_layers[index] > std::numeric_limits<std::int32_t>::max() ||
            (index && target_layers[index] <= target_layers[index - 1])) {
            invalid("target layers must be strictly increasing native indices");
        }
    }
    for (const auto* clamps : {&swiglu_clamp_exp, &swiglu_clamp_shexp}) {
        if (clamps->size() != num_hidden_layers) { invalid("invalid per-block clamp count"); }
        for (const auto value : *clamps) {
            if (!std::isfinite(value) || value <= 0.0F) { invalid("invalid SwiGLU clamp"); }
        }
    }
    (void)dimension(multiply(hidden_size, target_layers.size()));
    (void)dimension(multiply(num_attention_heads, head_dim));
    (void)dimension(multiply(o_groups, o_lora_rank));
    (void)dimension(multiply(hc_mult, hidden_size));
    (void)dimension(multiply(hc_mult, add(hc_mult, 2)));
    (void)dimension(add(hidden_size, markov_rank));
}

Tensor DSparkTensor::tensor() const {
    if (weight.layout != QuantLayout::Contiguous ||
        (weight.qtype != QType::FP32 && weight.qtype != QType::BF16) ||
        !weight.qdata || (weight.ndim != 1 && weight.ndim != 2)) {
        invalid("tensor view requires a direct vector or matrix: " + name);
    }
    const auto type = weight.qtype == QType::FP32 ? DType::FP32 : DType::BF16;
    auto* data = const_cast<void*>(weight.qdata);
    if (weight.ndim == 1) { return Tensor(data, type, {weight.shape[0]}); }
    return Tensor(data, type, {weight.k, weight.n});
}

struct DSparkModel::Impl {
    ReadOnlyFile file;
    std::unique_ptr<ReadOnlyMappingLock> host_residency;
    DSparkConfig config;
    std::uint64_t header_size = 0;
    std::uint64_t device_size = 0;
    std::map<std::string, Record, std::less<>> records;
    std::map<std::string, DSparkTensor, std::less<>> tensors;
    std::vector<DSparkBlockWeights> blocks;
    std::map<std::pair<std::uint32_t, std::uint32_t>, DSparkExpertWeights> resident_experts;
    std::unique_ptr<DeviceBuffer, BufferRelease> device_buffer{nullptr, BufferRelease{}};
    std::uint64_t expert_size = 0;
    int expert_device_id = -1;
    std::unique_ptr<DeviceBuffer, BufferRelease> expert_buffer{nullptr, BufferRelease{}};

    explicit Impl(const std::filesystem::path& path, const DSparkLoadOptions& options) : file(path) {
        const auto mapped = file.mapped_bytes();
        Header header(mapped);
        if (header.scalar<std::uint32_t>() != 0x46554747 || header.scalar<std::uint32_t>() != 3) {
            invalid("expected GGUF v3");
        }
        const auto tensor_count = header.scalar<std::uint64_t>();
        const auto metadata_count = header.scalar<std::uint64_t>();
        if (!tensor_count || tensor_count > max_records || metadata_count > max_records) {
            invalid("invalid GGUF record count");
        }
        Json metadata = Json::object();
        std::set<std::string> keys;
        std::uint64_t tokenizer_vocab = 0;
        for (std::uint64_t index = 0; index < metadata_count; ++index) {
            const auto key = header.string();
            if (key.empty() || !keys.insert(key).second) { invalid("duplicate or empty metadata key"); }
            const auto type = header.scalar<std::uint32_t>();
            if (key == "tokenizer.ggml.tokens") {
                if (type != 9 || header.scalar<std::uint32_t>() != 8) {
                    invalid("invalid tokenizer vocabulary");
                }
                tokenizer_vocab = header.scalar<std::uint64_t>();
                if (!tokenizer_vocab || tokenizer_vocab > max_header_bytes / 8) {
                    invalid("oversized vocabulary");
                }
                for (std::uint64_t token = 0; token < tokenizer_vocab; ++token) {
                    (void)header.take(header.scalar<std::uint64_t>());
                }
            } else {
                const bool retain = key.starts_with("dflash.") || key == "general.architecture" ||
                                    key == "general.alignment" || key == "tokenizer.ggml.mask_token_id";
                auto value = header.value(type, retain);
                if (retain) { metadata[key] = std::move(value); }
            }
        }
        if (required(metadata, "general.architecture") != "dflash") {
            invalid("GGUF architecture is not dflash");
        }
        const auto alignment = metadata.contains("general.alignment")
                                   ? integer(metadata, "general.alignment") : 32U;
        if (alignment > max_header_bytes || (alignment & (alignment - 1))) {
            invalid("invalid GGUF alignment");
        }
        for (std::uint64_t index = 0; index < tensor_count; ++index) {
            auto name = header.string();
            const auto rank = header.scalar<std::uint32_t>();
            if (name.empty() || rank < 1 || rank > 3) { invalid("invalid tensor name or rank"); }
            Record record;
            for (std::uint32_t axis = 0; axis < rank; ++axis) {
                record.shape.push_back(dimension(header.scalar<std::uint64_t>()));
            }
            std::reverse(record.shape.begin(), record.shape.end());
            record.format = format(header.scalar<std::uint32_t>());
            record.offset = header.scalar<std::uint64_t>();
            if (record.offset % alignment) { invalid("misaligned tensor offset: " + name); }
            record.bytes = byte_count(record.format, record.shape);
            if (!records.emplace(name, std::move(record)).second) { invalid("duplicate tensor: " + name); }
        }
        header_size = header.position();
        const auto data_offset = align(header_size, alignment);
        std::vector<std::pair<std::uint64_t, std::uint64_t>> intervals;
        for (auto& [name, record] : records) {
            record.offset = add(data_offset, record.offset);
            const auto end = add(record.offset, record.bytes);
            if (end > mapped.size()) { invalid("tensor exceeds mapped file: " + name); }
            intervals.emplace_back(record.offset, end);
        }
        std::sort(intervals.begin(), intervals.end());
        for (std::size_t index = 1; index < intervals.size(); ++index) {
            if (intervals[index].first < intervals[index - 1].second) { invalid("overlapping tensors"); }
        }
        parse_config(metadata, tokenizer_vocab);
        bind();
        for (const auto& [name, record] : records) {
            if (!record.bound) { invalid("unrecognized tensor: " + name); }
        }
        acquire_host_residency(options);
        select_residency(options);
        select_expert_residency(options);
        bind_blocks();
    }

    // Modified for Infernix (DSpark drafter placement): all routed experts of every block in one
    // device buffer on options.expert_device. The router, shared experts and dense weights keep
    // select_residency's placement; DSparkProgram runs the routed experts on that device.
    void select_expert_residency(const DSparkLoadOptions& options) {
        if (!options.expert_device) { return; }
        std::vector<DSparkTensor*> uploads;
        for (std::uint32_t block = 0; block < config.num_hidden_layers; ++block) {
            for (std::uint32_t expert = 0; expert < config.num_experts; ++expert) {
                const auto key = std::pair{block, expert};
                if (resident_experts.contains(key)) {
                    invalid("expert_device excludes resident_experts selections");
                }
                auto& weights = resident_experts.emplace(key, host_expert(block, expert)).first->second;
                uploads.push_back(&weights.gate);
                uploads.push_back(&weights.up);
                uploads.push_back(&weights.down);
            }
        }
        for (const auto* upload : uploads) {
            expert_size = add(align(expert_size, 256), upload->stored_bytes.size());
        }
        if (!options.max_expert_device_bytes || expert_size > options.max_expert_device_bytes ||
            expert_size > std::numeric_limits<std::size_t>::max()) {
            invalid("resident experts exceed the explicit expert device budget");
        }
        const DeviceGuard guard(options.expert_device->device);
        expert_buffer = decltype(expert_buffer)(new DeviceBuffer(static_cast<std::size_t>(expert_size)),
                                                BufferRelease{options.expert_device->device});
        std::uint64_t offset = 0;
        for (auto* upload : uploads) {
            offset = align(offset, 256);
            expert_buffer->copy_from_host(upload->stored_bytes.data(), upload->stored_bytes.size(),
                                          static_cast<std::size_t>(offset));
            const auto* address = static_cast<const std::byte*>(expert_buffer->p) + offset;
            upload->weight = operand(upload->weight.qtype, operand_shape(upload->weight), address);
            upload->device = options.expert_device->device;
            offset += upload->stored_bytes.size();
        }
        expert_device_id = options.expert_device->device;
    }

    void acquire_host_residency(const DSparkLoadOptions& options) {
        if (options.host_residency == DSparkHostResidency::Pageable) { return; }
        std::uint64_t page_bytes = 0;
        try {
            page_bytes = ReadOnlyMappingLock::page_bytes();
        } catch (const std::exception& error) {
            residency_failure(error.what());
        }
        const auto bytes = options.required_host_resident_bytes(
            file.mapped_bytes().size(), page_bytes, host_memory_snapshot().available_physical);
        try {
            host_residency = std::make_unique<ReadOnlyMappingLock>(file.mapped_bytes());
        } catch (const std::exception& error) {
            residency_failure(error.what());
        }
        if (host_residency->bytes() != bytes) {
            residency_failure("OS mapping lock differs from the page-rounded host budget");
        }
        if (host_memory_snapshot().available_physical < options.min_host_headroom_bytes) {
            residency_failure("physical memory headroom fell below the requested reserve");
        }
    }

    void parse_config(const Json& metadata, std::uint64_t tokenizer_vocab) {
        auto count = [&](const char* key) { return integer(metadata, std::string("dflash.") + key); };
        auto number = [&](const char* key) {
            const auto name = std::string("dflash.") + key;
            return real(required(metadata, name), name);
        };
        auto flag = [&](const char* key) { return boolean(metadata, std::string("dflash.") + key); };
        auto& value = config;
        value.num_hidden_layers = count("block_count");
        value.hidden_size = count("embedding_length");
        value.intermediate_size = count("expert_feed_forward_length");
        if (count("feed_forward_length") != value.intermediate_size) {
            invalid("shared/routed expert widths differ");
        }
        value.num_attention_heads = count("attention.head_count");
        value.num_key_value_heads = count("attention.head_count_kv");
        value.head_dim = count("attention.key_length");
        if (count("attention.value_length") != value.head_dim) { invalid("key/value widths differ"); }
        value.rope_dim = count("rope.dimension_count");
        value.q_lora_rank = count("attention.q_lora_rank");
        value.o_lora_rank = count("attention.output_lora_rank");
        value.o_groups = count("attention.output_group_count");
        value.sliding_window = count("attention.sliding_window");
        value.context_length = count("context_length");
        value.num_experts = count("expert_count");
        value.experts_per_token = count("expert_used_count");
        value.num_shared_experts = count("expert_shared_count");
        value.block_size = count("block_size");
        value.hc_mult = count("hyper_connection.count");
        value.hc_sinkhorn_iters = count("hyper_connection.sinkhorn_iterations");
        value.rms_norm_eps = number("attention.layer_norm_rms_epsilon");
        value.hc_eps = number("hyper_connection.epsilon");
        value.rope_theta = number("rope.freq_base");
        value.routed_scaling_factor = number("expert_weights_scale");
        value.normalize_expert_weights = flag("expert_weights_norm");
        value.sample_from_anchor = flag("sample_from_anchor");
        value.has_confidence_head = flag("has_confidence_head");
        value.hc_single_pass = flag("hyper_connection.single_pass");
        value.expert_gating_func = count("expert_gating_func");
        const auto& taps = required(metadata, "dflash.target_layers");
        if (!taps.is_array()) { invalid("target layers must be an array"); }
        for (const auto& tap : taps) {
            value.target_layers.push_back(unsigned_value(tap, "target layer", true));
        }
        const auto& ratios = required(metadata, "dflash.attention.compress_ratios");
        if (!ratios.is_array() || ratios.size() != value.num_hidden_layers) {
            invalid("invalid compressor metadata");
        }
        for (const auto& ratio : ratios) {
            if (unsigned_value(ratio, "compress ratio", true) != 0) {
                invalid("DSpark blocks must use window-only attention");
            }
        }
        for (const auto& entry : {std::pair{"dflash.swiglu_clamp_exp", &value.swiglu_clamp_exp},
                                  std::pair{"dflash.swiglu_clamp_shexp", &value.swiglu_clamp_shexp}}) {
            const auto& clamps = required(metadata, entry.first);
            if (!clamps.is_array()) { invalid("clamps must be an array"); }
            for (const auto& clamp : clamps) { entry.second->push_back(real(clamp, entry.first)); }
        }
        const auto& markov = records.at("markov_w1.weight");
        if (markov.shape.size() != 2) { invalid("Markov embedding must be a matrix"); }
        value.vocab_size = dimension(markov.shape[0]);
        value.markov_rank = dimension(markov.shape[1]);
        if (tokenizer_vocab && tokenizer_vocab != value.vocab_size) {
            invalid("tokenizer and Markov vocabulary sizes differ");
        }
        const bool has_noise = metadata.contains("dflash.noise_token_id");
        value.noise_token_id = integer(metadata, has_noise ? "dflash.noise_token_id"
                                                          : "tokenizer.ggml.mask_token_id", true);
        if (has_noise && metadata.contains("tokenizer.ggml.mask_token_id") &&
            value.noise_token_id != integer(metadata, "tokenizer.ggml.mask_token_id", true)) {
            invalid("conflicting noise token metadata");
        }
        value.validate();
    }

    Record& require_record(const std::string& name, const artifact::Shape& shape) {
        const auto found = records.find(name);
        if (found == records.end() || found->second.shape != shape) {
            invalid("missing tensor or wrong shape: " + name);
        }
        found->second.bound = true;
        return found->second;
    }

    void dense(const std::string& name, artifact::Shape shape, bool fp32 = false,
               bool direct = false) {
        auto& record = require_record(name, shape);
        if ((fp32 && record.format != QType::FP32) ||
            (direct && record.format != QType::FP32 && record.format != QType::BF16) ||
            (shape.size() == 1 && is_gguf(record.format))) {
            invalid("invalid tensor format for role: " + name);
        }
        const auto bytes = file.mapped_bytes().subspan(static_cast<std::size_t>(record.offset),
                                                      static_cast<std::size_t>(record.bytes));
        tensors.emplace(name, DSparkTensor{name, operand(record.format, shape, bytes.data()), bytes, -1});
    }

    DSparkExpertBank bank(const std::string& name, std::uint32_t rows, std::uint32_t columns) {
        auto& record = require_record(name, {config.num_experts, rows, columns});
        if (!is_gguf(record.format)) { invalid("expert banks require original GGUF blocks: " + name); }
        const auto bytes = file.mapped_bytes().subspan(static_cast<std::size_t>(record.offset),
                                                      static_cast<std::size_t>(record.bytes));
        return {name, record.format, config.num_experts, rows, columns, bytes};
    }

    void bind() {
        const auto& value = config;
        dense("fc.weight", {value.hidden_size, multiply(value.hidden_size, value.target_layers.size())});
        dense("enc.output_norm.weight", {value.hidden_size}, true);
        dense("output_norm.weight", {value.hidden_size}, true);
        dense("markov_w1.weight", {value.vocab_size, value.markov_rank}, false, true);
        dense("markov_w2.weight", {value.vocab_size, value.markov_rank}, false, true);
        if (value.has_confidence_head) {
            dense("conf_proj.weight", {1, add(value.hidden_size, value.markov_rank)}, true);
        }
        blocks.resize(value.num_hidden_layers);
        for (std::uint32_t index = 0; index < value.num_hidden_layers; ++index) {
            const auto prefix = "blk." + std::to_string(index) + ".";
            dense(prefix + "attn_norm.weight", {value.hidden_size}, true);
            dense(prefix + "ffn_norm.weight", {value.hidden_size}, true);
            dense(prefix + "attn_q_a.weight", {value.q_lora_rank, value.hidden_size});
            dense(prefix + "attn_q_b.weight", {multiply(value.num_attention_heads, value.head_dim), value.q_lora_rank});
            dense(prefix + "attn_kv.weight", {value.head_dim, value.hidden_size});
            dense(prefix + "attn_output_a.weight", {multiply(value.o_groups, value.o_lora_rank),
                                                   multiply(value.num_attention_heads, value.head_dim) / value.o_groups});
            dense(prefix + "attn_output_b.weight", {value.hidden_size, multiply(value.o_groups, value.o_lora_rank)});
            dense(prefix + "attn_q_a_norm.weight", {value.q_lora_rank}, true);
            dense(prefix + "attn_kv_a_norm.weight", {value.head_dim}, true);
            dense(prefix + "attn_sinks.weight", {value.num_attention_heads}, true);
            const auto mixes = multiply(value.hc_mult, add(value.hc_mult, 2));
            for (const auto* site : {"hc_attn", "hc_ffn"}) {
                const auto hc = prefix + site;
                dense(hc + "_fn.weight", {mixes, multiply(value.hc_mult, value.hidden_size)}, true);
                dense(hc + "_base.weight", {mixes}, true);
                dense(hc + "_scale.weight", {3}, true);
            }
            dense(prefix + "ffn_gate_inp.weight", {value.num_experts, value.hidden_size}, true);
            dense(prefix + "exp_probs_b.bias", {value.num_experts}, true);
            dense(prefix + "ffn_gate_shexp.weight", {value.intermediate_size, value.hidden_size});
            dense(prefix + "ffn_up_shexp.weight", {value.intermediate_size, value.hidden_size});
            dense(prefix + "ffn_down_shexp.weight", {value.hidden_size, value.intermediate_size});
            auto& moe = blocks[index].moe;
            moe.gate_experts = bank(prefix + "ffn_gate_exps.weight", value.intermediate_size, value.hidden_size);
            moe.up_experts = bank(prefix + "ffn_up_exps.weight", value.intermediate_size, value.hidden_size);
            moe.down_experts = bank(prefix + "ffn_down_exps.weight", value.hidden_size, value.intermediate_size);
        }
    }

    DSparkTensor expert_matrix(const DSparkExpertBank& source, std::uint32_t index) const {
        if (index >= source.experts) { throw std::out_of_range("DSpark expert index"); }
        const auto stride = source.stored_bytes.size() / source.experts;
        const auto bytes = source.stored_bytes.subspan(index * stride, stride);
        return {source.name + "/" + std::to_string(index),
                operand(source.format, {source.rows, source.columns}, bytes.data()), bytes, -1};
    }

    DSparkExpertWeights host_expert(std::uint32_t block, std::uint32_t index) const {
        const auto& source = blocks.at(block).moe;
        return {expert_matrix(source.gate_experts, index), expert_matrix(source.up_experts, index),
                expert_matrix(source.down_experts, index)};
    }

    void select_residency(const DSparkLoadOptions& options) {
        std::set<std::string> names(options.resident_tensors.begin(), options.resident_tensors.end());
        if (options.resident_dense) {
            for (const auto& [name, value] : tensors) { names.insert(name); }
        }
        std::vector<DSparkTensor*> uploads;
        for (const auto& name : names) {
            const auto found = tensors.find(name);
            if (found == tensors.end()) { invalid("unknown resident dense tensor: " + name); }
            uploads.push_back(&found->second);
        }
        for (const auto& id : options.resident_experts) {
            const auto key = std::pair{id.block, id.expert};
            if (!resident_experts.contains(key)) {
                const auto found = resident_experts.emplace(key, host_expert(id.block, id.expert)).first;
                uploads.push_back(&found->second.gate);
                uploads.push_back(&found->second.up);
                uploads.push_back(&found->second.down);
            }
        }
        if (uploads.empty()) { return; }
        for (const auto* upload : uploads) {
            device_size = add(align(device_size, 256), upload->stored_bytes.size());
        }
        if (!options.device || !options.max_device_bytes || device_size > options.max_device_bytes ||
            device_size > std::numeric_limits<std::size_t>::max()) {
            invalid("selected residency exceeds explicit device budget or lacks a device");
        }
        const DeviceGuard guard(options.device->device);
        device_buffer = decltype(device_buffer)(new DeviceBuffer(static_cast<std::size_t>(device_size)),
                                                BufferRelease{options.device->device});
        std::uint64_t offset = 0;
        for (auto* upload : uploads) {
            offset = align(offset, 256);
            device_buffer->copy_from_host(upload->stored_bytes.data(), upload->stored_bytes.size(),
                                          static_cast<std::size_t>(offset));
            const auto* address = static_cast<const std::byte*>(device_buffer->p) + offset;
            upload->weight = operand(upload->weight.qtype, operand_shape(upload->weight), address);
            upload->device = options.device->device;
            offset += upload->stored_bytes.size();
        }
    }

    void bind_blocks() {
        for (std::uint32_t index = 0; index < config.num_hidden_layers; ++index) {
            const auto prefix = "blk." + std::to_string(index) + ".";
            auto get = [&](const char* suffix) { return tensors.at(prefix + suffix); };
            auto& block = blocks[index];
            block.attention_norm = get("attn_norm.weight");
            block.ffn_norm = get("ffn_norm.weight");
            block.attention = {get("attn_q_a.weight"), get("attn_q_b.weight"), get("attn_kv.weight"),
                               get("attn_output_a.weight"), get("attn_output_b.weight"),
                               get("attn_q_a_norm.weight"), get("attn_kv_a_norm.weight"), get("attn_sinks.weight")};
            block.hc_attention = {get("hc_attn_fn.weight"), get("hc_attn_base.weight"), get("hc_attn_scale.weight")};
            block.hc_ffn = {get("hc_ffn_fn.weight"), get("hc_ffn_base.weight"), get("hc_ffn_scale.weight")};
            block.moe.router = get("ffn_gate_inp.weight");
            block.moe.router_bias = get("exp_probs_b.bias");
            block.moe.shared_gate = get("ffn_gate_shexp.weight");
            block.moe.shared_up = get("ffn_up_shexp.weight");
            block.moe.shared_down = get("ffn_down_shexp.weight");
        }
    }
};

DSparkModel::DSparkModel(const std::filesystem::path& path, const DSparkLoadOptions& options)
    : impl_(std::make_unique<Impl>(path, options)) {}

DSparkModel::~DSparkModel() = default;

const DSparkConfig& DSparkModel::config() const noexcept { return impl_->config; }

const DSparkBlockWeights& DSparkModel::block(std::uint32_t index) const { return impl_->blocks.at(index); }

DSparkExpertWeights DSparkModel::expert(std::uint32_t block, std::uint32_t index) const {
    const auto found = impl_->resident_experts.find({block, index});
    return found == impl_->resident_experts.end() ? impl_->host_expert(block, index) : found->second;
}

const DSparkTensor& DSparkModel::tensor(std::string_view name) const {
    const auto found = impl_->tensors.find(name);
    if (found == impl_->tensors.end()) { throw std::out_of_range("DSpark dense tensor: " + std::string(name)); }
    return found->second;
}

const DSparkTensor& DSparkModel::main_proj() const { return tensor("fc.weight"); }
const DSparkTensor& DSparkModel::main_norm() const { return tensor("enc.output_norm.weight"); }
const DSparkTensor& DSparkModel::output_norm() const { return tensor("output_norm.weight"); }
const DSparkTensor& DSparkModel::confidence() const { return tensor("conf_proj.weight"); }
const DSparkTensor& DSparkModel::markov_first() const { return tensor("markov_w1.weight"); }
const DSparkTensor& DSparkModel::markov_second() const { return tensor("markov_w2.weight"); }
std::uint64_t DSparkModel::mapped_bytes() const noexcept { return impl_->file.mapped_bytes().size(); }
std::uint64_t DSparkModel::header_bytes() const noexcept { return impl_->header_size; }
std::uint64_t DSparkModel::device_bytes() const noexcept { return impl_->device_size; }
std::uint64_t DSparkModel::expert_device_bytes() const noexcept { return impl_->expert_size; }
int DSparkModel::expert_device() const noexcept { return impl_->expert_device_id; }
std::uint64_t DSparkModel::host_resident_bytes() const noexcept {
    return impl_->host_residency ? impl_->host_residency->bytes() : 0;
}

}

