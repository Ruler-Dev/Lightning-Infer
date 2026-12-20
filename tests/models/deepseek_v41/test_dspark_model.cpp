#include "models/deepseek_v41/dspark_model.h"

#include "artifact/schema.h"
#include "core/host_memory.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

using infernix::artifact::Json;
using namespace infernix::models::deepseek_v41;
using Bytes = std::vector<std::byte>;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try { callback(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid DSpark input accepted");
}

template <class Value>
void append(Bytes& bytes, Value value) {
    static_assert(std::endian::native == std::endian::little);
    const auto offset = bytes.size();
    bytes.resize(offset + sizeof(value));
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

template <class Value>
void overwrite(Bytes& bytes, std::size_t offset, Value value) {
    require(offset + sizeof(value) <= bytes.size(), "fixture overwrite exceeds file");
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

void text(Bytes& bytes, const std::string& value) {
    append(bytes, static_cast<std::uint64_t>(value.size()));
    const auto* begin = reinterpret_cast<const std::byte*>(value.data());
    bytes.insert(bytes.end(), begin, begin + value.size());
}

std::uint32_t metadata_type(const Json& value) {
    if (value.is_boolean()) { return 7; }
    if (value.is_string()) { return 8; }
    if (value.is_array()) { return 9; }
    if (value.is_number_float()) { return 6; }
    if (value.is_number_unsigned()) {
        return value.get<std::uint64_t>() > std::numeric_limits<std::uint32_t>::max() ? 10 : 4;
    }
    if (value.is_number_integer()) { return 11; }
    throw std::runtime_error("unsupported fixture metadata");
}

void metadata_value(Bytes& bytes, const Json& value) {
    switch (metadata_type(value)) {
    case 4: append(bytes, value.get<std::uint32_t>()); return;
    case 6: append(bytes, value.get<float>()); return;
    case 7: append(bytes, static_cast<std::uint8_t>(value.get<bool>())); return;
    case 8: text(bytes, value.get<std::string>()); return;
    case 9: {
        const auto type = value.empty() ? 4U : metadata_type(value.front());
        append(bytes, type);
        append(bytes, static_cast<std::uint64_t>(value.size()));
        for (const auto& item : value) {
            require(metadata_type(item) == type, "heterogeneous fixture array");
            metadata_value(bytes, item);
        }
        return;
    }
    case 10: append(bytes, value.get<std::uint64_t>()); return;
    case 11: append(bytes, value.get<std::int64_t>()); return;
    default: throw std::runtime_error("fixture metadata type mismatch");
    }
}

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::uint32_t type = 0;
};

std::size_t tensor_bytes(const TensorSpec& tensor) {
    const auto columns = tensor.shape.back();
    std::uint64_t rows = 1;
    for (std::size_t axis = 0; axis + 1 < tensor.shape.size(); ++axis) { rows *= tensor.shape[axis]; }
    switch (tensor.type) {
    case 0: return static_cast<std::size_t>(rows * columns * 4);
    case 30: return static_cast<std::size_t>(rows * columns * 2);
    case 8:
    case 39:
        require(columns % 32 == 0, "fixture quantized row is incomplete");
        return static_cast<std::size_t>(rows * columns / 32 * (tensor.type == 8 ? 34 : 17));
    default: throw std::runtime_error("unsupported fixture tensor type");
    }
}

struct Encoded {
    Bytes bytes;
    std::size_t header_bytes = 0;
    std::map<std::string, std::size_t> offset_fields;
    std::map<std::string, std::size_t> type_fields;
    std::map<std::string, std::size_t> dimension_fields;
    std::map<std::string, std::pair<std::size_t, std::size_t>> extents;
};

struct Fixture {
    std::map<std::string, Json> metadata;
    std::vector<TensorSpec> tensors;

    explicit Fixture(std::uint32_t blocks = 3, std::uint32_t experts = 128,
                     std::vector<std::uint32_t> targets = {37, 38, 39}) {
        metadata = {
            {"general.architecture", "dflash"}, {"general.alignment", 32U},
            {"general.name", "bounded CPU fixture"},
            {"dflash.block_count", blocks}, {"dflash.embedding_length", 32U},
            {"dflash.feed_forward_length", 32U}, {"dflash.expert_feed_forward_length", 32U},
            {"dflash.attention.head_count", 2U}, {"dflash.attention.head_count_kv", 1U},
            {"dflash.attention.key_length", 32U}, {"dflash.attention.value_length", 32U},
            {"dflash.rope.dimension_count", 8U}, {"dflash.attention.q_lora_rank", 32U},
            {"dflash.attention.output_lora_rank", 16U}, {"dflash.attention.output_group_count", 2U},
            {"dflash.attention.sliding_window", 128U}, {"dflash.context_length", 4096U},
            {"dflash.expert_count", experts}, {"dflash.expert_used_count", 3U},
            {"dflash.expert_shared_count", 1U}, {"dflash.block_size", 5U},
            {"dflash.hyper_connection.count", 4U}, {"dflash.hyper_connection.sinkhorn_iterations", 20U},
            {"dflash.attention.layer_norm_rms_epsilon", 1.0e-20},
            {"dflash.hyper_connection.epsilon", 1.0e-6}, {"dflash.rope.freq_base", 10000.0},
            {"dflash.expert_weights_scale", 1.5}, {"dflash.expert_weights_norm", true},
            {"dflash.expert_gating_func", 4U}, {"dflash.sample_from_anchor", true},
            {"dflash.has_confidence_head", true}, {"dflash.hyper_connection.single_pass", true},
            {"dflash.target_layers", targets}, {"tokenizer.ggml.mask_token_id", 7U},
            {"tokenizer.ggml.token_type", std::vector<std::uint32_t>(64, 1U)}
        };
        metadata["dflash.attention.compress_ratios"] = std::vector<std::uint32_t>(blocks, 0U);
        metadata["dflash.swiglu_clamp_exp"] = std::vector<float>(blocks, 10.0F);
        metadata["dflash.swiglu_clamp_shexp"] = std::vector<float>(blocks, 9.0F);
        auto vocabulary = Json::array();
        for (std::uint32_t index = 0; index < 64; ++index) {
            vocabulary.push_back("token_" + std::to_string(index));
        }
        metadata["tokenizer.ggml.tokens"] = std::move(vocabulary);
        auto add = [&](std::string name, std::vector<std::uint64_t> shape, std::uint32_t type = 0) {
            tensors.push_back({std::move(name), std::move(shape), type});
        };
        add("fc.weight", {32, targets.size() * 32}, 8);
        add("enc.output_norm.weight", {32});
        add("output_norm.weight", {32});
        add("conf_proj.weight", {1, 48});
        add("markov_w1.weight", {64, 16}, 30);
        add("markov_w2.weight", {64, 16}, 30);
        for (std::uint32_t index = 0; index < blocks; ++index) {
            const auto prefix = "blk." + std::to_string(index) + ".";
            add(prefix + "attn_norm.weight", {32});
            add(prefix + "ffn_norm.weight", {32});
            add(prefix + "attn_q_a.weight", {32, 32}, 8);
            add(prefix + "attn_q_b.weight", {64, 32}, 8);
            add(prefix + "attn_kv.weight", {32, 32}, 8);
            add(prefix + "attn_output_a.weight", {32, 32}, 8);
            add(prefix + "attn_output_b.weight", {32, 32}, 8);
            add(prefix + "attn_q_a_norm.weight", {32});
            add(prefix + "attn_kv_a_norm.weight", {32});
            add(prefix + "attn_sinks.weight", {2});
            for (const auto* site : {"hc_attn", "hc_ffn"}) {
                add(prefix + site + "_fn.weight", {24, 128});
                add(prefix + site + "_base.weight", {24});
                add(prefix + site + "_scale.weight", {3});
            }
            add(prefix + "ffn_gate_inp.weight", {experts, 32});
            add(prefix + "exp_probs_b.bias", {experts});
            add(prefix + "ffn_gate_shexp.weight", {32, 32}, 8);
            add(prefix + "ffn_up_shexp.weight", {32, 32}, 8);
            add(prefix + "ffn_down_shexp.weight", {32, 32}, 8);
            add(prefix + "ffn_gate_exps.weight", {experts, 32, 32}, 8);
            add(prefix + "ffn_up_exps.weight", {experts, 32, 32}, 39);
            add(prefix + "ffn_down_exps.weight", {experts, 32, 32}, 39);
        }
    }

    Encoded encode() const {
        Encoded result;
        auto& bytes = result.bytes;
        append(bytes, std::uint32_t{0x46554747});
        append(bytes, std::uint32_t{3});
        append(bytes, static_cast<std::uint64_t>(tensors.size()));
        append(bytes, static_cast<std::uint64_t>(metadata.size()));
        for (const auto& [key, value] : metadata) {
            text(bytes, key);
            append(bytes, metadata_type(value));
            metadata_value(bytes, value);
        }
        std::size_t payload_size = 0;
        std::vector<std::pair<std::size_t, std::size_t>> payload_extents;
        for (const auto& tensor : tensors) {
            payload_size = (payload_size + 31) / 32 * 32;
            text(bytes, tensor.name);
            append(bytes, static_cast<std::uint32_t>(tensor.shape.size()));
            result.dimension_fields[tensor.name] = bytes.size();
            for (auto axis = tensor.shape.rbegin(); axis != tensor.shape.rend(); ++axis) { append(bytes, *axis); }
            result.type_fields[tensor.name] = bytes.size();
            append(bytes, tensor.type);
            result.offset_fields[tensor.name] = bytes.size();
            append(bytes, static_cast<std::uint64_t>(payload_size));
            const auto size = tensor_bytes(tensor);
            result.extents[tensor.name] = {payload_size, size};
            payload_extents.emplace_back(payload_size, size);
            payload_size += size;
        }
        result.header_bytes = bytes.size();
        const auto data_offset = (bytes.size() + 31) / 32 * 32;
        bytes.resize(data_offset + payload_size);
        require(bytes.size() < 4 * 1024 * 1024, "CPU fixture exceeds bounded size");
        for (std::size_t index = 0; index < tensors.size(); ++index) {
            auto [offset, size] = payload_extents[index];
            offset += data_offset;
            result.extents[tensors[index].name] = {offset, size};
            for (std::size_t position = 0; position < size; ++position) {
                bytes[offset + position] = static_cast<std::byte>((index * 19 + position * 7) % 251);
            }
        }
        return result;
    }
};

class TemporaryFile {
public:
    explicit TemporaryFile(const Bytes& bytes) {
        static std::atomic<std::uint64_t> sequence{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
               ("infernix-dspark-cpu-" + std::to_string(stamp) + "-" +
                std::to_string(sequence.fetch_add(1)) + ".gguf");
        require(!std::filesystem::exists(path), "temporary fixture already exists");
        std::ofstream output(path, std::ios::binary);
        require(bool(output), "cannot open temporary DSpark fixture");
        output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        output.close();
        require(bool(output), "cannot write temporary DSpark fixture");
    }

    ~TemporaryFile() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }

    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;
    std::filesystem::path path;
};

void bad_bytes(const Bytes& bytes) {
    const TemporaryFile file(bytes);
    rejects([&] { DSparkModel rejected(file.path); });
}

void bad_fixture(const Fixture& fixture) { bad_bytes(fixture.encode().bytes); }

void check_expert(const DSparkTensor& tensor, const Encoded& encoded, const std::string& bank,
                  std::uint32_t expert, std::uint32_t count, infernix::QType type) {
    const auto [offset, bytes] = encoded.extents.at(bank);
    const auto stride = bytes / count;
    require(tensor.stored_bytes.size() == stride && tensor.weight.payload_bytes == stride,
            "expert operand does not cover exactly one stored expert");
    require(tensor.weight.qtype == type && tensor.weight.layout == infernix::QuantLayout::GgufBlocks &&
            tensor.weight.n == 32 && tensor.weight.k == 32 && tensor.weight.group_size == 32,
            "expert native operand geometry or quantization changed");
    require(tensor.device == -1 && tensor.weight.qdata == tensor.stored_bytes.data() &&
            tensor.weight.payload == tensor.stored_bytes.data(), "host expert pointer does not own its slice");
    require(std::equal(tensor.stored_bytes.begin(), tensor.stored_bytes.end(),
                       encoded.bytes.begin() + offset + expert * stride), "quantized expert bytes changed");
}

void test_host_residency_budget() {
    constexpr std::uint64_t gib = 1ULL << 30;
    constexpr std::uint64_t page = 4096;
    constexpr auto unlimited = std::numeric_limits<std::uint64_t>::max();
    DSparkLoadOptions options;
    require(options.required_host_resident_bytes(0, 0, 0) == 0,
            "default host loading requests an OS lock");
    options.host_residency = DSparkHostResidency::Required;
    rejects([&] { (void)options.required_host_resident_bytes(page, page, unlimited); });
    options.max_host_resident_bytes = 8 * gib;
    require(options.required_host_resident_bytes(7'976'914'240ULL, page, 16 * gib) ==
                7'976'914'944ULL, "checkpoint mapping accounting is not page rounded");
    require(options.required_host_resident_bytes(8 * gib, page, 12 * gib) == 8 * gib,
            "exact 8 GiB host cap or exact headroom threshold rejected");
    rejects([&] { (void)options.required_host_resident_bytes(8 * gib + 1, page, unlimited); });
    rejects([&] { (void)options.required_host_resident_bytes(8 * gib, page, 12 * gib - 1); });
    rejects([&] { (void)options.required_host_resident_bytes(0, page, unlimited); });
    rejects([&] { (void)options.required_host_resident_bytes(page, 0, unlimited); });
    rejects([&] { (void)options.required_host_resident_bytes(page, 3, unlimited); });
    rejects([&] { (void)options.required_host_resident_bytes(unlimited, page, unlimited); });
    options.max_host_resident_bytes = page + 1;
    rejects([&] { (void)options.required_host_resident_bytes(page + 1, page, unlimited); });
    options.max_host_resident_bytes = 2 * page;
    require(options.required_host_resident_bytes(page + 1, page, 4 * gib + 2 * page) ==
                2 * page, "partial final page was not included in the host lock budget");
    rejects([&] { (void)options.required_host_resident_bytes(page + 1, page,
                                                           4 * gib + 2 * page - 1); });
    rejects([&] { (void)options.required_host_resident_bytes(page, page, page - 1); });
    options.max_host_resident_bytes = 8 * gib + 1;
    rejects([&] { (void)options.required_host_resident_bytes(page, page, unlimited); });
    options.max_host_resident_bytes = 8 * gib;
    options.min_host_headroom_bytes = 4 * gib - 1;
    rejects([&] { (void)options.required_host_resident_bytes(page, page, unlimited); });
    options.min_host_headroom_bytes = unlimited;
    rejects([&] { (void)options.required_host_resident_bytes(page, page, unlimited); });
    options.host_residency = static_cast<DSparkHostResidency>(99);
    rejects([&] { (void)options.required_host_resident_bytes(page, page, unlimited); });
}

bool test_host_residency(bool require_host_residency) {
    const auto encoded = Fixture{}.encode();
    require(encoded.bytes.size() < (4ULL << 20), "host residency fixture exceeds 4 MiB");
    const TemporaryFile file(encoded.bytes);
    DSparkLoadOptions options;
    options.host_residency = DSparkHostResidency::Required;
    options.max_host_resident_bytes = 1;
    rejects([&] { DSparkModel rejected(file.path, options); });
    options.max_host_resident_bytes = 8ULL << 30;
    options.min_host_headroom_bytes = std::numeric_limits<std::uint64_t>::max();
    rejects([&] { DSparkModel rejected(file.path, options); });
    options.min_host_headroom_bytes = 4ULL << 30;
    const auto available = infernix::host_memory_snapshot().available_physical;
    if (available < (5ULL << 30)) {
        std::cout << "SKIP HOST_RESIDENCY available_bytes=" << available
                  << " minimum_bytes=" << (5ULL << 30) << '\n';
        return false;
    }
#ifdef _WIN32
    SIZE_T original_minimum = 0, original_maximum = 0;
    DWORD original_flags = 0;
    require(::GetProcessWorkingSetSizeEx(::GetCurrentProcess(), &original_minimum,
                                         &original_maximum, &original_flags) != FALSE,
            "cannot capture original working-set quota");
    const auto quota_restored = [&] {
        SIZE_T minimum = 0, maximum = 0;
        DWORD flags = 0;
        require(::GetProcessWorkingSetSizeEx(::GetCurrentProcess(), &minimum, &maximum,
                                             &flags) != FALSE,
                "cannot inspect restored working-set quota");
        require(minimum == original_minimum && maximum == original_maximum &&
                    flags == original_flags, "host lock leaked a working-set quota change");
    };
#endif
    std::uint64_t locked_bytes = 0;
    std::uint64_t mapped_bytes = 0;
    try {
        auto first = std::make_unique<DSparkModel>(file.path, options);
        auto second = std::make_unique<DSparkModel>(file.path, options);
        require(first->host_resident_bytes() >= first->mapped_bytes() &&
                    first->host_resident_bytes() <= options.max_host_resident_bytes,
                "required host lock silently returned pageable weights");
        require(first->host_resident_bytes() == second->host_resident_bytes(),
                "identical mappings have different residency accounting");
#ifdef _WIN32
        SYSTEM_INFO info{};
        ::GetSystemInfo(&info);
        const auto expected = (first->mapped_bytes() + info.dwPageSize - 1) /
                              info.dwPageSize * info.dwPageSize;
        require(first->host_resident_bytes() == expected,
                "OS residency meter does not count exactly the mapped pages");
#endif
        require(first->device_bytes() == 0 && second->device_bytes() == 0,
                "host lock unexpectedly allocated GPU memory");
        locked_bytes = first->host_resident_bytes();
        mapped_bytes = first->mapped_bytes();
        const auto& tensor = second->markov_first();
        const auto [offset, size] = encoded.extents.at(tensor.name);
        require(tensor.weight.qdata == tensor.stored_bytes.data() &&
                    tensor.stored_bytes.size() == size &&
                    std::equal(tensor.stored_bytes.begin(), tensor.stored_bytes.end(),
                               encoded.bytes.begin() + offset),
                "OS host lock replaced or altered the readonly weight bytes");
        first.reset();
        require(second->host_resident_bytes() >= second->mapped_bytes(),
                "out-of-order release lost the remaining mapping lock");
#ifdef _WIN32
        SIZE_T remaining_minimum = 0, remaining_maximum = 0;
        DWORD remaining_flags = 0;
        require(::GetProcessWorkingSetSizeEx(::GetCurrentProcess(), &remaining_minimum,
                                             &remaining_maximum, &remaining_flags) != FALSE &&
                    remaining_minimum > original_minimum &&
                    remaining_minimum >= second->host_resident_bytes(),
                "out-of-order release restored quota while another mapping is locked");
#endif
        second.reset();
#ifdef _WIN32
        quota_restored();
#endif
        options.resident_dense = true;
        bool dense_rejected = false;
        try {
            DSparkModel rejected(file.path, options);
        } catch (const std::invalid_argument& error) {
            require(std::string_view(error.what()).find("selected residency exceeds explicit device "
                                                       "budget or lacks a device") !=
                        std::string_view::npos,
                    "post-lock rejection did not reach device residency validation");
            dense_rejected = true;
        }
        require(dense_rejected, "post-lock invalid device residency was accepted");
#ifdef _WIN32
        quota_restored();
#endif
    } catch (const std::runtime_error& error) {
#ifdef _WIN32
        quota_restored();
#endif
        if (require_host_residency) { throw; }
        require(std::string_view(error.what()).starts_with("DSpark host residency:"),
                "unexpected failure during bounded OS residency test");
        std::cout << "SKIP HOST_RESIDENCY OS lock request rejected: " << error.what() << '\n';
        return false;
    }
    std::cout << "HOST_RESIDENCY_LOCKED bytes=" << locked_bytes
              << " mapped=" << mapped_bytes << '\n';
    return true;
}

void test_loader() {
    static_assert(!std::is_copy_constructible_v<DSparkModel>);
    static_assert(!std::is_move_constructible_v<DSparkModel>);
    const auto encoded = Fixture{}.encode();
    const TemporaryFile file(encoded.bytes);
    const DSparkModel model(file.path);
    const auto& config = model.config();
    require(config.num_hidden_layers == 3 && config.num_experts == 128 && config.experts_per_token == 3 &&
            config.block_size == 5 && config.target_layers == std::vector<std::uint32_t>{37, 38, 39},
            "release block/expert/tap configuration changed");
    require(config.vocab_size == 64 && config.markov_rank == 16 && config.noise_token_id == 7 &&
            config.sample_from_anchor && config.hc_single_pass && config.has_confidence_head,
            "derived configuration or flags changed");
    require(config.swiglu_clamp_exp == std::vector<float>(3, 10.0F) &&
            config.swiglu_clamp_shexp == std::vector<float>(3, 9.0F), "per-block clamps changed");
    require(model.header_bytes() == encoded.header_bytes && model.mapped_bytes() == encoded.bytes.size() &&
            model.device_bytes() == 0 && model.host_resident_bytes() == 0,
            "default host loading allocated device storage, locked pages or changed extents");
    require(model.main_proj().weight.n == 32 && model.main_proj().weight.k == 96 &&
            model.main_proj().weight.qtype == infernix::QType::GGUF_Q8_0,
            "main projection did not bind concatenated taps");
    for (const auto* tensor : {&model.main_proj(), &model.main_norm(), &model.output_norm(),
                               &model.confidence(), &model.markov_first(), &model.markov_second()}) {
        const auto [offset, size] = encoded.extents.at(tensor->name);
        require(!tensor->device_resident() && tensor->stored_bytes.size() == size &&
                tensor->weight.qdata == tensor->stored_bytes.data() &&
                std::equal(tensor->stored_bytes.begin(), tensor->stored_bytes.end(),
                           encoded.bytes.begin() + offset), "global stored bytes changed");
    }
    require(model.main_norm().tensor().ne[0] == 32 && model.output_norm().tensor().ne[0] == 32 &&
            model.confidence().tensor().ne[0] == 48, "global direct tensor shape changed");
    require(model.markov_first().name == "markov_w1.weight" && model.markov_second().name == "markov_w2.weight" &&
            model.markov_first().tensor().ne[0] == 16 && model.markov_first().tensor().ne[1] == 64 &&
            model.markov_first().tensor().dtype == infernix::DType::BF16,
            "Markov embedding/head binding or native strides changed");
    for (std::uint32_t block = 0; block < 3; ++block) {
        const auto& weights = model.block(block);
        require(weights.attention.query_b.weight.n == 64 && weights.attention.query_a.weight.k == 32 &&
                weights.attention.output_a.weight.n == 32 && weights.attention.output_b.weight.k == 32 &&
                weights.attention.kv.weight.n == 32 && weights.attention.sinks.weight.shape[0] == 2,
                "attention weights bound to incorrect roles");
        require(weights.hc_attention.fn.tensor().ne[0] == 128 &&
                weights.hc_attention.fn.tensor().ne[1] == 24 && weights.hc_ffn.base.tensor().ne[0] == 24 &&
                weights.hc_ffn.scale.tensor().ne[0] == 3, "HC matrix axes changed");
        require(weights.moe.router.tensor().ne[0] == 32 && weights.moe.router.tensor().ne[1] == 128 &&
                weights.moe.router_bias.tensor().ne[0] == 128 &&
                weights.moe.shared_gate.weight.qtype == infernix::QType::GGUF_Q8_0,
                "MoE bindings changed");
        for (const auto index : {0U, 1U, 127U}) {
            const auto expert = model.expert(block, index);
            const auto prefix = "blk." + std::to_string(block) + ".";
            check_expert(expert.gate, encoded, prefix + "ffn_gate_exps.weight", index, 128, infernix::QType::GGUF_Q8_0);
            check_expert(expert.up, encoded, prefix + "ffn_up_exps.weight", index, 128, infernix::QType::GGUF_MXFP4);
            check_expert(expert.down, encoded, prefix + "ffn_down_exps.weight", index, 128, infernix::QType::GGUF_MXFP4);
        }
    }
    rejects([&] { (void)model.block(3); });
    rejects([&] { (void)model.expert(0, 128); });
    rejects([&] { (void)model.expert(3, 0); });
    rejects([&] { (void)model.tensor("missing.weight"); });
    rejects([&] { (void)model.main_proj().tensor(); });
    rejects([&] { (void)model.tensor("blk.0.ffn_gate_exps.weight"); });
    DSparkLoadOptions options;
    options.resident_dense = true;
    rejects([&] { DSparkModel rejected(file.path, options); });
    options = {};
    options.resident_tensors = {"not_a_tensor"};
    rejects([&] { DSparkModel rejected(file.path, options); });
    options.resident_tensors = {"blk.0.ffn_gate_exps.weight"};
    rejects([&] { DSparkModel rejected(file.path, options); });
    options = {};
    options.resident_experts = {{0, 128}};
    rejects([&] { DSparkModel rejected(file.path, options); });
    options.resident_experts = {{3, 0}};
    rejects([&] { DSparkModel rejected(file.path, options); });
    options.resident_experts = {{0, 0}};
    options.max_device_bytes = 1;
    rejects([&] { DSparkModel rejected(file.path, options); });
}

void test_geometry_variation() {
    Fixture fixture(2, 5, {1, 7});
    fixture.metadata["dflash.expert_used_count"] = 2U;
    fixture.metadata["dflash.noise_token_id"] = 9U;
    fixture.metadata.erase("tokenizer.ggml.mask_token_id");
    fixture.metadata["dflash.sample_from_anchor"] = false;
    fixture.metadata["dflash.has_confidence_head"] = false;
    std::erase_if(fixture.tensors, [](const TensorSpec& tensor) { return tensor.name == "conf_proj.weight"; });
    const TemporaryFile file(fixture.encode().bytes);
    const DSparkModel model(file.path);
    require(model.config().num_hidden_layers == 2 && model.config().num_experts == 5 &&
            model.config().experts_per_token == 2 && model.config().noise_token_id == 9 &&
            model.config().target_layers == std::vector<std::uint32_t>{1, 7} &&
            model.main_proj().weight.k == 64 && !model.config().sample_from_anchor,
            "loader hardcoded a checkpoint geometry or token");
    require(model.expert(1, 4).up.stored_bytes.size() == 544, "variant expert slicing changed");
    rejects([&] { (void)model.confidence(); });
}

void test_rejections() {
    const Fixture original;
    const auto metadata_bad = [&](const std::string& key, Json value) {
        auto fixture = original;
        fixture.metadata[key] = std::move(value);
        bad_fixture(fixture);
    };
    metadata_bad("general.architecture", "deepseek4");
    metadata_bad("general.alignment", 3U);
    metadata_bad("dflash.block_count", std::uint64_t{1} << 32);
    metadata_bad("dflash.embedding_length", 0U);
    metadata_bad("dflash.embedding_length", 1073741824U);
    metadata_bad("dflash.expert_used_count", 129U);
    metadata_bad("dflash.expert_used_count", -1);
    metadata_bad("dflash.expert_weights_norm", 1U);
    metadata_bad("dflash.expert_gating_func", 1U);
    metadata_bad("dflash.hyper_connection.single_pass", false);
    metadata_bad("dflash.attention.head_count_kv", 2U);
    metadata_bad("dflash.attention.output_group_count", 3U);
    metadata_bad("dflash.attention.value_length", 64U);
    metadata_bad("dflash.target_layers", Json::array({37U, 37U, 39U}));
    metadata_bad("dflash.swiglu_clamp_exp", Json::array({10.0}));
    metadata_bad("dflash.swiglu_clamp_shexp", Json::array({10.0, -1.0, 10.0}));
    metadata_bad("dflash.attention.compress_ratios", Json::array({0U, 1U, 0U}));
    metadata_bad("dflash.attention.layer_norm_rms_epsilon", std::numeric_limits<float>::infinity());
    metadata_bad("tokenizer.ggml.mask_token_id", 64U);
    metadata_bad("dflash.noise_token_id", 8U);
    metadata_bad("tokenizer.ggml.tokens", Json::array({"one", "two"}));
    auto fixture = original;
    fixture.metadata.erase("tokenizer.ggml.mask_token_id");
    bad_fixture(fixture);
    fixture = original;
    fixture.tensors.erase(fixture.tensors.begin());
    bad_fixture(fixture);
    fixture = original;
    fixture.tensors.push_back(fixture.tensors.front());
    bad_fixture(fixture);
    fixture = original;
    fixture.tensors.push_back({"unbound.weight", {32}, 0});
    bad_fixture(fixture);
    fixture = original;
    for (auto& tensor : fixture.tensors) {
        if (tensor.name == "blk.0.attn_norm.weight") { tensor.type = 30; }
    }
    bad_fixture(fixture);
    fixture = original;
    for (auto& tensor : fixture.tensors) {
        if (tensor.name == "blk.1.ffn_up_exps.weight") { tensor.shape[0] = 127; }
    }
    bad_fixture(fixture);
    const auto encoded = original.encode();
    auto bytes = encoded.bytes;
    overwrite(bytes, 4, std::uint32_t{2});
    bad_bytes(bytes);
    bytes = encoded.bytes;
    overwrite(bytes, 8, std::numeric_limits<std::uint64_t>::max());
    bad_bytes(bytes);
    bytes = encoded.bytes;
    overwrite(bytes, 16, std::uint64_t{65537});
    bad_bytes(bytes);
    bytes = encoded.bytes;
    overwrite(bytes, 24, std::uint64_t{1} << 62);
    bad_bytes(bytes);
    bytes = encoded.bytes;
    overwrite(bytes, encoded.offset_fields.at("blk.0.attn_q_a.weight"), std::uint64_t{1});
    bad_bytes(bytes);
    bytes = encoded.bytes;
    overwrite(bytes, encoded.offset_fields.at("blk.0.attn_q_a.weight"), std::uint64_t{0});
    bad_bytes(bytes);
    bytes = encoded.bytes;
    overwrite(bytes, encoded.offset_fields.at("blk.0.attn_q_a.weight"),
              std::numeric_limits<std::uint64_t>::max() - 31);
    bad_bytes(bytes);
    bytes = encoded.bytes;
    overwrite(bytes, encoded.type_fields.at("blk.0.attn_q_a.weight"), std::uint32_t{999});
    bad_bytes(bytes);
    bytes = encoded.bytes;
    overwrite(bytes, encoded.dimension_fields.at("blk.0.attn_q_a.weight"), std::uint64_t{33});
    bad_bytes(bytes);
    bytes = encoded.bytes;
    bytes.resize(bytes.size() - 1);
    bad_bytes(bytes);
    bytes.assign(encoded.bytes.begin(), encoded.bytes.begin() + 20);
    bad_bytes(bytes);
}

}

int main(int argc, char** argv) {
    try {
        bool require_host_residency = false;
        for (int index = 1; index < argc; ++index) {
            if (std::string_view(argv[index]) != "--require-host-residency") {
                throw std::invalid_argument("unknown DSpark model test option: " +
                                            std::string(argv[index]));
            }
            require_host_residency = true;
        }
        test_loader();
        test_host_residency_budget();
        test_geometry_variation();
        test_rejections();
        const auto host_locked = test_host_residency(require_host_residency);
        if (require_host_residency && !host_locked) { return 77; }
        std::cout << "DSpark model CPU tests passed; host residency "
                  << (host_locked ? "LOCKED" : "SKIP") << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

