#include "models/deepseek_v41/dspark_program.h"
#include "artifact/schema.h"
#include "core/arena.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/block_float_round.h"
#include "infernix/ops/manifold_hyper_connection.h"
#include "infernix/ops/moe_gates.h"
#include "infernix/ops/rotary_tail.h"
#include "infernix/ops/sparse_mqa.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

namespace {

using Bytes = std::vector<std::byte>;
using Json = artifact::Json;
using Row = std::vector<float>;
using Matrix = std::vector<Row>;
constexpr int hidden = 256, vocabulary = 64, streams = 4, block_tokens = 5;
constexpr int heads = 2, head_width = 32, rank = 32, experts = 128, window = 128;
constexpr float norm_epsilon = 1e-5F, hc_epsilon = 1e-6F;
constexpr double confidence_logit_budget = 1.2e-3;
constexpr double confidence_absolute_budget = confidence_logit_budget / 4;
constexpr std::size_t file_limit = 32ULL << 20;

void require(bool value, const std::string& message) {
    if (!value) { throw std::runtime_error(message); }
}

template<class Value>
void append(Bytes& output, Value value) {
    const auto offset = output.size();
    output.resize(offset + sizeof(Value));
    std::memcpy(output.data() + offset, &value, sizeof(Value));
}

void text(Bytes& output, const std::string& value) {
    append(output, std::uint64_t(value.size()));
    const auto* data = reinterpret_cast<const std::byte*>(value.data());
    output.insert(output.end(), data, data + value.size());
}

std::uint16_t bf16_bits(float value) {
    auto bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

float bf16(float value) {
    return std::bit_cast<float>(std::uint32_t(bf16_bits(value)) << 16);
}

std::uint32_t hash(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

struct StoredTensor {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::uint32_t type;
    Bytes bytes;
    Row decoded;
};

enum class Fill { Pattern, Norm, Base, Scale, Bias, Confidence, Zero };

StoredTensor tensor(std::string name, std::vector<std::uint64_t> shape, std::uint32_t type,
                    std::uint32_t seed, Fill fill = Fill::Pattern) {
    StoredTensor result{std::move(name), std::move(shape), type, {}, {}};
    const auto count = std::accumulate(result.shape.begin(), result.shape.end(),
                                      std::uint64_t{1}, std::multiplies<>());
    require(count <= 10ULL * 1024 * 1024, "synthetic tensor exceeds element bound");
    if (fill != Fill::Zero) { result.decoded.resize(static_cast<std::size_t>(count)); }
    const auto columns = result.shape.back();
    if (type == 0 || type == 30) {
        for (std::size_t index = 0; index < count; ++index) {
            const int pattern = int(hash(seed + std::uint32_t(index)) % 33) - 16;
            float value = float(pattern) / (type == 30 ? 32 : 4096);
            if (fill == Fill::Norm) { value = 1 + float(int(index % 7) - 3) / 64; }
            if (fill == Fill::Scale) { value = std::array{0.5F, 0.25F, 0.125F}[index]; }
            if (fill == Fill::Base) {
                value = index < 8 ? float(int(index % 4) - 2) / 4 :
                    (index % 5 == 3 ? 0.5F : -0.25F);
            }
            if (fill == Fill::Bias) {
                value = float(int(hash(seed + std::uint32_t(index)) % 17) - 8) / 2048;
            }
            if (fill == Fill::Confidence) { value = float(pattern) / 128; }
            if (fill == Fill::Zero) { value = 0; }
            if (type == 30) { value = bf16(value); append(result.bytes, bf16_bits(value)); }
            else { append(result.bytes, value); }
            if (!result.decoded.empty()) { result.decoded[index] = value; }
        }
    } else {
        require((type == 8 || type == 39) && columns % 32 == 0,
                "fixture requires original complete Q8_0/MXFP4 blocks");
        constexpr std::array<float, 16> fp4{0, 0.5F, 1, 1.5F, 2, 3, 4, 6,
                                           0, -0.5F, -1, -1.5F, -2, -3, -4, -6};
        for (std::size_t begin = 0; begin < count; begin += 32) {
            if (type == 8) {
                append(result.bytes, std::uint16_t{0x2400});
                for (std::size_t lane = 0; lane < 32; ++lane) {
                    const auto code = fill == Fill::Zero ? 0 :
                        int(hash(seed + std::uint32_t(begin + lane)) % 7) - 3;
                    append(result.bytes, static_cast<std::int8_t>(code));
                    if (!result.decoded.empty()) { result.decoded[begin + lane] = float(code) / 64; }
                }
            } else {
                append(result.bytes, std::uint8_t{122});
                for (std::size_t lane = 0; lane < 16; ++lane) {
                    const auto low = fill == Fill::Zero ? 0U : hash(seed + std::uint32_t(begin + lane)) % 16;
                    const auto high = fill == Fill::Zero ? 0U : hash(seed + std::uint32_t(begin + lane + 16)) % 16;
                    append(result.bytes, static_cast<std::uint8_t>(low | (high << 4)));
                    if (!result.decoded.empty()) {
                        result.decoded[begin + lane] = fp4[low] / 32;
                        result.decoded[begin + lane + 16] = fp4[high] / 32;
                    }
                }
            }
        }
    }
    return result;
}


std::uint32_t metadata_type(const Json& value) {
    if (value.is_boolean()) { return 7; }
    if (value.is_string()) { return 8; }
    if (value.is_array()) { return 9; }
    if (value.is_number_float()) { return 6; }
    return 4;
}

void metadata_value(Bytes& output, const Json& value) {
    switch (metadata_type(value)) {
    case 4: append(output, value.get<std::uint32_t>()); break;
    case 6: append(output, value.get<float>()); break;
    case 7: append(output, std::uint8_t(value.get<bool>())); break;
    case 8: text(output, value.get<std::string>()); break;
    case 9:
        append(output, value.empty() ? 4U : metadata_type(value.front()));
        append(output, std::uint64_t(value.size()));
        for (const auto& item : value) { metadata_value(output, item); }
        break;
    default: throw std::runtime_error("unsupported fixture metadata");
    }
}

struct Gguf {
    Bytes bytes;
    std::size_t header_bytes;
    std::map<std::string, std::size_t> offsets;
};

Gguf gguf(const Json& metadata, const std::vector<StoredTensor>& tensors) {
    Gguf result;
    append(result.bytes, std::uint32_t{0x46554747});
    append(result.bytes, std::uint32_t{3});
    append(result.bytes, std::uint64_t(tensors.size()));
    append(result.bytes, std::uint64_t(metadata.size()));
    for (const auto& [key, value] : metadata.items()) {
        text(result.bytes, key);
        append(result.bytes, metadata_type(value));
        metadata_value(result.bytes, value);
    }
    std::size_t payload = 0;
    for (const auto& item : tensors) {
        payload = (payload + 31) / 32 * 32;
        text(result.bytes, item.name);
        append(result.bytes, std::uint32_t(item.shape.size()));
        for (auto axis = item.shape.rbegin(); axis != item.shape.rend(); ++axis) { append(result.bytes, *axis); }
        append(result.bytes, item.type);
        append(result.bytes, std::uint64_t(payload));
        result.offsets[item.name] = payload;
        payload += item.bytes.size();
    }
    result.header_bytes = (result.bytes.size() + 31) / 32 * 32;
    result.bytes.resize(result.header_bytes + payload);
    for (const auto& item : tensors) {
        auto& offset = result.offsets.at(item.name);
        offset += result.header_bytes;
        std::copy(item.bytes.begin(), item.bytes.end(), result.bytes.begin() + offset);
    }
    require(result.bytes.size() < file_limit, "GGUF fixture exceeds 32MiB bound");
    return result;
}

struct Files {
    std::filesystem::path directory;
    std::vector<std::filesystem::path> owned;
    std::size_t written = 0;

    Files() {
        static std::atomic<unsigned> sequence{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        directory = std::filesystem::temp_directory_path() /
            ("infernix-dspark-forward-" + std::to_string(stamp) + "-" + std::to_string(sequence++));
        require(std::filesystem::create_directory(directory), "fixture directory already exists");
        directory = std::filesystem::canonical(directory);
    }

    std::filesystem::path write(const char* name, const Bytes& bytes) {
        const auto path = directory / name;
        require(path.parent_path() == directory && !std::filesystem::exists(path), "unsafe fixture output");
        require(bytes.size() <= file_limit - written, "combined fixture exceeds 32MiB write bound");
        owned.push_back(path);
        std::ofstream output(path, std::ios::binary);
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        output.close();
        written += bytes.size();
        return path;
    }

    ~Files() {
        std::error_code error;
        for (const auto& path : owned) {
            if (path.parent_path() == directory && std::filesystem::is_regular_file(path, error)) {
                std::filesystem::remove(path, error);
            }
        }
        std::filesystem::remove(directory, error);
        std::printf("dspark_forward fixture_bytes_written=%zu cleanup=own_files_only\n", written);
    }
};

struct Fixture {
    Files files;
    std::vector<StoredTensor> draft_tensors;
    StoredTensor embedding = tensor("embedding", {vocabulary, hidden}, 30, 712);
    StoredTensor head = tensor("head", {vocabulary, hidden}, 8, 901);
    StoredTensor bf16_head = tensor("bf16_probe", {vocabulary, hidden}, 30, 901);
    std::filesystem::path draft_path, trunk_path;

    const StoredTensor& weight(const std::string& name) const {
        const auto found = std::find_if(draft_tensors.begin(), draft_tensors.end(),
            [&](const auto& item) { return item.name == name; });
        require(found != draft_tensors.end(), "oracle tensor absent: " + name);
        return *found;
    }

    Fixture() {
        auto metadata = Json{
            {"general.architecture", "dflash"}, {"general.alignment", 32U},
            {"dflash.block_count", 3U}, {"dflash.embedding_length", hidden},
            {"dflash.feed_forward_length", rank}, {"dflash.expert_feed_forward_length", rank},
            {"dflash.attention.head_count", heads}, {"dflash.attention.head_count_kv", 1U},
            {"dflash.attention.key_length", head_width}, {"dflash.attention.value_length", head_width},
            {"dflash.rope.dimension_count", 8U}, {"dflash.attention.q_lora_rank", rank},
            {"dflash.attention.output_lora_rank", rank}, {"dflash.attention.output_group_count", 2U},
            {"dflash.attention.sliding_window", window}, {"dflash.context_length", 4096U},
            {"dflash.expert_count", experts}, {"dflash.expert_used_count", 3U},
            {"dflash.expert_shared_count", 1U}, {"dflash.block_size", block_tokens},
            {"dflash.hyper_connection.count", streams}, {"dflash.hyper_connection.sinkhorn_iterations", 4U},
            {"dflash.attention.layer_norm_rms_epsilon", norm_epsilon},
            {"dflash.hyper_connection.epsilon", hc_epsilon}, {"dflash.rope.freq_base", 10000.0F},
            {"dflash.expert_weights_scale", 1.25F}, {"dflash.expert_weights_norm", true},
            {"dflash.expert_gating_func", 4U}, {"dflash.sample_from_anchor", true},
            {"dflash.has_confidence_head", true}, {"dflash.hyper_connection.single_pass", true},
            {"dflash.target_layers", {37, 38, 39}}, {"tokenizer.ggml.mask_token_id", 7U},
            {"dflash.attention.compress_ratios", {0, 0, 0}},
            {"dflash.swiglu_clamp_exp", {0.3F, 0.4F, 0.5F}},
            {"dflash.swiglu_clamp_shexp", {0.4F, 0.5F, 0.6F}}};
        metadata["tokenizer.ggml.tokens"] = Json::array();
        for (int token = 0; token < vocabulary; ++token) {
            metadata["tokenizer.ggml.tokens"].push_back("token_" + std::to_string(token));
        }
        std::uint32_t seed = 1000;
        auto add = [&](std::string name, std::vector<std::uint64_t> shape, std::uint32_t type = 8,
                       Fill fill = Fill::Pattern) {
            draft_tensors.push_back(tensor(std::move(name), std::move(shape), type, seed += 101, fill));
        };
        add("fc.weight", {hidden, 3 * hidden});
        add("enc.output_norm.weight", {hidden}, 0, Fill::Norm);
        add("output_norm.weight", {hidden}, 0, Fill::Norm);
        add("conf_proj.weight", {1, hidden + rank}, 0, Fill::Confidence);
        add("markov_w1.weight", {vocabulary, rank}, 30);
        add("markov_w2.weight", {vocabulary, rank}, 30);
        for (int block = 0; block < 3; ++block) {
            const auto prefix = "blk." + std::to_string(block) + ".";
            add(prefix + "attn_norm.weight", {hidden}, 0, Fill::Norm);
            add(prefix + "ffn_norm.weight", {hidden}, 0, Fill::Norm);
            add(prefix + "attn_q_a.weight", {rank, hidden});
            add(prefix + "attn_q_b.weight", {heads * head_width, rank});
            add(prefix + "attn_kv.weight", {head_width, hidden});
            add(prefix + "attn_output_a.weight", {2 * rank, head_width});
            add(prefix + "attn_output_b.weight", {hidden, 2 * rank});
            add(prefix + "attn_q_a_norm.weight", {rank}, 0, Fill::Norm);
            add(prefix + "attn_kv_a_norm.weight", {head_width}, 0, Fill::Norm);
            add(prefix + "attn_sinks.weight", {heads}, 0);
            for (const auto* site : {"hc_attn", "hc_ffn"}) {
                add(prefix + site + "_fn.weight", {24, streams * hidden}, 0);
                add(prefix + site + "_base.weight", {24}, 0, Fill::Base);
                add(prefix + site + "_scale.weight", {3}, 0, Fill::Scale);
            }
            add(prefix + "ffn_gate_inp.weight", {experts, hidden}, 0);
            add(prefix + "exp_probs_b.bias", {experts}, 0, Fill::Bias);
            add(prefix + "ffn_gate_shexp.weight", {rank, hidden});
            add(prefix + "ffn_up_shexp.weight", {rank, hidden});
            add(prefix + "ffn_down_shexp.weight", {hidden, rank});
            for (const auto* kind : {"gate", "up", "down"}) {
                const bool down = std::string(kind) == "down";
                add(prefix + "ffn_" + kind + "_exps.weight",
                    {experts, std::uint64_t(down ? hidden : rank), std::uint64_t(down ? rank : hidden)}, 39);
            }
        }
        draft_path = files.write("draft.gguf", gguf(metadata, draft_tensors).bytes);
        build_trunk();
    }

    void build_trunk();
};


void Fixture::build_trunk() {
    std::vector<StoredTensor> banks;
    for (int layer = 0; layer < 40; ++layer) {
        for (const auto* kind : {"gate", "up", "down"}) {
            banks.push_back(tensor(std::to_string(layer) + kind, {1, hidden, hidden}, 39, 0, Fill::Zero));
        }
    }
    banks.push_back({"engram", {1, 256}, 20, Bytes(144), {}});
    const auto source = gguf(Json::object(), banks);
    const auto source_path = files.write("trunk-experts.gguf", source.bytes);
    std::uint64_t fingerprint = 14695981039346656037ULL;
    for (std::size_t index = 0; index < source.header_bytes; ++index) {
        fingerprint = (fingerprint ^ std::to_integer<unsigned char>(source.bytes[index])) * 1099511628211ULL;
    }
    std::ostringstream identity;
    identity << std::hex << std::setfill('0') << std::setw(16) << fingerprint;
    Json storage{{"version", 1}, {"engram", Json::array()}, {"experts", Json::array()},
        {"files", Json::array({{{"path", source_path.string()}, {"bytes", source.bytes.size()},
            {"header_bytes", source.header_bytes}, {"header_fnv1a64", identity.str()},
            {"header_sha256", std::string(64, '0')}}})}};
    for (int layer = 0; layer < 40; ++layer) {
        Json record{{"layer", layer}};
        for (const auto* kind : {"gate", "up", "down"}) {
            const auto name = std::to_string(layer) + kind;
            const auto& bank = banks[std::size_t(layer) * 3 + (std::string(kind) == "gate" ? 0 :
                std::string(kind) == "up" ? 1 : 2)];
            record[kind] = {{"file", 0}, {"offset", source.offsets.at(name)},
                {"bytes", bank.bytes.size()}, {"ggml_type", 39}, {"shape", bank.shape}};
        }
        storage["experts"].push_back(std::move(record));
    }
    storage["engram"].push_back({{"layer", 0}, {"file", 0},
        {"offset", source.offsets.at("engram")}, {"bytes", 144}, {"ggml_type", 20}, {"shape", {1, 256}}});
    Json config{{"architectures", {"DeepseekV41ForCausalLM"}}, {"model_type", "deepseek_v41"},
        {"hidden_size", hidden}, {"vocab_size", vocabulary}, {"num_hidden_layers", 40},
        {"max_position_embeddings", 4096}, {"rms_norm_eps", norm_epsilon},
        {"hc_mult", streams}, {"hc_sinkhorn_iters", 4}, {"hc_eps", hc_epsilon},
        {"num_attention_heads", 64}, {"head_dim", 512}, {"qk_rope_head_dim", 64},
        {"q_lora_rank", 256}, {"o_lora_rank", 32}, {"o_groups", 8}, {"sliding_window", window},
        {"rope_theta", 10000.0}, {"compress_rope_theta", 10000.0},
        {"rope_scaling", {{"factor", 1.0}, {"beta_fast", 32.0}, {"beta_slow", 1.0},
                          {"original_max_position_embeddings", 4096}}},
        {"compress_ratios", std::vector<int>(40, 0)}, {"kv_source_layer_ids", Json::array()},
        {"index_source_layer_ids", Json::array()}, {"candidate_source_layer_id", -1},
        {"index_n_heads", 1}, {"index_head_dim", 128}, {"index_topk", 1},
        {"candidate_topk_blocks", 1}, {"candidate_block_size", 1},
        {"n_routed_experts", 1}, {"num_experts_per_tok", 1}, {"moe_intermediate_size", hidden},
        {"routed_scaling_factor", 1.25}, {"swiglu_limit", 0.5},
        {"engram_layer_ids", {0}}, {"engram_num_embeddings", {1}},
        {"engram_max_ngram_size", 2}, {"engram_n_heads", 1}, {"engram_head_dim", 256},
        {"engram", {{"pad_id", 0}, {"multipliers", {{1, 1}}}, {"primes", {{1}}},
                    {"offsets", {{0}}}}}};
    Json root{{"components", {{"text", {{"config", config}, {"resources", Json::object()}}}}},
        {"objects", Json::array()}, {"bindings", Json::object()}, {"uses", Json::array()},
        {"files", Json::array()}, {"metadata", Json::object()}};
    Bytes payload;
    std::map<std::string, std::string> shared;
    auto object = [&](const StoredTensor& item) {
        payload.resize((payload.size() + 255) / 256 * 256);
        const auto id = "tensor_" + std::to_string(root["objects"].size());
        root["objects"].push_back({{"id", id}, {"kind", "tensor"}, {"shape", item.shape},
            {"format", item.type == 0 ? "fp32" : item.type == 30 ? "bf16" : "gguf_q8_0"},
            {"layout", item.type == 8 ? "gguf_blocks_v1" : "contiguous_le_v1"},
            {"offset", payload.size()}, {"bytes", item.bytes.size()}});
        payload.insert(payload.end(), item.bytes.begin(), item.bytes.end());
        return id;
    };
    auto bind = [&](const std::string& name, std::vector<std::uint64_t> shape, bool floating,
                    const std::string& input = "", const StoredTensor* supplied = nullptr) {
        std::string id;
        if (supplied != nullptr) { id = object(*supplied); }
        else {
            const auto key = Json(shape).dump() + (floating ? "F32" : "Q8");
            auto found = shared.find(key);
            if (found == shared.end()) {
                found = shared.emplace(key, object(tensor(name, std::move(shape), floating ? 0U : 8U,
                                                         0, Fill::Zero))).first;
            }
            id = found->second;
        }
        root["bindings"][name] = {{"object", id}};
        if (!input.empty()) {
            root["uses"].push_back({{"parameter", name}, {"input", input},
                {"activation_policy", "A16Only"}});
        }
    };
    bind("text/token_embedding", {vocabulary, hidden}, false, "", &embedding);
    bind("text/output_head", {vocabulary, hidden}, false, "text/final_hidden", &head);
    bind("text/final_norm", {hidden}, true);
    for (int layer = 0; layer < 40; ++layer) {
        const auto prefix = "text/layers/" + std::to_string(layer) + "/";
        for (const auto* site : {"hc_attention/", "hc_ffn/"}) {
            bind(prefix + site + "fn", {24, streams * hidden}, true);
            bind(prefix + site + "base", {24}, true);
            bind(prefix + site + "scale", {3}, true);
        }
        bind(prefix + "attention_norm", {hidden}, true);
        bind(prefix + "ffn_norm", {hidden}, true);
        const auto attention = prefix + "attention/";
        bind(attention + "query_a", {256, hidden}, false, prefix + "attention_input");
        bind(attention + "kv", {512, hidden}, false, prefix + "attention_input");
        bind(attention + "query_a_norm", {256}, true);
        bind(attention + "kv_norm", {512}, true);
        bind(attention + "query_b", {64 * 512, 256}, false, attention + "query_latent");
        bind(attention + "output_a", {8 * 32, 4096}, false, attention + "grouped_output");
        bind(attention + "output_b", {hidden, 8 * 32}, false, attention + "output_latent");
        bind(attention + "sinks", {64}, true);
        const auto moe = prefix + "moe/";
        bind(moe + "router", {1, hidden}, true);
        bind(moe + "router_bias", {1}, true);
        bind(moe + "shared_gate", {hidden, hidden}, false, moe + "input");
        bind(moe + "shared_up", {hidden, hidden}, false, moe + "input");
        bind(moe + "shared_down", {hidden, hidden}, false, moe + "shared_product");
        if (layer == 0) {
            bind(prefix + "engram/projection", {5 * hidden, 256}, false, prefix + "engram/rows");
            bind(prefix + "engram/gate", {streams, hidden}, true);
        }
    }
    auto resource = [&](const std::string& name, Bytes bytes) {
        payload.resize((payload.size() + 255) / 256 * 256);
        const auto id = "resource_" + std::to_string(root["objects"].size());
        root["objects"].push_back({{"id", id}, {"kind", "resource"}, {"encoding", "raw_bytes_v1"},
            {"offset", payload.size()}, {"bytes", bytes.size()}});
        root["components"]["text"]["resources"][name] = id;
        payload.insert(payload.end(), bytes.begin(), bytes.end());
    };
    const auto manifest = storage.dump();
    const auto* begin = reinterpret_cast<const std::byte*>(manifest.data());
    resource("gguf_storage.json", Bytes(begin, begin + manifest.size()));
    Bytes token_map;
    for (int token = 0; token < vocabulary; ++token) { append(token_map, std::int32_t(token)); }
    resource("engram_token_map", std::move(token_map));
    resource("tokenizer.json", Bytes{std::byte{'{'}, std::byte{'}'}});
    root["files"].push_back({{"path", nullptr}, {"payload_bytes", payload.size()}});
    const auto directory = root.dump();
    Bytes artifact(32);
    const std::array<unsigned char, 8> magic{'N', 'I', 'N', 'F', 'E', 'R', 0, 3};
    std::memcpy(artifact.data(), magic.data(), magic.size());
    const auto directory_size = std::uint64_t(directory.size());
    std::memcpy(artifact.data() + 8, &directory_size, 8);
    artifact[16] = std::byte{0x71};
    const auto* contents = reinterpret_cast<const std::byte*>(directory.data());
    artifact.insert(artifact.end(), contents, contents + directory.size());
    artifact.resize((artifact.size() + 4095) / 4096 * 4096);
    artifact.insert(artifact.end(), payload.begin(), payload.end());
    trunk_path = files.write("trunk.ninfer", artifact);
    std::printf("dspark_forward shape=D256,H2,HD32,Q32,O2x32,FF32,E128,top3,HC4,T5 "
                "trunk_layers=40 unused_trunk_weights=tied_by_shape bytes_written=%zu\n", files.written);
}


Row project(const Row& input, const StoredTensor& weight, std::size_t first = 0,
            std::size_t count = 0) {
    const auto width = weight.shape.back();
    require(input.size() == width, "oracle projection input shape");
    if (count == 0) { count = weight.decoded.size() / width; }
    require((first + count) * width <= weight.decoded.size(), "oracle projection rows");
    Row result(count);
    for (std::size_t row = 0; row < count; ++row) {
        double sum = 0;
        for (std::size_t column = 0; column < width; ++column) {
            sum += double(input[column]) * weight.decoded[(first + row) * width + column];
        }
        result[row] = static_cast<float>(sum);
    }
    return result;
}

Row normalize(Row input, const StoredTensor& weight) {
    require(input.size() == weight.decoded.size(), "oracle normalization shape");
    double square = 0;
    for (const auto value : input) { square += double(value) * value; }
    const auto inverse = static_cast<float>(1 / std::sqrt(square / double(input.size()) + norm_epsilon));
    for (std::size_t feature = 0; feature < input.size(); ++feature) {
        input[feature] = (input[feature] * inverse) * weight.decoded[feature];
    }
    return input;
}

void rotate(Row& values, int position, int count, bool inverse = false) {
    require(values.size() == std::size_t(count * head_width), "oracle rotary shape");
    for (int head_index = 0; head_index < count; ++head_index) {
        for (int pair = 0; pair < 4; ++pair) {
            const auto feature = std::size_t(head_index * head_width + head_width - 8 + pair * 2);
            const float frequency = static_cast<float>(1 / std::pow(10000.0, double(2 * pair) / 8));
            float angle = float(position) * frequency;
            if (inverse) { angle = -angle; }
            const auto cosine = std::cos(angle), sine = std::sin(angle);
            const auto first = values[feature], second = values[feature + 1];
            values[feature] = std::fma(first, cosine, -second * sine);
            values[feature + 1] = std::fma(first, sine, second * cosine);
        }
    }
}

void fp8_round(Row& values) {
    require(values.size() % 32 == 0, "oracle E4M3 group shape");
    const auto decode = [](int code) {
        const auto exponent = code >> 3, fraction = code & 7;
        return exponent == 0 ? std::ldexp(float(fraction), -9) :
            std::ldexp(1 + float(fraction) / 8, exponent - 7);
    };
    for (std::size_t group = 0; group < values.size(); group += 32) {
        float maximum = 1e-4F;
        for (std::size_t lane = 0; lane < 32; ++lane) {
            maximum = std::max(maximum, std::abs(values[group + lane]));
        }
        const float ratio = maximum * (1.0F / 448.0F);
        const float scale = float(std::exp2(std::ceil(std::log2(double(ratio)))));
        for (std::size_t lane = 0; lane < 32; ++lane) {
            const auto value = values[group + lane];
            const auto magnitude = std::abs(value / scale);
            int best = 0;
            float distance = magnitude;
            for (int code = 1; code <= 126; ++code) {
                const auto candidate = std::abs(magnitude - decode(code));
                if (candidate < distance || (candidate == distance && (code & 1) == 0)) {
                    best = code;
                    distance = candidate;
                }
            }
            values[group + lane] = std::copysign(decode(best) * scale, value);
        }
    }
}

struct Mix {
    Row pre, post, combination;
};

Mix mixes(const Row& residual, const Fixture& fixture, const std::string& prefix) {
    const auto raw = project(residual, fixture.weight(prefix + "_fn.weight"));
    const auto& base = fixture.weight(prefix + "_base.weight").decoded;
    const auto& scale = fixture.weight(prefix + "_scale.weight").decoded;
    double squares = 0;
    for (const auto value : residual) { squares += double(value) * value; }
    const auto inverse = static_cast<float>(1 / std::sqrt(squares / residual.size() + norm_epsilon));
    const auto sigmoid = [](float value) { return 1 / (1 + std::exp(-value)); };
    Mix result{Row(streams), Row(streams), Row(streams * streams)};
    for (int branch = 0; branch < streams; ++branch) {
        result.pre[branch] = sigmoid((raw[branch] * inverse) * scale[0] + base[branch]) + hc_epsilon;
        result.post[branch] = 2 * sigmoid((raw[streams + branch] * inverse) * scale[1] + base[streams + branch]);
    }
    for (int row = 0; row < streams; ++row) {
        float largest = -INFINITY;
        for (int column = 0; column < streams; ++column) {
            const auto index = 2 * streams + row * streams + column;
            const auto value = (raw[index] * inverse) * scale[2] + base[index];
            result.combination[row * streams + column] = value;
            largest = std::max(largest, value);
        }
        float sum = 0;
        for (int column = 0; column < streams; ++column) {
            auto& value = result.combination[row * streams + column];
            value = std::exp(value - largest);
            sum += value;
        }
        for (int column = 0; column < streams; ++column) {
            auto& value = result.combination[row * streams + column];
            value = value / sum + hc_epsilon;
        }
    }
    for (int iteration = 0; iteration < 4; ++iteration) {
        if (iteration > 0) {
            for (int row = 0; row < streams; ++row) {
                float sum = 0;
                for (int column = 0; column < streams; ++column) { sum += result.combination[row * streams + column]; }
                for (int column = 0; column < streams; ++column) { result.combination[row * streams + column] /= sum + hc_epsilon; }
            }
        }
        for (int column = 0; column < streams; ++column) {
            float sum = 0;
            for (int row = 0; row < streams; ++row) { sum += result.combination[row * streams + column]; }
            for (int row = 0; row < streams; ++row) { result.combination[row * streams + column] /= sum + hc_epsilon; }
        }
    }
    return result;
}

Row collapse(const Row& residual, const Row& coefficients) {
    Row output(hidden);
    for (int feature = 0; feature < hidden; ++feature) {
        float sum = 0;
        for (int branch = 0; branch < streams; ++branch) {
            const float product = coefficients[branch] * residual[branch * hidden + feature];
            sum += product;
        }
        output[feature] = sum;
    }
    return output;
}

void post(Row& residual, const Row& output, const Mix& mix) {
    const auto original = residual;
    for (int target = 0; target < streams; ++target) {
        for (int feature = 0; feature < hidden; ++feature) {
            float value = mix.post[target] * output[feature];
            for (int source = 0; source < streams; ++source) {
                value = std::fma(mix.combination[source * streams + target],
                                 original[source * hidden + feature], value);
            }
            residual[target * hidden + feature] = value;
        }
    }
}

struct Oracle {
    const Fixture& fixture;
    std::array<std::map<int, Row>, 3> rings;
    int next = 0;
    double minimum_margin = INFINITY;
    std::uint64_t clamped = 0, routed = 0;
    std::set<int> routed_ids;
    Matrix final_normalized;

    Row kv(const Row& input, const std::string& prefix, int position) const {
        auto result = normalize(project(input, fixture.weight(prefix + "attn_kv.weight")),
                                fixture.weight(prefix + "attn_kv_a_norm.weight"));
        rotate(result, position, 1);
        fp8_round(result);
        return result;
    }

    void seed(int begin, std::span<const float> means, int count, bool rebase = false) {
        if (rebase) { for (auto& ring : rings) { ring.clear(); } }
        for (int token = 0; token < count; ++token) {
            Row input(means.begin() + std::size_t(token) * 3 * hidden,
                      means.begin() + std::size_t(token + 1) * 3 * hidden);
            const auto main = normalize(project(input, fixture.weight("fc.weight")),
                                         fixture.weight("enc.output_norm.weight"));
            for (int block = 0; block < 3; ++block) {
                rings[block][begin + token] = kv(main, "blk." + std::to_string(block) + ".", begin + token);
            }
        }
        next = begin + count;
    }

    Matrix attention(const Matrix& input, const std::string& prefix, int block) const;
    Row moe(const Row& input, const std::string& prefix, int block);
    DSparkDraft draft(int anchor, int maximum);
};


Matrix Oracle::attention(const Matrix& input, const std::string& prefix, int block) const {
    Matrix queries, keys;
    const int position = next - 1;
    for (int prior = std::max(0, position - window); prior < position; ++prior) {
        keys.push_back(rings[block].at(prior));
    }
    for (int token = 0; token < block_tokens; ++token) {
        auto query = project(normalize(project(input[token], fixture.weight(prefix + "attn_q_a.weight")),
                                      fixture.weight(prefix + "attn_q_a_norm.weight")),
                             fixture.weight(prefix + "attn_q_b.weight"));
        rotate(query, position + token, heads);
        queries.push_back(std::move(query));
        keys.push_back(kv(input[token], prefix, position + token));
    }
    Matrix output;
    const auto& sinks = fixture.weight(prefix + "attn_sinks.weight").decoded;
    for (int token = 0; token < block_tokens; ++token) {
        Row attended(heads * head_width);
        for (int head_index = 0; head_index < heads; ++head_index) {
            std::vector<double> scores(keys.size());
            double maximum = sinks[head_index];
            for (std::size_t key = 0; key < keys.size(); ++key) {
                double dot = 0;
                for (int feature = 0; feature < head_width; ++feature) {
                    dot += double(queries[token][head_index * head_width + feature]) * keys[key][feature];
                }
                scores[key] = dot * double(1 / std::sqrt(float(head_width)));
                maximum = std::max(maximum, scores[key]);
            }
            double denominator = std::exp(double(sinks[head_index]) - maximum);
            for (auto& score : scores) { score = std::exp(score - maximum); denominator += score; }
            for (int feature = 0; feature < head_width; ++feature) {
                double sum = 0;
                for (std::size_t key = 0; key < keys.size(); ++key) { sum += scores[key] * keys[key][feature]; }
                attended[head_index * head_width + feature] = static_cast<float>(sum / denominator);
            }
        }
        rotate(attended, position + token, heads, true);
        fp8_round(attended);
        Row latent;
        for (int group = 0; group < 2; ++group) {
            Row grouped(attended.begin() + group * head_width, attended.begin() + (group + 1) * head_width);
            const auto projected = project(grouped, fixture.weight(prefix + "attn_output_a.weight"),
                                           std::size_t(group * rank), rank);
            for (const auto value : projected) { latent.push_back(value); }
        }
        output.push_back(project(latent, fixture.weight(prefix + "attn_output_b.weight")));
    }
    return output;
}

Row Oracle::moe(const Row& input, const std::string& prefix, int block) {
    const auto router = project(input, fixture.weight(prefix + "ffn_gate_inp.weight"));
    const auto& bias = fixture.weight(prefix + "exp_probs_b.bias").decoded;
    Row scores(experts);
    std::array<int, experts> ids;
    std::iota(ids.begin(), ids.end(), 0);
    for (int expert = 0; expert < experts; ++expert) {
        scores[expert] = std::sqrt(router[expert] > 20 ? router[expert] : std::log1p(std::exp(router[expert])));
    }
    std::stable_sort(ids.begin(), ids.end(), [&](int first, int second) {
        return scores[first] + bias[first] > scores[second] + bias[second];
    });
    const float total = (scores[ids[0]] + scores[ids[1]]) + scores[ids[2]];
    const auto execute = [&](const StoredTensor& gate, const StoredTensor& up, const StoredTensor& down,
                             std::size_t expert, bool shared, float routing) {
        auto gate_values = project(input, gate, shared ? 0 : expert * rank, rank);
        const auto up_values = project(input, up, shared ? 0 : expert * rank, rank);
        const float limit = (shared ? 0.4F : 0.3F) + float(block) * 0.1F;
        for (int feature = 0; feature < rank; ++feature) {
            const auto gate_value = gate_values[feature], up_value = up_values[feature];
            clamped += gate_value > limit || std::abs(up_value) > limit;
            const auto bounded = std::min(gate_value, limit);
            const auto silu = bounded / (1 + std::exp(-bounded));
            const float product = silu * std::clamp(up_value, -limit, limit);
            gate_values[feature] = product * routing;
        }
        return project(gate_values, down, shared ? 0 : expert * hidden, hidden);
    };
    Row output(hidden, 0);
    std::array selected{ids[0], ids[1], ids[2]};
    std::sort(selected.begin(), selected.end());
    for (const auto expert : selected) {
        routed_ids.insert(expert);
        const float scale = scores[expert] / (total + 1e-20F) * 1.25F;
        const auto result = execute(fixture.weight(prefix + "ffn_gate_exps.weight"),
            fixture.weight(prefix + "ffn_up_exps.weight"), fixture.weight(prefix + "ffn_down_exps.weight"),
            std::size_t(expert), false, scale);
        for (int feature = 0; feature < hidden; ++feature) { output[feature] += result[feature]; }
        ++routed;
    }
    const auto shared = execute(fixture.weight(prefix + "ffn_gate_shexp.weight"),
        fixture.weight(prefix + "ffn_up_shexp.weight"),
        fixture.weight(prefix + "ffn_down_shexp.weight"), 0, true, 1);
    for (int feature = 0; feature < hidden; ++feature) { output[feature] += shared[feature]; }
    return output;
}

DSparkDraft Oracle::draft(int anchor, int maximum) {
    final_normalized.clear();
    Matrix residual(block_tokens, Row(streams * hidden));
    Matrix previous(block_tokens, Row(streams));
    for (int token = 0; token < block_tokens; ++token) {
        const auto id = token == 0 ? anchor : 7;
        previous[token][0] = 1;
        for (int branch = 0; branch < streams; ++branch) {
            std::copy_n(fixture.embedding.decoded.begin() + id * hidden, hidden,
                        residual[token].begin() + branch * hidden);
        }
    }
    for (int block = 0; block < 3; ++block) {
        const auto prefix = "blk." + std::to_string(block) + ".";
        std::vector<Mix> attention_mix;
        Matrix input;
        for (int token = 0; token < block_tokens; ++token) {
            attention_mix.push_back(mixes(residual[token], fixture, prefix + "hc_attn"));
            input.push_back(normalize(collapse(residual[token], previous[token]),
                                      fixture.weight(prefix + "attn_norm.weight")));
        }
        const auto attended = attention(input, prefix, block);
        for (int token = 0; token < block_tokens; ++token) {
            post(residual[token], attended[token], attention_mix[token]);
            const auto ffn_mix = mixes(residual[token], fixture, prefix + "hc_ffn");
            const auto normalized = normalize(collapse(residual[token], attention_mix[token].pre),
                                              fixture.weight(prefix + "ffn_norm.weight"));
            post(residual[token], moe(normalized, prefix, block), ffn_mix);
            previous[token] = ffn_mix.pre;
        }
    }
    DSparkDraft result;
    result.block_position = std::uint32_t(next - 1);
    int preceding = anchor;
    for (int token = 0; token < maximum; ++token) {
        const auto collapsed = collapse(residual[token], previous[token]);
        final_normalized.push_back(normalize(collapsed, fixture.weight("output_norm.weight")));
        const auto logits = project(final_normalized.back(), fixture.head);
        const auto& table = fixture.weight("markov_w1.weight").decoded;
        const Row previous_embedding(table.begin() + preceding * rank, table.begin() + (preceding + 1) * rank);
        const auto bias = project(previous_embedding, fixture.weight("markov_w2.weight"));
        std::array<int, vocabulary> ids;
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int first, int second) {
            return logits[first] + bias[first] > logits[second] + bias[second];
        });
        minimum_margin = std::min(minimum_margin, double((logits[ids[0]] + bias[ids[0]]) -
                                                        (logits[ids[1]] + bias[ids[1]])));
        const auto& coefficients = fixture.weight("conf_proj.weight").decoded;
        double confidence = 0;
        for (int feature = 0; feature < hidden; ++feature) {
            confidence += double(collapsed[feature]) * coefficients[feature];
        }
        for (int feature = 0; feature < rank; ++feature) {
            confidence += double(previous_embedding[feature]) * coefficients[hidden + feature];
        }
        result.tokens.push_back(ids[0]);
        result.confidence.push_back(static_cast<float>(1 / (1 + std::exp(-confidence))));
        preceding = ids[0];
    }
    return result;
}

Row means(int begin, int count) {
    Row result(std::size_t(count) * 3 * hidden);
    for (int token = 0; token < count; ++token) {
        for (int tap = 0; tap < 3; ++tap) {
            for (int feature = 0; feature < hidden; ++feature) {
                const auto value = int(hash(std::uint32_t((begin + token) * 1237 + tap * 7919 + feature)) % 65) - 32;
                result[(std::size_t(token) * 3 + tap) * hidden + feature] = float(value) / 31.7F;
            }
        }
    }
    return result;
}

void compare(const DSparkDraft& actual, const DSparkDraft& expected, const char* label) {
    require(actual.block_position == expected.block_position && actual.tokens == expected.tokens &&
                actual.confidence.size() == expected.confidence.size(), std::string(label) + ": draft mismatch");
    double largest = 0, relative = 0, logit_error = 0;
    for (std::size_t index = 0; index < actual.confidence.size(); ++index) {
        const double value = actual.confidence[index], reference = expected.confidence[index];
        require(std::isfinite(value) && value > 0 && value < 1 && reference > 0 && reference < 1,
                std::string(label) + ": nonfinite/saturated confidence cannot qualify this fixture");
        const double difference = std::abs(value - reference);
        largest = std::max(largest, difference);
        relative = std::max(relative, difference / reference);
        logit_error = std::max(logit_error, std::abs((std::log(value) - std::log1p(-value)) -
                                                   (std::log(reference) - std::log1p(-reference))));
    }
    require(largest <= confidence_absolute_budget && logit_error <= confidence_logit_budget,
            std::string(label) + ": confidence absolute/logit envelope exceeded, abs=" +
                std::to_string(largest) + " logit=" + std::to_string(logit_error));
    std::printf("dspark_forward case=%s position=%u drafts=%zu confidence_abs_error=%.9g "
                "relative_error=%.9g logit_error=%.9g abs_budget=%.9g logit_budget=%.9g\n",
                label, actual.block_position, actual.tokens.size(), largest, relative, logit_error,
                confidence_absolute_budget, confidence_logit_budget);
}

Weight probe_weight(const StoredTensor& source, const DeviceBuffer& storage) {
    Weight result;
    result.qtype = source.type == 0 ? QType::FP32 : source.type == 30 ? QType::BF16 :
                   source.type == 8 ? QType::GGUF_Q8_0 : QType::GGUF_MXFP4;
    result.layout = source.type == 0 || source.type == 30 ? QuantLayout::Contiguous :
                                                        QuantLayout::GgufBlocks;
    result.qdata = result.payload = storage.p;
    result.payload_bytes = source.bytes.size();
    result.k = result.shape[1] = result.padded_shape[1] = int(source.shape.back());
    result.n = result.shape[0] = result.padded_shape[0] = int(source.decoded.size() / result.k);
    result.ndim = 2;
    return result;
}

void probe_error(const Row& actual, const Row& expected, const char* label) {
    require(actual.size() == expected.size(), std::string(label) + ": extent mismatch");
    double largest = 0, fraction = 0;
    std::size_t non_bf16 = 0;
    for (std::size_t feature = 0; feature < actual.size(); ++feature) {
        const double error = std::abs(double(actual[feature]) - expected[feature]);
        const double bound = 3e-6 + 3e-6 * std::abs(double(expected[feature]));
        require(std::isfinite(actual[feature]) && error <= bound,
                std::string(label) + ": independent FP64/F32 boundary envelope exceeded");
        largest = std::max(largest, error);
        fraction = std::max(fraction, error / bound);
        non_bf16 += actual[feature] != bf16(actual[feature]);
    }
    require(non_bf16 > 0, std::string(label) + ": output is degenerate/BF16-only");
    std::printf("dspark_fp32_probe case=%s max_abs=%.9g max_envelope_fraction=%.9g "
                "non_BF16_values=%zu elements=%zu\n", label, largest, fraction,
                non_bf16, actual.size());
}

void projection_probes(DeviceContext& device) {
    for (const int width : {6144, 18432}) {
        for (const std::uint32_t format : {0U, 30U, 8U, 39U}) {
            const auto source = tensor("probe", {3, std::uint64_t(width)}, format, 1919);
            Row values(std::size_t(width) * 2);
            for (int token = 0; token < 2; ++token) {
                for (int feature = 0; feature < width; ++feature) {
                    values[std::size_t(token) * width + feature] =
                        std::copysign(1.0031F + float(token) * 0.0001F, source.decoded[feature]);
                }
            }
            DeviceBuffer weights(source.bytes.size()), input_storage(values.size() * 4),
                         output_storage(3 * 2 * 4);
            weights.copy_from_host(source.bytes.data(), source.bytes.size());
            input_storage.copy_from_host(values.data(), values.size() * 4);
            Tensor input(input_storage.p, DType::FP32, {width, 2});
            Tensor output(output_storage.p, DType::FP32, {3, 2});
            ops::projection_fp32(input, probe_weight(source, weights), output, device.stream);
            device.synchronize();
            Row actual(6);
            output_storage.copy_to_host(actual.data(), actual.size() * 4);
            const double unit = std::ldexp(1.0, -24);
            const double gamma = (width + 1) * unit / (1 - (width + 1) * unit);
            double largest = 0, fraction = 0, separation = 0;
            for (int token = 0; token < 2; ++token) {
                for (int row = 0; row < 3; ++row) {
                    double sum = 0, magnitude = 0, narrowed = 0;
                    for (int feature = 0; feature < width; ++feature) {
                        const float value = values[std::size_t(token) * width + feature];
                        const double coefficient = source.decoded[std::size_t(row) * width + feature];
                        const double product = double(value) * coefficient;
                        sum += product;
                        magnitude += std::abs(product);
                        narrowed += double(bf16(value)) * coefficient;
                    }
                    const double error = std::abs(double(actual[token * 3 + row]) - sum);
                    require(std::isfinite(actual[token * 3 + row]) &&
                                error <= gamma * magnitude + (width + 1) * std::ldexp(1.0, -150),
                            "original stored-weight FP32 projection exceeds gammaK bound");
                    largest = std::max(largest, error);
                    fraction = std::max(fraction, error / (gamma * magnitude + 1e-30));
                    if (row == 0) {
                        separation = std::max(separation, std::abs(sum - narrowed));
                        require(std::abs(sum - narrowed) > 1e-4 &&
                                    error * 16 < std::abs(sum - narrowed),
                                "FP32 projection probe cannot distinguish forbidden BF16 input cast");
                    }
                }
            }
            std::printf("dspark_fp32_probe projection_width=%d rows=3 tokens=2 GGML_type=%u "
                        "stored_bytes=%zu max_abs=%.9g gamma_fraction=%.9g "
                        "BF16_oracle_separation=%.9g\n", width, format, source.bytes.size(),
                        largest, fraction, separation);
        }
    }
}

void norm_probes(DeviceContext& device) {
    for (const int width : {6144, 18432}) {
        Row values(std::size_t(width) * streams * 2), coefficients{0.17131F, 0.29177F, 0.31893F,
            0.21799F, 0.23881F, 0.11337F, 0.32779F, 0.32003F}, weights(width);
        for (std::size_t index = 0; index < values.size(); ++index) {
            values[index] = float(int(hash(std::uint32_t(index)) % 1009) - 504) / 211.3F;
        }
        for (int feature = 0; feature < width; ++feature) {
            weights[feature] = 0.81371F + float(feature % 19) / 79.7F;
        }
        DeviceBuffer input_storage(values.size() * 4), mix_storage(coefficients.size() * 4),
                     weight_storage(weights.size() * 4), output_storage(std::size_t(width) * 2 * 4);
        input_storage.copy_from_host(values.data(), values.size() * 4);
        mix_storage.copy_from_host(coefficients.data(), coefficients.size() * 4);
        weight_storage.copy_from_host(weights.data(), weights.size() * 4);
        Tensor input(input_storage.p, DType::FP32, {width * streams, 2});
        Tensor mix(mix_storage.p, DType::FP32, {streams, 2});
        Tensor weight(weight_storage.p, DType::FP32, {width});
        Tensor output(output_storage.p, DType::FP32, {width, 2});
        for (const bool mixed : {false, true}) {
            Tensor operand = mixed ? input : Tensor(input_storage.p, DType::FP32, {width, 2});
            ops::manifold_hc_pre_norm_fp32(operand, mixed ? &mix : nullptr, weight,
                mixed ? streams : 1, norm_epsilon, output, device.stream);
            device.synchronize();
            Row actual(std::size_t(width) * 2), expected(actual.size());
            output_storage.copy_to_host(actual.data(), actual.size() * 4);
            for (int token = 0; token < 2; ++token) {
                Row collapsed(width);
                double squares = 0;
                for (int feature = 0; feature < width; ++feature) {
                    float sum = 0;
                    if (mixed) {
                        for (int branch = 0; branch < streams; ++branch) {
                            const float product = coefficients[token * streams + branch] *
                                values[(std::size_t(token) * streams + branch) * width + feature];
                            sum += product;
                        }
                    } else { sum = values[std::size_t(token) * width + feature]; }
                    collapsed[feature] = float(sum);
                    squares += double(collapsed[feature]) * collapsed[feature];
                }
                const float inverse = float(1 / std::sqrt(squares / width + norm_epsilon));
                for (int feature = 0; feature < width; ++feature) {
                    expected[std::size_t(token) * width + feature] =
                        (collapsed[feature] * inverse) * weights[feature];
                }
            }
            const auto label = std::string(mixed ? "hc_norm_" : "rms_norm_") + std::to_string(width);
            probe_error(actual, expected, label.c_str());
        }
    }
}

void activation_probes(DeviceContext& device) {
    constexpr int width = 6144, rows = 2;
    const Row input_scale{1.0137F, 0.91823F}, output_scale{0.47319F, 1.21937F};
    Row values(std::size_t(width) * 2 * rows), expected(std::size_t(width) * rows);
    constexpr float limit = 1.31731F;
    for (int row = 0; row < rows; ++row) {
        for (int feature = 0; feature < width; ++feature) {
            values[std::size_t(row) * 2 * width + feature] =
                float(int(hash(std::uint32_t(feature + row * width)) % 1009) - 504) / 27.3F;
            values[std::size_t(row) * 2 * width + width + feature] =
                float(int(hash(std::uint32_t(feature + 7817 + row * width)) % 1009) - 504) / 173.7F;
        }
        for (int offset = 0; offset < 3; ++offset) {
            values[std::size_t(row) * 2 * width + offset] =
                std::array{std::nextafter(limit, -INFINITY), limit,
                           std::nextafter(limit, INFINITY)}[offset] / input_scale[row];
        }
        for (int feature = 0; feature < width; ++feature) {
            const float gate = values[std::size_t(row) * 2 * width + feature] * input_scale[row];
            const float up = values[std::size_t(row) * 2 * width + width + feature] * input_scale[row];
            const double bounded = std::min(gate, limit);
            const float product = float((bounded / (1 + std::exp(-bounded))) *
                                        double(std::clamp(up, -limit, limit)));
            expected[std::size_t(row) * width + feature] = product * output_scale[row];
        }
    }
    DeviceBuffer input_storage(values.size() * 4), first_scale(rows * 4), last_scale(rows * 4),
                 output_storage(expected.size() * 4);
    input_storage.copy_from_host(values.data(), values.size() * 4);
    first_scale.copy_from_host(input_scale.data(), rows * 4);
    last_scale.copy_from_host(output_scale.data(), rows * 4);
    Tensor input(input_storage.p, DType::FP32, {2 * width, rows});
    Tensor scale(first_scale.p, DType::FP32, {rows});
    Tensor routing(last_scale.p, DType::FP32, {rows});
    Tensor output(output_storage.p, DType::FP32, {width, rows});
    ops::clamped_swiglu_fp32(input, limit, &scale, 1, output, device.stream, &routing);
    device.synchronize();
    Row actual(expected.size());
    output_storage.copy_to_host(actual.data(), actual.size() * 4);
    probe_error(actual, expected, "clamped_swiglu_6144_predown_scale");
}

float codebook_nearest(float value, bool fp8) {
    const auto decoded = [](int code) {
        const int exponent = code >> 3, fraction = code & 7;
        return exponent ? std::ldexp(1 + float(fraction) / 8, exponent - 7) :
                          std::ldexp(float(fraction), -9);
    };
    constexpr std::array<float, 8> fp4{0, 0.5F, 1, 1.5F, 2, 3, 4, 6};
    int best = 0;
    float distance = std::abs(value);
    for (int code = 1; code <= (fp8 ? 126 : 7); ++code) {
        const float candidate = fp8 ? decoded(code) : fp4[code];
        const float error = std::abs(std::abs(value) - candidate);
        if (error < distance || (error == distance && (code & 1) == 0)) {
            best = code;
            distance = error;
        }
    }
    return std::copysign(fp8 ? decoded(best) : fp4[best], value);
}

void rounding_probes(DeviceContext& device) {
    constexpr int width = 6144, rows = 2;
    for (const auto mode : {ops::BlockFloatRounding::E4M3_E8M0,
                            ops::BlockFloatRounding::E2M1_E8M0,
                            ops::BlockFloatRounding::E2M1_E4M3}) {
        const bool fp8 = mode == ops::BlockFloatRounding::E4M3_E8M0;
        const int group = mode == ops::BlockFloatRounding::E2M1_E4M3 ? 16 : 32;
        Row values(std::size_t(width) * rows), expected(values.size());
        for (std::size_t feature = 0; feature < values.size(); ++feature) {
            values[feature] = float(int(hash(std::uint32_t(feature)) % 2001) - 1000) / 1001.3F;
        }
        for (std::size_t begin = 0; begin < values.size(); begin += group) {
            values[begin + group - 1] = 1.75F;
            if (fp8) {
                const float tie = 1.0625F / 256;
                values[begin] = std::nextafter(tie, -INFINITY);
                values[begin + 1] = tie;
                values[begin + 2] = std::nextafter(tie, INFINITY);
                values[begin + 3] = -0.0F;
            }
            float maximum = 0;
            for (int lane = 0; lane < group; ++lane) {
                maximum = std::max(maximum, std::abs(values[begin + lane]));
            }
            float scale;
            if (mode == ops::BlockFloatRounding::E4M3_E8M0) {
                const float ratio = std::max(maximum, 1e-4F) * (1.0F / 448);
                scale = float(std::exp2(std::ceil(std::log2(double(ratio)))));
            } else if (mode == ops::BlockFloatRounding::E2M1_E8M0) {
                const float ratio = std::max(maximum, 6 * std::ldexp(1.0F, -126)) * (1.0F / 6);
                scale = float(std::exp2(std::ceil(std::log2(double(ratio)))));
            } else {
                scale = codebook_nearest(std::min(std::max(maximum, 6 * std::ldexp(1.0F, -9)) / 6,
                                                  448.0F), true);
            }
            for (int lane = 0; lane < group; ++lane) {
                expected[begin + lane] = codebook_nearest(values[begin + lane] / scale, fp8) * scale;
            }
        }
        DeviceBuffer storage(values.size() * 4), kv_storage(values.size() * 2);
        storage.copy_from_host(values.data(), values.size() * 4);
        Tensor input(storage.p, DType::FP32, {width, rows});
        if (fp8) {
            Tensor kv_output(kv_storage.p, DType::BF16, {width, rows});
            ops::block_float_round_fp32(input, mode, kv_output, device.stream);
            device.synchronize();
            std::vector<std::uint16_t> words(values.size());
            kv_storage.copy_to_host(words.data(), words.size() * 2);
            for (std::size_t feature = 0; feature < words.size(); ++feature) {
                require(words[feature] == bf16_bits(expected[feature]) &&
                            bf16(expected[feature]) == expected[feature],
                        "explicit FP8 KV values are not represented exactly by BF16 storage");
            }
        }
        ops::block_float_round_fp32(input, mode, input, device.stream);
        device.synchronize();
        Row actual(values.size());
        storage.copy_to_host(actual.data(), actual.size() * 4);
        for (std::size_t feature = 0; feature < actual.size(); ++feature) {
            require(std::bit_cast<std::uint32_t>(actual[feature]) ==
                        std::bit_cast<std::uint32_t>(expected[feature]),
                    "explicit FP8/FP4 rounding disagrees with independent RNE codebook");
        }
        std::printf("dspark_fp32_probe block_round_mode=%d width=6144 tokens=2 "
                    "inplace=1 exact_codebook=1 pre_BF16_cast_forbidden=1\n", int(mode));
    }
}

void rotary_probes(DeviceContext& device) {
    constexpr int width = 512, head_count = 2, tokens = 2, rotary = 64;
    Row original(width * head_count * tokens), frequency(rotary / 2);
    const std::array<std::int32_t, tokens> positions{129, 135};
    for (std::size_t feature = 0; feature < original.size(); ++feature) {
        original[feature] = float(int(hash(std::uint32_t(feature)) % 1009) - 504) / 193.7F;
    }
    for (int pair = 0; pair < rotary / 2; ++pair) {
        frequency[pair] = float(1 / std::pow(10000.0, double(2 * pair) / rotary));
    }
    DeviceBuffer storage(original.size() * 4), position_storage(tokens * 4),
                 frequency_storage(frequency.size() * 4);
    position_storage.copy_from_host(positions.data(), tokens * 4);
    frequency_storage.copy_from_host(frequency.data(), frequency.size() * 4);
    Tensor values(storage.p, DType::FP32, {width, head_count, tokens});
    Tensor at(position_storage.p, DType::I32, {tokens});
    Tensor frequencies(frequency_storage.p, DType::FP32, {rotary / 2});
    for (const bool inverse : {false, true}) {
        storage.copy_from_host(original.data(), original.size() * 4);
        Row expected = original;
        for (int token = 0; token < tokens; ++token) {
            for (int head = 0; head < head_count; ++head) {
                for (int pair = 0; pair < rotary / 2; ++pair) {
                    float angle = float(positions[token]) * frequency[pair];
                    if (inverse) { angle = -angle; }
                    const double sine = std::sin(double(angle)), cosine = std::cos(double(angle));
                    const auto feature = (token * head_count + head) * width + width - rotary + pair * 2;
                    const double first = original[feature], second = original[feature + 1];
                    expected[feature] = float(first * cosine - second * sine);
                    expected[feature + 1] = float(first * sine + second * cosine);
                }
            }
        }
        ops::rotary_tail_fp32(values, at, frequencies, rotary, inverse, values, device.stream);
        device.synchronize();
        Row actual(original.size());
        storage.copy_to_host(actual.data(), actual.size() * 4);
        for (int row = 0; row < head_count * tokens; ++row) {
            for (int feature = 0; feature < width - rotary; ++feature) {
                require(actual[row * width + feature] == original[row * width + feature],
                        "FP32 RoPE narrowed an unrotated feature");
            }
        }
        probe_error(actual, expected, inverse ? "inverse_rope_512_64" : "rope_512_64");
    }
}

void attention_probes(DeviceContext& device) {
    constexpr int width = 512, head_count = 2, tokens = 2, ring = 129, sequences = 2;
    constexpr int compressed_rows = 9, selected_count = 5;
    Row queries(width * head_count * tokens);
    std::vector<std::uint16_t> window_words(width * ring * sequences),
                               compressed_words(width * compressed_rows * sequences);
    const std::array<std::int32_t, tokens> positions{130, 258}, sequence_ids{0, 1};
    const std::array<std::int32_t, tokens * selected_count> selected{-1, 3, 3, -1, 8, 0, -1, 8, 2, 2};
    const Row sinks{-0.73131F, 0.31793F};
    for (std::size_t feature = 0; feature < queries.size(); ++feature) {
        queries[feature] = float(int(hash(std::uint32_t(feature)) % 1009) - 504) / 407.3F;
    }
    for (std::size_t feature = 0; feature < window_words.size(); ++feature) {
        window_words[feature] = bf16_bits(float(int(hash(std::uint32_t(feature + 119)) % 257) - 128) / 63.7F);
    }
    for (std::size_t feature = 0; feature < compressed_words.size(); ++feature) {
        compressed_words[feature] = bf16_bits(float(int(hash(std::uint32_t(feature + 797)) % 257) - 128) / 79.3F);
    }
    DeviceBuffer query_storage(queries.size() * 4), window_storage(window_words.size() * 2),
                 compressed_storage(compressed_words.size() * 2), position_storage(tokens * 4),
                 sequence_storage(tokens * 4), selected_storage(selected.size() * 4),
                 sink_storage(sinks.size() * 4), output_storage(queries.size() * 4);
    query_storage.copy_from_host(queries.data(), queries.size() * 4);
    window_storage.copy_from_host(window_words.data(), window_words.size() * 2);
    compressed_storage.copy_from_host(compressed_words.data(), compressed_words.size() * 2);
    position_storage.copy_from_host(positions.data(), tokens * 4);
    sequence_storage.copy_from_host(sequence_ids.data(), tokens * 4);
    selected_storage.copy_from_host(selected.data(), selected.size() * 4);
    sink_storage.copy_from_host(sinks.data(), sinks.size() * 4);
    Tensor query(query_storage.p, DType::FP32, {width, head_count, tokens});
    Tensor bank(window_storage.p, DType::BF16, {width, ring, sequences});
    Tensor compressed(compressed_storage.p, DType::BF16, {width, compressed_rows, sequences});
    Tensor at(position_storage.p, DType::I32, {tokens});
    Tensor sequence(sequence_storage.p, DType::I32, {tokens});
    Tensor selection(selected_storage.p, DType::I32, {selected_count, tokens});
    Tensor sink(sink_storage.p, DType::FP32, {head_count});
    Tensor output(output_storage.p, DType::FP32, {width, head_count, tokens});
    const float scale = 1 / std::sqrt(float(width));
    for (const bool with_selected : {false, true}) {
        ops::sparse_mqa_fp32(query, bank, at, sequence, sink, 128,
            with_selected ? &compressed : nullptr, with_selected ? &selection : nullptr,
            scale, output, device.stream);
        device.synchronize();
        Row actual(queries.size()), expected(actual.size());
        output_storage.copy_to_host(actual.data(), actual.size() * 4);
        for (int token = 0; token < tokens; ++token) {
            std::vector<const std::uint16_t*> keys;
            for (int position = positions[token] - 127; position <= positions[token]; ++position) {
                keys.push_back(window_words.data() +
                    (sequence_ids[token] * ring + position % ring) * width);
            }
            if (with_selected) {
                for (int slot = 0; slot < selected_count; ++slot) {
                    const int row = selected[token * selected_count + slot];
                    if (row >= 0) {
                        keys.push_back(compressed_words.data() +
                            (sequence_ids[token] * compressed_rows + row) * width);
                    }
                }
            }
            for (int head = 0; head < head_count; ++head) {
                std::vector<double> scores(keys.size());
                double maximum = sinks[head];
                for (std::size_t row = 0; row < keys.size(); ++row) {
                    double dot = 0;
                    for (int feature = 0; feature < width; ++feature) {
                        const float key = std::bit_cast<float>(std::uint32_t(keys[row][feature]) << 16);
                        dot += double(queries[(token * head_count + head) * width + feature]) * key;
                    }
                    scores[row] = dot * scale;
                    maximum = std::max(maximum, scores[row]);
                }
                double denominator = std::exp(double(sinks[head]) - maximum);
                for (auto& score : scores) { score = std::exp(score - maximum); denominator += score; }
                for (int feature = 0; feature < width; ++feature) {
                    double sum = 0;
                    for (std::size_t row = 0; row < keys.size(); ++row) {
                        const float value = std::bit_cast<float>(std::uint32_t(keys[row][feature]) << 16);
                        sum += scores[row] * value;
                    }
                    expected[(token * head_count + head) * width + feature] = float(sum / denominator);
                }
            }
        }
        probe_error(actual, expected, with_selected ? "mqa_512_wrap_sink_duplicates" : "mqa_512_window_only");
    }
}

void primitive_probes(DeviceContext& device) {
    projection_probes(device);
    norm_probes(device);
    activation_probes(device);
    rounding_probes(device);
    rotary_probes(device);
    attention_probes(device);
    std::printf("dspark_fp32_probe coverage=original_GGUF_Q8_MXFP4_native_F32_BF16_weights "
                "norm_6144_18432_clamp_6144_rope_MQA_512_FP8_exact "
                "source=RAM_only_no_additional_fixture_files\n");
}

void head_probe(const Fixture& fixture, const Model& trunk, DeviceContext& device,
                const Matrix& normalized) {
    require(normalized.size() == block_tokens, "head probe requires five actual-oracle columns");
    Row words;
    for (const auto& row : normalized) { words.insert(words.end(), row.begin(), row.end()); }
    DeviceBuffer input_storage(words.size() * 4), output_storage(block_tokens * vocabulary * 4);
    input_storage.copy_from_host(words.data(), words.size() * 4);
    Tensor input(input_storage.p, DType::FP32, {hidden, block_tokens});
    Tensor output(output_storage.p, DType::FP32, {vocabulary, block_tokens});
    const auto& shared = trunk.weight("text/output_head");
    require(shared.qtype == QType::GGUF_Q8_0, "primary head must retain immutable original Q8_0 blocks");
    ops::projection_fp32(input, shared, output, device.stream);
    device.synchronize();
    Row actual(block_tokens * vocabulary);
    output_storage.copy_to_host(actual.data(), actual.size() * 4);
    const double unit = std::ldexp(1.0, -24);
    const double gamma = (hidden + 1) * unit / (1 - (hidden + 1) * unit);
    double largest = 0, fraction = 0;
    for (int token = 0; token < block_tokens; ++token) {
        for (int row = 0; row < vocabulary; ++row) {
            double sum = 0, magnitude = 0;
            for (int feature = 0; feature < hidden; ++feature) {
                const double product = double(normalized[token][feature]) *
                    fixture.head.decoded[row * hidden + feature];
                sum += product;
                magnitude += std::abs(product);
            }
            const auto error = std::abs(double(actual[token * vocabulary + row]) - sum);
            const auto bound = gamma * magnitude + 1e-30;
            require(std::isfinite(actual[token * vocabulary + row]) && error <= bound,
                    "shared Q8_0 head exceeds independently derived FP32 accumulation bound");
            largest = std::max(largest, error);
            fraction = std::max(fraction, error / bound);
        }
    }
    std::printf("dspark_forward shared_Q8_0_head=CUDA_FP64_dot_checked max_abs_error=%.9g "
                "max_fraction_gammaK_sumabs=%.9g\n", largest, fraction);
    DeviceBuffer bf16_weights(fixture.bf16_head.bytes.size());
    bf16_weights.copy_from_host(fixture.bf16_head.bytes.data(), fixture.bf16_head.bytes.size());
    Weight weights;
    weights.qtype = QType::BF16;
    weights.layout = QuantLayout::Contiguous;
    weights.qdata = weights.payload = bf16_weights.p;
    weights.payload_bytes = fixture.bf16_head.bytes.size();
    weights.n = weights.shape[0] = weights.padded_shape[0] = vocabulary;
    weights.k = weights.shape[1] = weights.padded_shape[1] = hidden;
    weights.ndim = 2;
    ops::projection_fp32(input, weights, output, device.stream);
    device.synchronize();
    output_storage.copy_to_host(actual.data(), actual.size() * 4);
    largest = 0;
    for (int token = 0; token < block_tokens; ++token) {
        for (int row = 0; row < vocabulary; ++row) {
            double sum = 0, magnitude = 0;
            for (int feature = 0; feature < hidden; ++feature) {
                const double product = double(normalized[token][feature]) *
                    fixture.bf16_head.decoded[row * hidden + feature];
                sum += product;
                magnitude += std::abs(product);
            }
            const auto error = std::abs(double(actual[token * vocabulary + row]) - sum);
            require(std::isfinite(actual[token * vocabulary + row]) && error <= gamma * magnitude + 1e-30,
                    "optional BF16 primitive exceeds independently derived FP32 accumulation bound");
            largest = std::max(largest, error);
        }
    }
    std::printf("dspark_forward optional_BF16_primitive_only=CUDA_FP64_dot_checked "
                "max_abs_error=%.9g not_a_target_forward_claim=1\n", largest);
}

void run(const Fixture& fixture, const Model& trunk, DeviceContext& device, bool resident,
         bool upload_pipeline = false) {
    DSparkLoadOptions load;
    load.device = &device;
    load.resident_dense = resident;
    load.max_device_bytes = 4ULL << 20;
    DSparkModel model(fixture.draft_path, load);
    DSparkProgram program(model, trunk, device, 4096,
                         {4ULL << 20, 1ULL << 20, upload_pipeline});
    require(program.expert_upload_pipeline_available() == upload_pipeline,
            "expert upload preparation differs from the requested allocation plan");
    const auto reserved_bytes = program.device_bytes();
    require(program.expert_upload_pipeline_host_bytes() ==
                program.expert_upload_pipeline_device_bytes() &&
                (program.expert_upload_pipeline_host_bytes() != 0) == upload_pipeline,
            "expert upload slots have inconsistent host/device accounting");
    require(reserved_bytes >= (5ULL << 20) + program.expert_upload_pipeline_device_bytes(),
            "expert upload device slots are missing from program accounting");
    if (!upload_pipeline) {
        bool rejected = false;
        try { program.set_expert_upload_pipeline(true); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "unreserved expert upload pipeline was enabled");
        program.set_expert_upload_pipeline(false);
    }
    Oracle oracle{fixture};
    std::printf("dspark_forward placement=%s immutable_device_bytes=%llu program_device_bytes=%llu\n",
        resident ? "resident_dense_host_experts" : "all_host_staged",
        static_cast<unsigned long long>(model.device_bytes()),
        static_cast<unsigned long long>(program.device_bytes()));
    const auto initial = means(0, 3);
    std::array<Row, 3> taps;
    std::array<std::span<const float>, 3> tap_views;
    for (int tap = 0; tap < 3; ++tap) {
        taps[tap].resize(3 * streams * hidden);
        for (int token = 0; token < 3; ++token) {
            for (int branch = 0; branch < streams; ++branch) {
                for (int feature = 0; feature < hidden; ++feature) {
                    taps[tap][(token * streams + branch) * hidden + feature] =
                        initial[(token * 3 + tap) * hidden + feature] + float(branch - 1) / 32 - 1.0F / 64;
                }
            }
        }
        tap_views[tap] = taps[tap];
    }
    Row initial_means(initial.size());
    for (int token = 0; token < 3; ++token) {
        for (int tap = 0; tap < 3; ++tap) {
            for (int feature = 0; feature < hidden; ++feature) {
                float sum = 0;
                for (int branch = 0; branch < streams; ++branch) {
                    sum += taps[tap][(token * streams + branch) * hidden + feature];
                }
                initial_means[(token * 3 + tap) * hidden + feature] = sum / streams;
            }
        }
    }
    program.seed_streams(0, tap_views, 3);
    oracle.seed(0, initial_means, 3);
    const auto saved = program.save_state();
    for (int maximum = 1; maximum <= block_tokens; ++maximum) {
        if (upload_pipeline) {
            program.set_expert_upload_pipeline(false);
            const auto ordinary = program.draft(11, maximum);
            program.set_expert_upload_pipeline(true);
            const auto pipelined = program.draft(11, maximum);
            require(program.device_bytes() == reserved_bytes &&
                        program.expert_upload_pipeline_enabled(),
                    "expert upload runtime switch changed its reserved allocation");
            require(ordinary.block_position == pipelined.block_position &&
                        ordinary.tokens == pipelined.tokens &&
                        ordinary.confidence.size() == pipelined.confidence.size() &&
                        std::memcmp(ordinary.confidence.data(), pipelined.confidence.data(),
                                    ordinary.confidence.size() * sizeof(float)) == 0,
                    "expert upload pipeline changed draft tokens or confidence bits");
            std::printf("dspark_forward upload_pipeline_bitwise=PASS drafts=%d\n", maximum);
        }
        compare(program.draft(11, maximum), oracle.draft(11, maximum), "short-window-width");
        require(program.position() == 3, "draft changed committed position");
    }
    const auto expected = oracle.draft(11, 5);
    const auto appended = means(3, 4);
    program.seed(3, appended, 4);
    oracle.seed(3, appended, 4);
    compare(program.draft(19), oracle.draft(19, 5), "append");
    program.restore_state(saved);
    compare(program.draft(11), expected, "rejection-restore");
    program.reset();
    require(program.position() == 0 && program.earliest_valid_position() == 0, "reset retained history");
    const auto long_prompt = means(0, 135);
    program.seed(0, long_prompt, 135);
    oracle.seed(0, long_prompt, 135, true);
    const auto long_expected = oracle.draft(23, 5);
    const auto long_saved = program.save_state();
    compare(program.draft(23), long_expected, "ring-wrap-135");
    program.reset();
    const auto tail = std::span(long_prompt).subspan(std::size_t(6) * 3 * hidden);
    program.seed_rebase(6, tail, 129);
    oracle.seed(6, tail, 129, true);
    compare(program.draft(23), oracle.draft(23, 5), "rebase-129");
    program.restore_state(long_saved);
    compare(program.draft(23), long_expected, "wrapped-restore");
    const auto baseline = program.draft(23);
    Row changed(tail.begin(), tail.end());
    for (std::size_t feature = 0; feature < std::size_t(window) * 3 * hidden; ++feature) {
        changed[feature] = -changed[feature];
    }
    program.seed_rebase(6, changed, 129);
    oracle.seed(6, changed, 129, true);
    const auto perturbed = program.draft(23);
    compare(perturbed, oracle.draft(23, 5), "history-only-perturbation");
    float history_delta = 0;
    for (std::size_t index = 0; index < baseline.confidence.size(); ++index) {
        history_delta = std::max(history_delta, std::abs(baseline.confidence[index] - perturbed.confidence[index]));
    }
    require(baseline.tokens != perturbed.tokens || history_delta > 1e-6F,
            "same-position history perturbation did not change actual CUDA output");
    std::printf("dspark_forward same_anchor_position_history_only_confidence_delta=%.9g "
                "token_change=%d oracle_unique_expert_ids=%zu\n", double(history_delta),
                int(baseline.tokens != perturbed.tokens), oracle.routed_ids.size());
    head_probe(fixture, trunk, device, oracle.final_normalized);
    require(oracle.minimum_margin > 1e-3, "oracle logits are too near-tied to qualify exact draft IDs");
    require(oracle.clamped > 0 && oracle.routed > 0 && oracle.routed_ids.size() > 3,
            "synthetic fixture did not exercise clamped/input-dependent routed MoE");
    std::printf("dspark_forward evidence=actual_seed_draft_cuda min_logit_margin=%.9g "
                "clamped_products=%llu routed_expert_jobs=%llu\n", oracle.minimum_margin,
                static_cast<unsigned long long>(oracle.clamped), static_cast<unsigned long long>(oracle.routed));
}

}

int main() {
    try {
        int count = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            (status == cudaSuccess && count == 0)) {
            std::printf("SKIP dspark_forward: CUDA unavailable; no forward qualification performed\n");
            return 77;
        }
        CUDA_CHECK(status);
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        if (selected == nullptr) { selected = std::getenv("INFERNIX_CUDA_DEVICE"); }
        DeviceContext device(selected == nullptr ? 0 : std::stoi(selected));
        primitive_probes(device);
        Fixture fixture;
        std::array<DeviceContext*, 1> devices{&device};
        const std::array<std::uint32_t, 1> ends{40};
        Model trunk(fixture.trunk_path, devices, ends);
        std::printf("dspark_forward boundary_contract=checkpoint_F32_activations_original_GGUF_weights "
                    "norm=F32_collapse_RMS_F32_output rope=F32 "
                    "KV_and_O=explicit_E4M3_per32 gate_up_and_product=F32 "
                    "moe=ascending_experts_predown_routing_shared_last "
                    "head=shared_original_Q8_0_blocks_times_F32_final_norm_to_FP32 "
                    "confidence=unnormalized_hidden_and_previous_Markov_embedding "
                    "attention=FP64 scalar_oracle=independent_no_GPU_math_helpers\n");
        std::printf("dspark_forward confidence_envelope_derivation=sigmoid_derivative_le_1/4 "
                    "declared_logit_budget=0.0012 implies_absolute_budget=0.0003 "
                    "both_enforced_not_a_formal_discontinuous_full_graph_error_bound "
                    "coverage_gap=no_intermediate_hidden_or_logit_export_no_target_Program_forward\n");
        run(fixture, trunk, device, false);
        run(fixture, trunk, device, true);
        run(fixture, trunk, device, true, true);
        std::printf("PASS dspark_forward: bounded actual CUDA fixture, not production-checkpoint parity\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL dspark_forward (no unsupported-math skip): %s\n", error.what());
        return 1;
    }
}
