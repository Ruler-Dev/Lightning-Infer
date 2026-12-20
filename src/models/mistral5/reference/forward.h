// Mistral 5 reference forward on the CPU: the oracle for the GPU program.
//
// One token at a time, FP64 arithmetic over weights dequantised from the artifact exactly as
// stored. It follows DwarfStar's independent reference (gguf-tools/mistral5_convert.py,
// reference_forward) step by step. It is slow by design: every dense matrix of the model is
// multiplied on the CPU for each token.
#pragma once

#include "artifact/reader.h"
#include "models/mistral5/config.h"
#include "models/mistral5/gguf_storage.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace infernix::models::mistral5::reference {

using Vector = std::vector<double>;

struct StepTrace {
    // Routed experts of each MoE block, in rank order, for the last token.
    std::vector<std::vector<std::uint32_t>> experts;
};

class Forward {
public:
    explicit Forward(const std::filesystem::path& artifact, unsigned threads = 0);
    ~Forward();

    [[nodiscard]] const TextConfig& config() const noexcept { return config_; }
    [[nodiscard]] const artifact::Reader& reader() const noexcept { return reader_; }
    [[nodiscard]] std::size_t position() const noexcept { return position_; }

    // Advances the sequence by one token and returns the normed final hidden state.
    const Vector& step(std::int32_t token);
    // Logits of the last step over the whole vocabulary.
    [[nodiscard]] Vector logits() const;
    [[nodiscard]] const StepTrace& trace() const noexcept { return trace_; }
    void reset();
    // Independent MTP sequence. Input is a previous final-normalized target
    // hidden row and the committed successor token. Appends one private KV row.
    [[nodiscard]] Vector mtp(std::span<const float> hidden, std::int32_t token, Vector* next_hidden = nullptr);

private:
    struct Tensor;
    struct BlockState;

    const Tensor& tensor(const std::string& id) const;
    [[nodiscard]] std::span<const float> values(const std::string& id) const;
    void matvec(const Tensor& matrix, const Vector& input, Vector& output) const;
    [[nodiscard]] Vector project(const std::string& id, const Vector& input) const;
    [[nodiscard]] Vector read(const std::vector<Vector>& residual, const std::string& id) const;
    void write(std::vector<Vector>& residual, const Vector& update, const std::string& prefix) const;
    [[nodiscard]] Vector rms(const Vector& input, const std::string& gain) const;
    [[nodiscard]] Vector gdp(std::size_t block, const Vector& input);
    [[nodiscard]] Vector attention(std::size_t block, const Vector& input);
    [[nodiscard]] Vector moe(std::size_t block, const Vector& routed, const Vector& shared);
    [[nodiscard]] Tensor load_expert(const StoredMatrix& stored) const;

    artifact::Reader reader_;
    TextConfig config_;
    std::unique_ptr<GgufStorage> storage_;
    unsigned threads_ = 1;
    mutable std::map<std::string, std::unique_ptr<Tensor>> tensors_;
    std::vector<std::unique_ptr<BlockState>> states_;
    std::size_t position_ = 0;
    Vector hidden_;
    StepTrace trace_;
};

} // namespace infernix::models::mistral5::reference
