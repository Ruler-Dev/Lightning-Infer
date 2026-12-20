#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/weight_view.h"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Exception, class Callback>
void rejects(Callback callback) {
    try { callback(); }
    catch (const Exception&) { return; }
    throw std::runtime_error("invalid GGUF geometry was accepted");
}

int main(int argc, char** argv) {
    try {
        constexpr std::array formats = {
            QType::GGUF_Q8_0, QType::GGUF_Q5_K, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XS,
            QType::GGUF_IQ3_XXS, QType::GGUF_IQ1_S, QType::GGUF_IQ4_NL, QType::GGUF_IQ2_S,
            QType::GGUF_IQ1_M, QType::GGUF_MXFP4, QType::GGUF_Q6_K, QType::GGUF_IQ3_S,
            QType::GGUF_Q2_K};
        for (const auto format : formats) {
            const auto block = gguf_block_shape(format);
            const auto width = 3ULL * block.elements;
            const auto geometry = weight_geometry(format, QuantLayout::GgufBlocks,
                                                   std::array<std::uint64_t, 2>{5, width});
            require(geometry.bytes == 15ULL * block.bytes && geometry.scale_bytes == 0 &&
                    geometry.high_bytes == 0 && geometry.code_bytes_per_row == 3ULL * block.bytes,
                    "GGUF geometry changed original stored row bytes");
            require(artifact::parse_format(artifact::format_name(format)) == format,
                    "GGUF format name failed round trip");
            std::vector<std::byte> bytes(geometry.bytes);
            const WeightParent parent{geometry, bytes.data()};
            const WeightView view{{2, width}, {{&parent, width, 3 * width}}};
            const auto weight = native_weight(view);
            require(weight.qdata == bytes.data() + 3 * block.bytes && !weight.scales &&
                    !weight.qhigh && weight.n == 2 && weight.k == width && weight.qtype == format,
                    "native GGUF rows changed their original block origin");
            rejects<std::invalid_argument>([&] { (void)weight_scale_offset(geometry, 0, 0); });
            rejects<std::invalid_argument>([&] {
                (void)weight_geometry(format, QuantLayout::GgufBlocks,
                                      std::array<std::uint64_t, 2>{5, width + 1});
            });
        }
        // Original wire layouts (llama.cpp ggml-common.h): Q6_K = ql[128] qh[64] int8 scales[16]
        // FP16 d; IQ3_S = FP16 d qs[64] qh[8] signs[32] scales[4]; 256 values per block.
        require(gguf_block_shape(QType::GGUF_Q6_K).elements == 256 &&
                    gguf_block_shape(QType::GGUF_Q6_K).bytes == 128 + 64 + 16 + 2 &&
                    gguf_block_shape(QType::GGUF_IQ3_S).elements == 256 &&
                    gguf_block_shape(QType::GGUF_IQ3_S).bytes == 2 + 64 + 8 + 32 + 4,
                "Q6_K/IQ3_S block shapes differ from GGML wire layouts");
        // Q2_K = scales[16] qs[64] FP16 d FP16 dmin.
        require(gguf_block_shape(QType::GGUF_Q2_K).elements == 256 &&
                    gguf_block_shape(QType::GGUF_Q2_K).bytes == 16 + 64 + 2 + 2,
                "Q2_K block shape differs from the GGML wire layout");
        require(artifact::format_name(QType::GGUF_Q6_K) != artifact::format_name(QType::GGUF_Q5_K) &&
                    artifact::format_name(QType::GGUF_IQ3_S) !=
                        artifact::format_name(QType::GGUF_IQ3_XXS),
                "Q6_K/IQ3_S format names collide with existing formats");
        rejects<std::invalid_argument>([] {
            (void)weight_geometry(QType::BF16, QuantLayout::GgufBlocks,
                                  std::array<std::uint64_t, 2>{5, 256});
        });
        rejects<std::invalid_argument>([] {
            (void)weight_geometry(QType::GGUF_IQ1_M, QuantLayout::GgufBlocks,
                                  std::array<std::uint64_t, 1>{256});
        });
        rejects<std::overflow_error>([] {
            (void)weight_geometry(QType::GGUF_Q5_K, QuantLayout::GgufBlocks,
                                  std::array<std::uint64_t, 2>{
                                      std::numeric_limits<std::uint64_t>::max() / 128, 256});
        });
        if (argc == 2) {
            artifact::Reader reader(argv[1]);
            for (std::size_t index = 0; index < reader.directory().objects.size(); ++index) {
                reader.validate_object({index});
            }
            std::cout << "native v3 object validation passed\n";
        }
        std::cout << "GGUF geometry and native row binding passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
