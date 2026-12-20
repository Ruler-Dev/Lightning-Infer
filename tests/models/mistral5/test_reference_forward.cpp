// Mistral 5 CPU reference forward against DwarfStar's independent Python reference.
//   infernix_mistral5_reference_test <model.infernix> <tokens,comma,separated> <logits.f32>
// logits.f32 is [tokens][vocab] FP32 as `mistral5_convert.py --synthetic-mini --ref-out` writes.
#include "models/mistral5/reference/forward.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

using infernix::models::mistral5::reference::Forward;

int main(int argc, char** argv) try {
    if (argc != 4) {
        std::cout << "SKIP: pass the artifact, the token ids and the reference logits\n";
        return 77;
    }
    Forward forward(argv[1]);
    std::vector<int> tokens;
    std::stringstream list(argv[2]);
    for (std::string item; std::getline(list, item, ',');) { tokens.push_back(std::stoi(item)); }
    const std::size_t vocab = forward.config().vocab_size;
    std::vector<float> want(tokens.size() * vocab);
    std::ifstream stream(argv[3], std::ios::binary);
    stream.read(reinterpret_cast<char*>(want.data()), static_cast<std::streamsize>(want.size() * 4));
    if (stream.gcount() != static_cast<std::streamsize>(want.size() * 4) || stream.peek() != EOF) {
        throw std::runtime_error("reference logits do not hold [tokens][vocab] FP32 values");
    }

    double worst = 0, worst_relative = 0;
    bool same_argmax = true;
    for (std::size_t position = 0; position < tokens.size(); ++position) {
        forward.step(tokens[position]);
        const auto got  = forward.logits();
        const float* row = &want[position * vocab];
        double scale = 0;
        for (std::size_t id = 0; id < vocab; ++id) { scale = std::max(scale, std::abs(double{row[id]})); }
        double error = 0;
        for (std::size_t id = 0; id < vocab; ++id) { error = std::max(error, std::abs(got[id] - row[id])); }
        const auto mine   = std::max_element(got.begin(), got.end()) - got.begin();
        const auto theirs = std::max_element(row, row + vocab) - row;
        same_argmax       = same_argmax && mine == theirs;
        worst             = std::max(worst, error);
        worst_relative    = std::max(worst_relative, error / scale);
        std::cout << "position " << position << " token " << tokens[position] << " argmax " << mine
                  << " (reference " << theirs << ") max|diff| " << error << " max|logit| " << scale << '\n';
    }
    std::cout << "worst max|diff| " << worst << ", relative to the row maximum " << worst_relative << '\n';
    // The reference file is FP32 from FP64 arithmetic; this forward is FP64 over the same weights.
    if (!same_argmax || !(worst_relative < 1e-5)) {
        std::cerr << "FAIL: logits differ from the reference\n";
        return 1;
    }
    std::cout << "PASS: Mistral 5 reference forward, " << tokens.size() << " positions\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
