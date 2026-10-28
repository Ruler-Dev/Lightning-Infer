#pragma once

#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::deepseek_v41::detail {

class NonfiniteResidual : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

template <typename Segments, typename Function>
auto guard_finite(Segments& segments, Function&& function) {
    for (auto& segment : segments) {
        segment->finite_armed = segment->finite_readback = false;
    }
    try {
        return std::forward<Function>(function)();
    } catch (const NonfiniteResidual&) {
        for (auto& segment : segments) { segment->scope_events.discard(); }
        throw;
    } catch (...) {
        for (auto& segment : segments) { segment->scope_events.discard(); }
        std::string message;
        for (auto& segment : segments) {
            if (segment->finite_failure(message)) { throw NonfiniteResidual(message); }
        }
        throw;
    }
}

}
