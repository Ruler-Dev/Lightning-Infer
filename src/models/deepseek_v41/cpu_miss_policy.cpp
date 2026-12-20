#include "models/deepseek_v41/cpu_miss_policy.h"

#if defined(_WIN32)
#    include <windows.h>
#endif

namespace infernix::models::deepseek_v41 {

double sample_system_cpu_load(CpuLoadMeter& meter) {
#if defined(_WIN32)
    FILETIME idle{}, kernel{}, user{};
    if (GetSystemTimes(&idle, &kernel, &user)) {
        const auto ticks = [](const FILETIME& time) {
            return (std::uint64_t(time.dwHighDateTime) << 32) | time.dwLowDateTime;
        };
        return meter.observe(ticks(idle), ticks(kernel), ticks(user));
    }
#else
    (void)meter;
#endif
    return 0;
}

} // namespace infernix::models::deepseek_v41
