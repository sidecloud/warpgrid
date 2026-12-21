#pragma once
#include "models/qwen4/rocm/model.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace ink {

struct Qwen4MtpBenchStats {
    int steps = 0, drafted = 0, accepted = 0;
    double draft_ms = 0., verify_ms = 0.;

    void print(int k, double seconds) const {
        if (!steps) return;
        std::printf("MTP: k=%d, steps=%d, accept=%d/%d (%.1f%%), mean_a=%.2f tok/step, "
                    "step_ms=%.2f (draft=%.2f + verify=%.2f)\n",
                    k, steps, accepted, drafted, 100. * accepted / drafted,
                    double(steps + accepted) / steps, seconds * 1000. / steps,
                    draft_ms / steps, verify_ms / steps);
    }
};

// The prefill argmax is already available. Only count subsequent tokens.
// Chat stops at EOS while synthetic benchmarks consume the whole budget.
template<class Emit>
Qwen4MtpBenchStats bench_qwen4_mtp(Qwen4Model& m, int32_t anchor, int pos, int budget, Emit emit) {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    if (!m.mtp.enabled || m.draft_k < 1 || m.draft_k > 2)
        throw std::logic_error("Expected native Qwen4 MTP with one or two proposals");
    Qwen4MtpBenchStats stats;
    int remaining = std::min(budget, m.max_seq_len - pos);
    while (remaining > 0) {
        const int n = std::min(m.draft_k, remaining - 1);
        if (!n) {
            emit(m.forward_and_greedy(&anchor, 1, pos));
            break;
        }
        int32_t in[3] = {anchor}, out[3];
        const auto start = Clock::now();
        m.draft_tokens(anchor, pos, n, in + 1);
        const auto drafted = Clock::now();
        m.forward_verify_greedy(in, n + 1, pos, out);
        stats.draft_ms += Ms(drafted - start).count();
        stats.verify_ms += Ms(Clock::now() - drafted).count();

        int take = 1;
        while (take <= n && in[take] == out[take - 1]) ++take;
        if (take <= n) m.rollback_conv_states(take);
        m.commit_dspark_context(take, pos);
        ++stats.steps;
        stats.drafted += n;
        stats.accepted += take - 1;
        remaining -= take;
        pos += take;
        anchor = out[take - 1];
        for (int i = 0; i < take; ++i) {
            if (!emit(out[i])) {
                remaining = 0;
                break;
            }
        }
    }
    // The final commit can still be in flight when verification returns.
    if (hipStreamSynchronize(m.stream) != hipSuccess)
        throw std::runtime_error("Qwen4 MTP benchmark stream sync failed");
    return stats;
}

} // namespace ink
