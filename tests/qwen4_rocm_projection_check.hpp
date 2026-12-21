#pragma once

#include "models/qwen4/rocm/model.hpp"
#include <cstdio>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// A common loader error would affect both streamed prefill paths.
// Check decode views, bytes and padding directly against the BF16 checkpoint.
static void check_projections(ink::Qwen4Model& m) {
    using B = __hip_bfloat16;
    using Part = std::pair<std::string, const B*>;
    size_t checked = 0;
    std::vector<uint8_t> expected, actual;
    auto check = [&](const B* stack, std::initializer_list<Part> parts, int row_multiple = 1) {
        for (const auto& p : parts)
            if (m.st.info(p.first).dtype != "BF16") return;
        size_t used = 0;
        for (const auto& [name, view] : parts) {
            if (!stack || stack + used / sizeof(B) != view)
                throw std::runtime_error("Unexpected decode view for " + name);
            const size_t bytes = m.st.info(name).nbytes;
            expected.resize(used + bytes);
            m.st.read_into(name, expected.data() + used, bytes);
            used += bytes;
        }
        const size_t align = row_multiple * m.st.info(parts.begin()->first).shape.back() * sizeof(B);
        expected.resize((used + align - 1) / align * align, 0);
        actual.resize(expected.size());
        if (hipMemcpy(actual.data(), stack, actual.size(), hipMemcpyDeviceToHost) != hipSuccess ||
            actual != expected)
            throw std::runtime_error("BF16 stack differs from checkpoint for " + parts.begin()->first);
        checked += used;
    };
    for (size_t l = 0; l < m.layers.size(); ++l) {
        const auto& w = m.layers[l];
        const std::string root = "model.language_model.layers." + std::to_string(l);
        auto hc = [&](const std::string& prefix, const auto& weights) {
            check(weights.down_inj_weight, {
                {prefix + ".input_mix_weight_down.weight", weights.input_mix_weight_down},
                {prefix + ".block_inject_weight.weight", weights.block_inject_weight}}, 16);
        };
        hc(root + ".attn_hyper_connection", w.attn_hc);
        hc(root + ".mlp_hyper_connection", w.mlp_hc);
        if (w.is_linear) {
            check(w.lin_in_proj_qkvzab, {
                {root + ".linear_attn.in_proj_qkv.weight", w.lin_in_proj_qkv},
                {root + ".linear_attn.in_proj_z.weight", w.lin_in_proj_z},
                {root + ".linear_attn.in_proj_a.weight", w.lin_in_proj_a},
                {root + ".linear_attn.in_proj_b.weight", w.lin_in_proj_b}});
        } else {
            check(w.attn_qkvi_proj, {
                {root + ".self_attn.q_proj.weight", w.attn_q_proj},
                {root + ".self_attn.k_proj.weight", w.attn_k_proj},
                {root + ".self_attn.v_proj.weight", w.attn_v_proj},
                {root + ".self_attn.indexer.index_qk_proj.weight", w.idx_qk_proj}});
        }
        check(w.shared_gu_glogit, {
            {root + ".mlp.gate.weight", w.moe_gate},
            {root + ".mlp.shared_expert.gate_proj.weight", w.shared_gate_proj},
            {root + ".mlp.shared_expert.up_proj.weight", w.shared_up_proj},
            {root + ".mlp.shared_expert_gate.weight", w.shared_expert_gate}}, 16);
    }
    if (!checked) throw std::runtime_error("No shared BF16 projections were checked");
    std::printf("Checked %zu shared BF16 projection bytes against checkpoint\n", checked);
}
