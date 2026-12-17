// GPU integration test for the native BF16 MTP head on gfx1100.
// Compare every accepted greedy token and its entire BF16 logit row.
// Exclude validation copies and include rollback/commit in the timings.
#include "models/qwen4/rocm/model.hpp"
#include "models/qwen4/rocm/mtp_bench.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Model = ink::Qwen4Model;
constexpr int steps = 128;

struct Result {
    int32_t first = -1;
    std::vector<int32_t> tokens;
    std::vector<uint16_t> logits;
};

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void sync(Model& m) {
    if (hipStreamSynchronize(m.stream) != hipSuccess) throw std::runtime_error("stream sync failed");
}

// A common loader error would affect both greedy and speculative logits.
// Check decode views, bytes and padding directly against the BF16 checkpoint.
void check_projections(Model& m) {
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
    std::printf("Checked %zu shared BF16 projection bytes against checkpoint\n", checked);
}

int32_t prefill(Model& m, const std::vector<int32_t>& ids, int pos, int end) {
    if (!pos) m.reset_cache();
    sync(m);
    const auto t = Clock::now();
    const int start = pos;
    int32_t token = -1;
    while (pos < end) {
        const int n = std::min(m.prefill_mega_chunk_size(), end - pos);
        token = m.forward_and_greedy(ids.data() + pos, n, pos);
        pos += n;
    }
    std::printf("prefill start=%d end=%d first=%d tok/s=%.2f\n", start, end, token,
                (end - start) * 1000. / elapsed(t));
    return token;
}

Result run(Model& m, int pos, int32_t token, int k, const Result* force = nullptr, int length = steps) {
    m.mtp.enabled = k != 0;
    const int prompt = pos;
    const auto misses = m.cold_lru.misses();
    Result result;
    result.first = token;
    int32_t next = result.first;
    result.logits.resize((size_t)length * m.cfg.vocab_size);
    double draft_ms = 0, verify_ms = 0, commit_ms = 0;
    int rounds = 0, accepted = 0, drafted = 0;
    for (int i = 0; i < length;) {
        const int n = std::min(k, length - i - 1);
        int32_t in[3] = {next}, out[3] = {};
        int take = 1;
        auto start = Clock::now();
        if (!n) {
            out[0] = m.forward_and_greedy(&next, 1, pos);
            verify_ms += elapsed(start);
        } else {
            m.draft_tokens(next, pos, n, in + 1);
            draft_ms += elapsed(start);
            if (force) {
                // Alternate rejecting the first and the second draft, then
                // accepting both. This exercises all QSA tail boundaries.
                for (int j = 0; j < n; ++j)
                    in[j + 1] = (force->tokens[i + j] + (j == rounds % 3)) % m.cfg.vocab_size;
            }
            start = Clock::now();
            m.forward_verify_greedy(in, n + 1, pos, out);
            verify_ms += elapsed(start);
            start = Clock::now();
            while (take <= n && in[take] == out[take - 1]) ++take;
            if (force && take != 1 + std::min(n, rounds % 3))
                throw std::runtime_error("Unexpected acceptance in forced rollback test");
            if (take <= n) m.rollback_conv_states(take);
            m.commit_dspark_context(take, pos);
            sync(m);
            commit_ms += elapsed(start);
            accepted += take - 1;
            drafted += n;
        }
        if (hipMemcpy(result.logits.data() + (size_t)i * m.cfg.vocab_size, m.d_logits,
                      (size_t)take * m.cfg.vocab_size * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess)
            throw std::runtime_error("logit copy failed");
        result.tokens.insert(result.tokens.end(), out, out + take);
        next = out[take - 1];
        pos += take;
        i += take;
        ++rounds;
    }
    std::printf("prompt=%d k=%d forced=%d first=%d misses=%llu tok/s=%.2f rounds=%d accept=%d/%d "
                "draft_ms=%.3f verify_ms=%.3f commit_ms=%.3f fast=%d\n",
                prompt, k, int(force != nullptr), result.first,
                static_cast<unsigned long long>(m.cold_lru.misses() - misses),
                1000 * length / (draft_ms + verify_ms + commit_ms), rounds, accepted, drafted,
                draft_ms / rounds, verify_ms / rounds, commit_ms / rounds, int(k && m.mtp.fast_verify));
    for (auto x : result.logits)
        if ((x & 0x7f80) == 0x7f80) throw std::runtime_error("non-finite BF16 logit");
    return result;
}

bool compare(const Result& ref, const Result& got, int vocab) {
    auto [a, b] = std::mismatch(got.tokens.begin(), got.tokens.end(), ref.tokens.begin());
    auto [c, d] = std::mismatch(got.logits.begin(), got.logits.end(), ref.logits.begin());
    if (ref.first != got.first) std::fprintf(stderr, "Different first token\n");
    if (a != got.tokens.end())
        std::fprintf(stderr, "Token mismatch at %td: %d vs %d\n", a - got.tokens.begin(), *a, *b);
    if (c != got.logits.end())
        std::fprintf(stderr, "Logit mismatch at row %td index %td: %04x vs %04x\n",
                     (c - got.logits.begin()) / vocab, (c - got.logits.begin()) % vocab, *c, *d);
    return ref.first == got.first && a == got.tokens.end() && c == got.logits.end();
}

// During an append-only replay the head never rewrites prefix KV rows
// before pos-1. The next anchor will overwrite pos-1. Preserve the pending
// hidden row and the unfinished four-token group alongside the target snapshot.
struct Boundary {
    uint16_t last[8192], tail[4 * 128];
    int pos;
    explicit Boundary(Model& m) : pos(m.mtp.position) {
        m.save_boundary_snapshot(0, 0);
        sync(m);
        if (hipMemcpy(last, m.mtp.last, sizeof(last), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(tail, m.mtp.tail, sizeof(tail), hipMemcpyDeviceToHost) != hipSuccess)
            throw std::runtime_error("MTP snapshot failed");
    }
    void restore(Model& m) const {
        m.restore_boundary_snapshot(0, 0);
        sync(m);
        if (m.slot_prefilled_pos.at(0) != pos || m.mtp.position != -1 ||
            hipMemcpy(m.mtp.last, last, sizeof(last), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(m.mtp.tail, tail, sizeof(tail), hipMemcpyHostToDevice) != hipSuccess)
            throw std::runtime_error("MTP snapshot restore failed");
        m.mtp.enabled = true;
        m.mtp.position = pos;
    }
};

template<class Restore>
bool check_bench(Model& m, int n, Restore restore, const Result& ref) {
    // Exercise the two CLI modes against the independent single-token run.
    // The last prefix has exactly 'steps' free positions in the context.
    const int saved_k = m.draft_k;
    bool ok = true;
    for (int k : {1, 2}) {
        m.draft_k = k;
        for (auto [budget, stop] : {std::pair{steps + 1, steps + 1}, {1, steps}, {steps, 1}}) {
            std::vector<int32_t> emitted;
            auto stats = ink::bench_qwen4_mtp(m, restore(k), n, budget, [&](int32_t token) {
                emitted.push_back(token);
                return int(emitted.size()) < stop;
            });
            const int expected = std::min({budget, stop, steps});
            ok &= int(emitted.size()) == expected &&
                  std::equal(emitted.begin(), emitted.end(), ref.tokens.begin());
            ok &= (budget == 1 ? stats.steps == 0 : stats.steps > 0 && stats.drafted >= k);
        }
    }
    m.draft_k = saved_k;
    std::printf("MTP benchmark token limits and early stop %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

template<class Restore>
bool check(Model& m, int n, Restore restore, int repeats, bool paired) {
    const bool fast = m.mtp.fast_verify;
    if (paired && !fast) throw std::runtime_error("Paired test requires fast MTP verification");
    std::puts("warmup");
    auto ref = run(m, n, restore(0), 0);
    bool ok = compare(ref, run(m, n, restore(2), 2, &ref, 16), m.cfg.vocab_size);
    for (int i = 0; i < repeats; ++i) {
        std::printf("trial=%d\n", i + 1);
        for (int j = 0; j < 3; ++j) {
            const int k = (i + j) % 3;
            // Alternate the two paths within each width to limit cache-order effects.
            const int variants = paired && k ? 2 : 1;
            for (int v = 0; v < variants; ++v) {
                m.mtp.fast_verify = variants == 1 ? fast : bool((i + k + v) % 2);
                ok &= compare(ref, run(m, n, restore(k), k), m.cfg.vocab_size);
            }
            m.mtp.fast_verify = fast;
        }
    }
    if (n + steps == m.max_seq_len) ok &= check_bench(m, n, restore, ref);
    return ok;
}
std::vector<int32_t> message(const ink::Tokenizer& tok, const char* text) {
    json::Value req, msg;
    req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "none"};
    req["messages"].type = json::Value::Array;
    msg["role"] = json::Value{json::Value::String, false, 0, "user"};
    msg["content"] = json::Value{json::Value::String, false, 0, text};
    req["messages"].arr.push_back(std::move(msg));
    return tok.encode_chat(req);
}

// Parity alone would also pass if both paths returned garbage.
bool arithmetic(Model& m, const ink::Tokenizer& tok) {
    auto ids = message(tok, "Calcule 37 vezes 19. Responda apenas com o número inteiro.");
    Result ref;
    for (int k : {0, 1, 2}) {
        m.mtp.enabled = k != 0;
        auto result = run(m, int(ids.size()), prefill(m, ids, 0, int(ids.size())), k, nullptr, 4);
        if (!k) ref = result;
        else if (!compare(ref, result, m.cfg.vocab_size)) return false;
        std::vector<int32_t> reply{result.first};
        for (int id : result.tokens) {
            if (tok.is_stop_token(id)) break;
            reply.push_back(id);
        }
        const std::string text = tok.decode(reply, true);
        std::printf("arithmetic k=%d answer=%s\n", k, text.c_str());
        if (text != "703") return false;
    }
    return true;
}
} // namespace

int main(int argc, char** argv) {
    const bool paired = argc >= 3 && std::strcmp(argv[argc - 1], "--compare") == 0;
    if (paired) --argc;
    const bool full = argc >= 3 && std::strcmp(argv[argc - 1], "--long") == 0;
    if (full) --argc;
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "Usage: %s /path/to/qwen4-nvfp4 [prompt.int32] [--long] [--compare]\n", argv[0]);
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const int max_prompt = full ? 524288 : 8192;
    std::vector<int32_t> prompt(max_prompt);
    for (int i = 0; i < max_prompt; ++i) prompt[i] = 1000 + i % 5000;
    std::vector<int32_t> chat;
    if (argc == 3) {
        std::ifstream f(argv[2], std::ios::binary | std::ios::ate);
        auto bytes = f.tellg();
        if (bytes <= 0 || bytes > 8192 * 4 || bytes % 4) throw std::runtime_error("invalid prompt");
        chat.resize(bytes / 4);
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(chat.data()), bytes)) throw std::runtime_error("prompt read failed");
    }
    setenv("WARPGRID_Q4_MTP", "1", 1);
    Model m;
    m.draft_k = 2;
    m.load(argv[1], max_prompt + steps, 2048, 1);
    for (int id : chat)
        if (id < 0 || id >= m.cfg.vocab_size) throw std::runtime_error("invalid prompt token");
    if (!m.kv_gather || !m.expert_gather || !m.hicache_host_backed || m.num_snapshots < 1 ||
        m.num_kv_blocks < max_prompt / ink::kKvBlockSize)
        throw std::runtime_error("Enable streamed KV, mapped experts and sufficient host prefix cache");
    check_projections(m);
    std::vector<int32_t> blocks(max_prompt / ink::kKvBlockSize);
    std::iota(blocks.begin(), blocks.end(), 0);
    m.set_slot_block_table(0, blocks.data(), int(blocks.size()));
    prefill(m, prompt, 0, 8192);
    bool ok = true;
    if (!full || !chat.empty()) {
        ink::Tokenizer tok;
        std::filesystem::path dir(argv[1]);
        if (!std::filesystem::exists(dir / "tokenizer.json")) dir /= "tokenizer-compat";
        tok.load((dir / "tokenizer.json").string());
        tok.select_qwen4_chat_template();
        ok &= arithmetic(m, tok);
        if (chat.empty())
            chat = message(tok, "Em português, explique em três parágrafos curtos por que o gelo flutua na água "
                                "líquida. Explique a relação entre densidade, temperatura e estrutura molecular.");
        ok &= check(m, int(chat.size()), [&](int k) {
            m.mtp.enabled = k != 0;
            return prefill(m, chat, 0, int(chat.size()));
        }, 3, paired);
    }
    int start = 0;
    for (int n : {8192, 262144, 524288}) {
        if (n > max_prompt) break;
        m.mtp.enabled = true;
        const int32_t token = prefill(m, prompt, start, n);
        const Boundary snap(m);
        ok &= check(m, n, [&](int) {
            snap.restore(m);
            return token;
        }, full ? 1 : 3, paired);
        snap.restore(m);
        start = n;
    }
    std::puts(ok ? "MTP greedy parity PASS" : "MTP greedy parity FAIL");
    return ok ? 0 : 1;
}
