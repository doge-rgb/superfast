// Real BF16 pack, identical proposals and Philox coordinates. Compare each
// row, including siblings that a particular winning path would never emit.
#include "src/sf_runtime.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

using namespace sf;

struct Readout {
    std::vector<int32_t> winners;
    std::vector<uint16_t> mixed;
};

static void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

static void sweep(const char* pack, bool compressed, bool timing, std::vector<Readout>& refs, bool prefill_only = false) {
    @autoreleasepool {
        if (compressed) unsetenv("SF_DISABLE_LL12");
        else setenv("SF_DISABLE_LL12", "1", 1);
        SfRuntime runtime;
        SfContextConfig cfg;
        cfg.kernels_dir = "kernels";
        cfg.max_model_len = cfg.kv_pool_tokens = 1048576;
        cfg.max_slots = 64;
        cfg.max_batch_verify_m = prefill_only ? 256 : 48;
        if (prefill_only) cfg.prefill_chunk_size = 16384;
        std::string error;
        check(runtime.init(cfg, pack, "", true, &error), error);
        check(runtime.is_full_bf16(), "expected the full BF16 pack");
        check(runtime.has_ll12_verify() == compressed, "LL12 unavailable or raw control failed");

        struct Prefill { int winner; std::vector<uint16_t> residual; double ms; };
        auto prefill = [&](int rows) {
            state::SfSlotState s;
            s.active = true;
            s.slot_id = prefill_only ? 0 : 2;
            s.spec_mode = SF_SPEC_DFLASH2_TREE;
            s.hybrid_mtp_len = 0;
            s.sample_params = {99, 0.f, 1.f, 0};
            s.prompt_len = rows;
            for (int p = 0; p * int(kKvPageTokens) < rows; ++p) s.page_table.push_back((prefill_only ? 0 : 64) + p);
            for (int j = 0; j < rows; ++j) s.tokens.push_back(233 + j % 59);
            runtime.ctx().mark_slot_needs_zero(s.slot_id);
            SfPrefillResult out;
            check(runtime.run_prefill_chunk(s, s.tokens.data(), rows, {}, true, false, &out, &error), error);
            return Prefill{out.greedy_token, std::move(s.last_h8192), out.gpu_ms};
        };
        if (prefill_only) {
            // One warmup and three cold-slot runs per shape, including MTP priming.
            std::puts("rows,median_prefill_ms,winner");
            for (int rows : {24, 42, 52, 84, 135, 256, 465, 659, 1024, 2048, 4096}) {
                const auto ref = prefill(rows);
                double ms[3];
                for (auto& t : ms) {
                    const auto sample = prefill(rows);
                    check(sample.winner == ref.winner && sample.residual == ref.residual,
                          "unstable prefill at M=" + std::to_string(rows));
                    t = sample.ms;
                }
                std::sort(std::begin(ms), std::end(ms));
                std::printf("%d,%.4f,%d\n", rows, ms[1], ref.winner);
            }
            return;
        }

        size_t index = 0;
        auto record = [&](Readout current, const std::string& label) {
            if (!compressed) refs.push_back(std::move(current));
            else {
                const auto& ref = refs.at(index);
                check(ref.winners == current.winners, label + " winner mismatch");
                check(ref.mixed == current.mixed, label + " BF16 readout mismatch");
            }
            ++index;
        };

        state::SfSlotState slots[8];
        for (int i = 0; i < 2; ++i) {
            auto& s = slots[i];
            s.active = true;
            s.slot_id = i;
            s.spec_mode = SF_SPEC_DFLASH2_TREE;
            s.hybrid_mtp_len = 0;
            s.sample_params = {99, i ? 0.7f : 0.f, 1.f, 0};
            for (int p = 0; p < 32; ++p) s.page_table.push_back(32*i + p);
            runtime.ctx().mark_slot_needs_zero(i);
            for (int rows : {52, 84, 135, 511, 512}) {
                std::vector<int32_t> tokens(rows);
                for (int j = 0; j < rows; ++j) tokens[j] = 517 + (j * 173 + i) % 11137;
                s.tokens.insert(s.tokens.end(), tokens.begin(), tokens.end());
                s.prompt_len = s.committed_len + rows;
                SfPrefillResult out;
                check(runtime.run_prefill_chunk(s, tokens.data(), rows, {}, true, i != 0, &out, &error), error);
                record({{out.greedy_token}, {out.last_x_mixed_2048.begin(), out.last_x_mixed_2048.end()}},
                       "prefill rows=" + std::to_string(rows));
            }
            check(s.hybrid_mtp_len == s.committed_len - 1, "missing MTP history");
            SfSlotDraftProposal proposal;
            check(runtime.draft_for_slot(s, 852, s.spec_mode, &proposal, nullptr, &error), error);
            check(proposal.valid && !proposal.ranked.empty(), "missing hybrid tree");
            Readout draft{proposal.primary_chain, {}};
            for (const auto& node : proposal.ranked) {
                draft.winners.push_back(node.parent);
                draft.winners.push_back(node.token);
                draft.winners.push_back(std::bit_cast<int32_t>(node.mass));
            }
            record(std::move(draft), "MTP and DFlash tree");
        }

        auto verify = [&](int rows, int streams, bool sample, int k = -1, int second_k = -1) {
            std::vector<SfSlotVerifyTask> batch(streams);
            for (int i = 0; i < streams; ++i) {
                auto& task = batch[i];
                auto& s = slots[i];
                task.slot = &s;
                task.in_place_single = streams > 2 && rows == streams;
                task.need_full_logits = streams == 2 ? sample != (i == 1) : sample;
                s.sample_params = {0xacab123456ULL + i, task.need_full_logits ? 0.85f : 0.f, 1.f, 0};
                if (k >= 0) {
                    task.need_full_logits = !i || second_k >= 0;
                    s.sample_params = {0xacab123456ULL + i, task.need_full_logits ? 0.6f : 0.f,
                                       0.95f, i ? second_k : k};
                }
                auto& plan = task.plan;
                plan.init_root(852 + i, s.committed_len, s.ple_hist.prev1, s.ple_hist.prev2);
                const int count = (rows + i) / streams;
                for (int j = 1; j < count; ++j) {
                    const int parent = sample && j == 2 ? 0 : j - 1;
                    check(plan.add_child(parent, 398 + 3*j, spec::kDraftDFlash2) == j, "invalid plan");
                }
            }
            SfBatchVerifyOutput out;
            check(runtime.run_verify_forward(batch, &out, &error), error);
            if (k >= 0) {
                // The full logits are still on device for the arbitrary-P fallback.
                // Check every sibling independently at its actual Philox position.
                const float* row = runtime.ctx().scratch().logits_f32.as<float>();
                for (int i = 0; i < streams; ++i) {
                    const auto& plan = batch[i].plan;
                    for (size_t j = 0; j < plan.nodes.size(); ++j, row += kVocabSize) {
                        auto pos = plan.base_pos + plan.nodes[j].depth;
                        check(out.target_winners[i][j] == spec::sample_token_exact(row, kVocabSize,
                              pos, slots[i].sample_params), "filtered verify winner mismatch");
                    }
                }
            } else if (timing && streams <= 2) {
                // Warm the pipelines above, then repeat without committing
                // any rows. The next run uses the same prefix and plan.
                double ms[5];
                for (auto& t : ms) {
                    check(runtime.run_verify_forward(batch, &out, &error), error);
                    t = out.verify_gpu_ms;
                }
                std::sort(std::begin(ms), std::end(ms));
                std::printf("%s,%d,%d,%d,%.4f\n", compressed ? "LL12" : "raw",
                            streams, rows, int(sample), ms[2]);
            }
            Readout r;
            for (const auto& w : out.target_winners)
                r.winners.insert(r.winners.end(), w.begin(), w.end());
            check(int(r.winners.size()) == rows, "wrong row count");
            const auto* data = runtime.ctx().scratch().x_mixed.as<uint16_t>();
            r.mixed.assign(data, data + rows * kHiddenSize);
            record(std::move(r), "verify M=" + std::to_string(rows) + " C=" + std::to_string(streams)
                + (sample ? " sampled" : " greedy"));
        };
        for (bool sample : {false, true})
            for (int rows = 1; rows <= 48; ++rows) verify(rows, 1, sample);
        for (int rows : {2, 4, 5, 6, 7, 8, 10, 12, 15, 16, 24, 31, 40, 48}) verify(rows, 2, true);
        if (!timing) {
            for (int rows = 1; rows <= 48; ++rows) verify(rows, 1, true, 20);
            for (int k : {-1, 0, 1, 2, 20, 64, 65}) verify(11, 2, true, 7, k);
        }
        // Independent roots use direct MoE beyond the speculative crossover.
        // Run after the fixed plans because each in-place step advances state.
        for (int i = 2; i < 8; ++i) {
            auto& s = slots[i];
            s.active = true;
            s.slot_id = i;
            s.spec_mode = SF_SPEC_NONE;
            s.page_table.push_back(64 + i);
            s.prompt_len = 24;
            for (int j = 0; j < s.prompt_len; ++j) s.tokens.push_back(600 + i * 53 + j);
            runtime.ctx().mark_slot_needs_zero(i);
            SfPrefillResult out;
            s.hybrid_mtp_len = -1;
            s.sample_params = {0x13572468ULL + i, 0.6f, 0.95f, i == 2 ? 64 : 20};
            check(runtime.run_prefill_chunk(s, s.tokens.data(), s.prompt_len, {}, true, true, &out, &error), error);
            const int expected = spec::sample_token_exact(runtime.ctx().scratch().logits_f32.as<float>(),
                kVocabSize, s.prompt_len - 1, s.sample_params);
            check(out.greedy_token == expected, "filtered prefill winner mismatch");
            state::SfRecurrentSnapshot snap;
            snap.seq_len = s.prompt_len;
            snap.last_x_mixed_2048.assign(out.last_x_mixed_2048.begin(), out.last_x_mixed_2048.end());
            check(runtime.sample_cached_prompt(snap, s.sample_params, out, &error), error);
            check(out.greedy_token == expected, "filtered prefix hit winner mismatch");
            record({{expected}, {}}, "filtered prefill");
        }
        for (int streams : {5, 6, 7, 8}) {
            verify(streams, streams, false);
            verify(streams, streams, true);
        }
        // Exercise stripe tails and both sides of the expert tile crossover
        // without altering the fixed verify prefix used for the timing sweep.
        for (int rows : {5, 16, 24, 48, 49, 465, 659, 1024, 1025, 2048, 2049}) {
            auto result = prefill(rows);
            record({{result.winner}, std::move(result.residual)}, "residual rows=" + std::to_string(rows));
        }
        check(index == refs.size(), "inconsistent sweep lengths");
    }
}

int main(int argc, char** argv) try {
    const bool timing = argc == 3 && std::string_view(argv[2]) == "--timing";
    if (argc == 3 && std::string_view(argv[2]) == "--prefill-timing") {
        std::vector<Readout> unused;
        sweep(argv[1], true, false, unused, true);
        return 0;
    }
    check(argc == 2 || timing, "expected BF16 pack path [--timing|--prefill-timing]");
    if (timing) std::puts("weights,streams,rows,sampled,median_verify_ms");
    std::vector<Readout> refs;
    // Tear down the first runtime before allocating the LL12 overlays.
    sweep(argv[1], false, timing, refs);
    sweep(argv[1], true, timing, refs);
    std::puts("PASS raw BF16 vs LL12 readout bits and winners, prefill, hybrid drafts, M=1..48 greedy and coupled, mixed batches");
    return 0;
} catch (const std::exception& err) {
    std::fprintf(stderr, "FAIL LL12: %s\n", err.what());
    return 1;
}
