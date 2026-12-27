// Real-pack shape sweep. Run make test-verify on an idle GPU.
#include "src/sf_runtime.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>
using namespace sf;
using namespace sf::state;
static void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
int main(int argc, char** argv) try { @autoreleasepool {
    const bool full = argc == 3 && !std::strcmp(argv[2], "--full-context");
    check(argc == 2 || full, "expected pack path [--full-context]");
    SfRuntime rt;
    SfContextConfig cfg;
    cfg.kernels_dir = "kernels";
    cfg.max_slots = 3;
    cfg.max_model_len = full ? 1048576 : 4096;
    cfg.kv_pool_tokens = full ? 1048576 : 8192;
    cfg.max_batch_verify_m = 96;
    cfg.prefill_chunk_size = 2048;
    std::string error;
    check(rt.init(cfg, argv[1], "", true, &error), error);
    auto& sb = rt.ctx().state_buffers();
    SfSlotState slots[2];
    auto reset_slots = [&] {
        for (int i = 0; i < 2; ++i) {
            auto& sl = slots[i];
            sl = SfSlotState{};
            sl.active = true;
            sl.slot_id = i * 2;
            sl.spec_mode = SF_SPEC_DFLASH2_TREE;
            for (int p = 0; p < 64; ++p) sl.page_table.push_back(64 * i + p);
            rt.ctx().mark_slot_needs_zero(sl.slot_id);
        }
    };
    reset_slots();
    auto prefill = [&](int len) {
        std::vector<int> toks(len);
        for (int j = 0; j < len; ++j) toks[j] = 233 + j % 59;
        for (auto& sl : slots) {
            sl.tokens.insert(sl.tokens.end(), toks.begin(), toks.end());
            sl.prompt_len = sl.committed_len + len;
            SfPrefillResult result{};
            check(rt.run_prefill_chunk(sl, toks.data(), len, {}, true, false, &result, &error), error);
        }
    };
    prefill(63);
    // Exercise mixed head coverage, both readout strides, and stochastic
    // proposals with different filters. No proposal may mutate the prefix.
    slots[1].tokens.back() = 120000;
    for (bool longer : {false, true}) {
        std::vector<SfSlotCommitTask> tasks(2);
        for (int i = 0; i < 2; ++i) {
            slots[i].sample_params = {99, float(i), 0.9f, 40};
            auto& t = tasks[i];
            t.slot = &slots[i];
            t.next_anchor = 852;
            t.already_committed_in_verify = true;
            t.run_drafter = true;
            t.long_draft = longer;
            t.draft_mode = SF_SPEC_DFLASH2_TREE;
        }
        std::vector<SfSlotDraftProposal> out;
        check(rt.commit_and_draft_batch(tasks, &out, nullptr, &error), error);
        for (int i = 0; i < 2; ++i) {
            const auto& d = out.at(i);
            check(d.valid && d.primary_chain.size() == (longer ? 15 : 7) && d.ranked.size() == 15,
                  "wrong grid or proposal size");
            check(slots[i].committed_len == 63 && d.ranked[0].token == d.primary_chain[0], "proposal root");
            float last = 1.001f;
            for (int j = 0; j < 15; ++j) {
                const auto& e = d.ranked[j];
                check(e.token >= 0 && e.token < kVocabSize && e.parent >= 0 && e.parent <= j,
                      "invalid proposal ID or parent");
                check(e.mass <= last && e.mass >= 0, "unordered prefix mass");
                last = e.mass;
            }
        }
    }
    slots[1].tokens.back() = slots[0].tokens.back();
    std::vector<SfSlotVerifyTask> batch;
    auto run = [&](int c, int m, bool fork, int temp) {
        batch.resize(c);
        for (int i = 0; i < c; ++i) {
            auto& t = batch[i];
            auto& sl = slots[i];
            t.slot = &sl;
            sl.sample_params = {99, float(temp), 1, 0};
            t.need_full_logits = temp != 0;
            t.plan.init_root(852, sl.committed_len, sl.ple_hist.prev1, sl.ple_hist.prev2);
            for (int j = 1; j < m; ++j)
                check(t.plan.add_child(fork && j == 2 ? 0 : j-1, 400+j, spec::kDraftDFlash2) == j, "plan");
        }
        SfBatchVerifyOutput v;
        check(rt.run_verify_forward(batch, &v, &error), error);
        for (auto& row : v.target_winners) {
            check(int(row.size()) == m && row == v.target_winners.front(), "replicated slots disagree");
            for (auto tok : row) check(tok >= 0 && tok < kVocabSize, "bad winner");
        }
        return v.target_winners[0];
    };
    for (int temp : {0,1}) {
        auto reference = run(1,1,false,temp);
        int changed = 0, count = 0;
        for (int c : {1,2}) for (int m = 1; m <= 48; ++m) {
            auto chain = run(c,m,false,temp);
            changed += chain[0] != reference[0];
            ++count;
            if (m >= 3) {
                auto tree = run(c,m,true,temp);
                check(tree[0] == chain[0], "root differs after forking");
            }
        }
        std::printf("T=%d root changes vs single row %d/%d\n",temp,changed,count);
        check(changed == 0, "root diverged from the single-row reference");
    }
    auto commit = [&](bool fork) {
        run(2,8,fork,1);
        std::vector<SfSlotCommitTask> commits(2);
        for (int i = 0; i < 2; ++i) {
            auto& sl = slots[i];
            auto& ct = commits[i];
            ct.slot = &sl;
            ct.plan = &batch[i].plan;
            ct.batch_row_off = i*8;
            ct.accepted_rows = {0,fork ? 2 : 1,fork ? 3 : 2};
            for (auto j : ct.accepted_rows) sl.tokens.push_back(ct.plan->nodes[j].token_id);
        }
        auto n = slots[0].committed_len;
        check(rt.commit_and_draft_batch(commits,nullptr,nullptr,&error),error);
        for (auto& sl : slots)
            check(sl.committed_len == n+3 && sl.ple_hist.prev1 == (fork ? 403 : 402),"bad commit");
        for (const auto& b : {sb.ple_conv,sb.gdn_state,sb.gdn_conv}) {
            const size_t bytes = b.nbytes/cfg.max_slots;
            check(!std::memcmp(b.host_ptr,b.as<char>()+bytes*2,bytes),"replicated commit mismatch");
        }
        run(2,1,false,1);
    };
    commit(true); // crosses a KV page
    prefill(2049-slots[0].committed_len);
    commit(false); // crosses the first sparse block
    // Compare the same causal sequence at identical total widths, once
    // contiguous and once after unrelated siblings. Include completed
    // sparse blocks, a page crossing, and bits 32..47 in the ancestor mask.
    auto sparse_branch = [&](int width, int gap, int temp, bool accept = false) {
        SfSlotVerifyTask task;
        task.need_full_logits = temp != 0;
        std::vector<uint16_t> ref;
        std::vector<int32_t> winners;
        for (int offset : {0, gap}) {
            auto& sl = slots[offset ? 1 : 0];
            check(sl.committed_len > kQsaDenseBypassMaxTokens, "expected sparse prefix");
            sl.sample_params = {1234567, float(temp), 1.f, 0};
            task.slot = &sl;
            auto& plan = task.plan;
            plan.init_root(852, sl.committed_len, sl.ple_hist.prev1, sl.ple_hist.prev2);
            for (int j = 1; j < width; ++j) {
                int parent = j == offset + 1 ? 0 : j - 1;
                int token = j <= offset ? 1000 + j : 400 + j - offset;
                check(plan.add_child(parent, token, spec::kDraftDFlash2) == j, "sparse plan");
            }
            SfBatchVerifyOutput result;
            check(rt.run_verify_forward({task}, &result, &error), error);
            const auto* mixed = rt.ctx().scratch().x_mixed.as<uint16_t>();
            if (!offset) {
                ref.assign(mixed, mixed + width * kHiddenSize);
                winners = result.target_winners.at(0);
            } else for (int j = 0; j < width - gap; ++j) {
                int row = j ? j + gap : 0;
                check(result.target_winners.at(0).at(row) == winners.at(j), "sparse target mismatch");
                check(!std::memcmp(mixed + row * kHiddenSize, ref.data() + j * kHiddenSize,
                                   kHiddenSize * sizeof(uint16_t)),
                      "sparse readout differs at width " + std::to_string(width) + " depth " + std::to_string(j));
            }
            if (accept) {
                SfSlotCommitTask ct;
                ct.slot = &sl;
                ct.plan = &plan;
                for (int j = 0; j < width - gap; ++j) {
                    const int row = j ? j + offset : 0;
                    ct.accepted_rows.push_back(row);
                    sl.tokens.push_back(plan.nodes[row].token_id);
                }
                check(rt.commit_and_draft_batch({ct}, nullptr, nullptr, &error), error);
            }
        }
    };
    for (int temp : {0, 1}) sparse_branch(12, 3, temp);
    prefill(2110 - slots[0].committed_len);
    for (int temp : {0, 1}) sparse_branch(48, 32, temp, temp == 1);
    for (const auto& b : {sb.ple_conv, sb.gdn_state, sb.gdn_conv}) {
        const size_t bytes = b.nbytes / cfg.max_slots;
        check(!std::memcmp(b.host_ptr, b.as<char>() + bytes * 2, bytes), "sparse commit mismatch");
    }
    run(2,24,false,0);
    const auto* next = rt.ctx().scratch().x_mixed.as<uint16_t>();
    check(!std::memcmp(next, next + 24 * kHiddenSize, 24 * kHiddenSize * sizeof(uint16_t)),
          "readouts disagree after sparse KV compaction");
    std::puts("PASS sparse QSA branches vs linear BF16 readout bits, greedy/coupled winners and commit");
    std::puts("PASS verify widths 1..48, greedy and coupled, chain and tree, page and sparse commits");
    if (rt.is_full_bf16() && rt.has_mtp() && rt.has_dflash2()) {
        // Force identical paths in two separate C=1 calls. A batched C=2
        // invocation would bypass the hybrid and miss scratch-buffer hazards.
        for (int prefix : {63, 2047}) {
            reset_slots();
            slots[0].hybrid_mtp_len = 0;
            prefill(prefix);
            check(slots[0].hybrid_mtp_len == prefix - 1, "MTP prompt history");
            for (auto& sl : slots) {
                SfSlotDraftProposal d;
                check(rt.draft_for_slot(sl, 852, sl.spec_mode, &d, nullptr, &error), error);
            }
            check(slots[0].hybrid_mtp_len == prefix, "MTP prompt anchor");
            for (int step = 0; step < 3; ++step) {
                const bool fork = step == 0 && prefix == 63;
                const bool inplace = step == 2;
                std::vector<int32_t> reference;
                for (auto& sl : slots) {
                    sl.sample_params = {99, float(step % 2), 1, 0};
                    SfSlotVerifyTask task;
                    task.slot = &sl;
                    task.need_full_logits = step % 2;
                    task.in_place_single = inplace;
                    task.plan.init_root(852 + step, sl.committed_len, sl.ple_hist.prev1, sl.ple_hist.prev2);
                    if (!inplace) {
                        for (int j = 1; j < 8; ++j)
                            check(task.plan.add_child(fork && j == 2 ? 0 : j-1, 400+j, spec::kDraftDFlash2) == j,
                                  "hybrid verify plan");
                    }
                    SfBatchVerifyOutput v;
                    check(rt.run_verify_forward({task}, &v, &error), error);
                    if (reference.empty()) reference = v.target_winners.at(0);
                    check(v.target_winners.at(0) == reference, "post-commit target winners changed");
                    SfSlotCommitTask ct;
                    ct.slot = &sl;
                    ct.plan = &task.plan;
                    ct.already_committed_in_verify = inplace;
                    ct.accepted_rows = {0};
                    if (!inplace) ct.accepted_rows = {0, fork ? 2 : 1, fork ? 3 : 2, fork ? 4 : 3};
                    for (int r : ct.accepted_rows) sl.tokens.push_back(task.plan.nodes[r].token_id);
                    ct.run_drafter = true;
                    ct.draft_mode = sl.spec_mode;
                    ct.next_anchor = 853 + step;
                    std::vector<SfSlotDraftProposal> drafts;
                    check(rt.commit_and_draft_batch({ct}, &drafts, nullptr, &error), error);
                    check(drafts.at(0).valid, "missing post-commit draft");
                }
                check(slots[0].hybrid_mtp_len == slots[0].committed_len && slots[1].hybrid_mtp_len < 0,
                      "hybrid path was not exercised");
                check(slots[0].last_h8192 == slots[1].last_h8192, "hybrid changed target hidden state");
                for (const auto& b : {sb.ple_conv, sb.gdn_state, sb.gdn_conv}) {
                    const size_t bytes = b.nbytes / cfg.max_slots;
                    check(!std::memcmp(b.host_ptr, b.as<char>() + bytes * 2, bytes),
                          "hybrid changed PLE or GDN state during commit");
                }
            }
        }
        std::puts("PASS hybrid target state after branch, sparse, and in-place commits");
    }
    return 0;
}} catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 1;
}
