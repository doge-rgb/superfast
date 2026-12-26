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
    check(argc == 2, "expected pack path");
    SfRuntime rt;
    SfContextConfig cfg;
    cfg.kernels_dir = "kernels";
    cfg.max_slots = 3;
    cfg.max_model_len = 4096;
    cfg.kv_pool_tokens = 8192;
    cfg.max_batch_verify_m = 96;
    cfg.prefill_chunk_size = 2048;
    std::string error;
    check(rt.init(cfg, argv[1], "", true, &error), error);
    auto& sb = rt.ctx().state_buffers();
    SfSlotState slots[2];
    for (int i = 0; i < 2; ++i) {
        auto& sl = slots[i];
        sl.active = true;
        sl.slot_id = i * 2;
        sl.spec_mode = SF_SPEC_DFLASH2_TREE;
        for (int p = 0; p < 64; ++p) sl.page_table.push_back(64 * i + p);
        rt.ctx().mark_slot_needs_zero(sl.slot_id);
    }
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
    run(2,24,false,0);
    std::puts("PASS verify widths 1..48, greedy and coupled, chain and tree, page and sparse commits");
    return 0;
}} catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 1;
}
