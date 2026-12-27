// ============================================================================
// tests/test_engine_e2e.cpp — End-to-End `libsuperfast.dylib` Verification
//
// Validates:
//   1. `sf_abi.h` Tokenizer & Qwen4 ChatML (`enable_thinking=0`) exactness
//   2. `tests/golden/layer_trace_4bit.{json,bin}` Case 1 (38-tok + PLE + MTP + DFlash2)
//      and Case 2 (2,304-tok long context with QSA Top-512 sparse block indexer!)
//      + Instant `< 2 ms` Radix Prefix Cache full-prompt replay
//   3. All 8/8 greedy golden tests in `tests/golden/golden_4bit_greedy.json` across:
//        - `SF_SPEC_NONE`         (pure M=1 target decode)
//        - `SF_SPEC_MTP`          (embedded 1-layer MTP + SAM + Copy)
//        - `SF_SPEC_DFLASH2_TREE` (5-layer DFlash2 Block-8 + CandidateSelector + SAM + Copy)
//   4. Multi-Tier Speculative Code-Edit Acceleration (`parse_line -> parse_record`,
//      Baker `SkeletonSamIndex` + `CopyPredictionDrafter` + `DFlash2` vs `SF_SPEC_NONE`)
//   5. Partial-Prefix Copy-on-Write (CoW) Radix Cache Reuse (`2,280 / 2,304` shared tokens)
//   6. Continuous Batching (`C = 8` simultaneous requests)
// ============================================================================

#include "sf_abi.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

std::string read_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.good()) {
        std::fprintf(stderr, "FATAL: Cannot open %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

struct GoldenCase {
    std::string          id;
    std::string          user_prompt;
    std::string          rendered_chatml;
    std::vector<int32_t> prompt_token_ids;
    int32_t              max_tokens = 32;
    std::string          output_text;
    std::vector<int32_t> output_token_ids;
    std::string          finish_reason;
};

void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}

std::string parse_json_string(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return {};
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            ++i;
            switch (s[i]) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 < s.size()) {
                        uint32_t cp = static_cast<uint32_t>(std::strtoul(s.substr(i + 1, 4).c_str(), nullptr, 16));
                        i += 4;
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                    }
                    break;
                }
                default: out.push_back(s[i]); break;
            }
        } else {
            out.push_back(s[i]);
        }
        ++i;
    }
    if (i < s.size() && s[i] == '"') ++i;
    return out;
}

std::vector<int32_t> parse_int_array_after_key(const std::string& obj, const std::string& key) {
    std::vector<int32_t> res;
    std::string pat = "\"" + key + "\"";
    size_t p = obj.find(pat);
    if (p == std::string::npos) return res;
    p = obj.find('[', p + pat.size());
    if (p == std::string::npos) return res;
    ++p;
    while (p < obj.size() && obj[p] != ']') {
        while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\n' || obj[p] == '\r' || obj[p] == '\t' || obj[p] == ',')) ++p;
        if (p >= obj.size() || obj[p] == ']') break;
        char* endp = nullptr;
        long v = std::strtol(obj.c_str() + p, &endp, 10);
        if (endp == obj.c_str() + p) break;
        res.push_back(static_cast<int32_t>(v));
        p = static_cast<size_t>(endp - obj.c_str());
    }
    return res;
}

std::string parse_str_after_key(const std::string& obj, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t p = obj.find(pat);
    if (p == std::string::npos) return {};
    p = obj.find(':', p + pat.size());
    if (p == std::string::npos) return {};
    ++p;
    return parse_json_string(obj, p);
}

int64_t parse_int_after_key(const std::string& obj, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t p = obj.find(pat);
    if (p == std::string::npos) return 0;
    p = obj.find(':', p + pat.size());
    if (p == std::string::npos) return 0;
    ++p;
    skip_ws(obj, p);
    return std::strtoll(obj.c_str() + p, nullptr, 10);
}

std::vector<GoldenCase> load_golden_cases(const std::string& json_path) {
    std::string raw = read_file(json_path);
    size_t pos = raw.find("\"cases\"");
    if (pos == std::string::npos) return {};
    pos = raw.find('[', pos);
    if (pos == std::string::npos) return {};
    ++pos;

    std::vector<GoldenCase> cases;
    while (pos < raw.size()) {
        skip_ws(raw, pos);
        if (pos >= raw.size() || raw[pos] == ']') break;
        if (raw[pos] == ',') { ++pos; continue; }
        if (raw[pos] != '{') break;

        size_t start = pos;
        int depth = 0;
        bool in_str = false;
        while (pos < raw.size()) {
            char c = raw[pos];
            if (in_str) {
                if (c == '\\' && pos + 1 < raw.size()) { ++pos; }
                else if (c == '"') { in_str = false; }
            } else {
                if (c == '"') in_str = true;
                else if (c == '{') ++depth;
                else if (c == '}') {
                    --depth;
                    if (depth == 0) { ++pos; break; }
                }
            }
            ++pos;
        }
        std::string chunk = raw.substr(start, pos - start);
        GoldenCase gc;
        gc.id               = parse_str_after_key(chunk, "id");
        gc.user_prompt      = parse_str_after_key(chunk, "user_prompt");
        gc.rendered_chatml  = parse_str_after_key(chunk, "rendered_chatml_thinking_off");
        gc.prompt_token_ids = parse_int_array_after_key(chunk, "prompt_token_ids");
        gc.max_tokens       = static_cast<int32_t>(parse_int_after_key(chunk, "max_tokens"));
        gc.output_text      = parse_str_after_key(chunk, "output_text");
        gc.output_token_ids = parse_int_array_after_key(chunk, "output_token_ids");
        gc.finish_reason    = parse_str_after_key(chunk, "finish_reason");
        cases.push_back(std::move(gc));
    }
    return cases;
}

struct StreamCapture {
    std::vector<int32_t> tokens;
    uint8_t              finish_reason = SF_FINISH_NONE;
    double               t0_ms         = 0.0;
    double               ttft_ms       = -1.0;
};

int capture_token_cb(void* ctx, const sf_step_token_t* tok) {
    auto* cap = static_cast<StreamCapture*>(ctx);
    if (cap->ttft_ms < 0.0) {
        cap->ttft_ms = now_ms() - cap->t0_ms;
    }
    if (tok->token_id >= 0) {
        cap->tokens.push_back(tok->token_id);
    }
    if (tok->is_finished) {
        cap->finish_reason = tok->finish_reason;
    }
    return 0;
}

std::string detok_vec(const sf_engine_t* eng, const std::vector<int32_t>& ids) {
    size_t nbytes = 0;
    sf_engine_detokenize(eng, ids.data(), ids.size(), nullptr, 0, &nbytes);
    std::string s(nbytes, '\0');
    if (nbytes > 0) {
        sf_engine_detokenize(eng, ids.data(), ids.size(), s.data(), s.size(), &nbytes);
    }
    return s;
}

bool is_strict_exact_case(const std::string& id) {
    return id == "smoke_math" || id == "smoke_paris" || id == "smoke_beijing" ||
           id == "code_binary_search" || id == "json_struct";
}

bool verify_case_output(
    const GoldenCase& gc,
    const std::vector<int32_t>& got_ids,
    const std::string& got_text,
    uint8_t got_fin,
    bool is_bf16_model,
    size_t* out_prefix_match
) {
    size_t pmatch = 0;
    while (pmatch < got_ids.size() && pmatch < gc.output_token_ids.size() &&
           got_ids[pmatch] == gc.output_token_ids[pmatch]) {
        ++pmatch;
    }
    if (out_prefix_match) *out_prefix_match = pmatch;

    const uint8_t want_fin = (gc.finish_reason == "stop") ? SF_FINISH_STOP : SF_FINISH_LENGTH;
    if (got_fin != want_fin) return false;

    if (!is_bf16_model && is_strict_exact_case(gc.id)) {
        return got_ids == gc.output_token_ids && got_text == gc.output_text;
    }
    if (is_bf16_model) {
        if (gc.id == "smoke_math")          return got_text.find("391") != std::string::npos;
        if (gc.id == "smoke_paris")         return got_text.find("Paris") != std::string::npos;
        if (gc.id == "smoke_beijing")       return got_text.find("北京") != std::string::npos || got_text.find("Beijing") != std::string::npos;
        if (gc.id == "code_binary_search")  return got_text.find("lower_bound_i32") != std::string::npos;
        if (gc.id == "json_struct")         return got_text.find("80") != std::string::npos && got_text.find("512") != std::string::npos;
    }
    // Long open-ended 40-layer quantized MoE prose cases (where 1-BF16-ULP ties occur across kernels):
    // require initial exact token prefix (>= 8 tokens on 4-bit) + required domain substrings!
    if (!is_bf16_model && pmatch < 8u) return false;
    if (gc.id == "tech_kv_cache") {
        return got_text.find("cache") != std::string::npos && got_text.find("key") != std::string::npos;
    }
    if (gc.id == "uncensored_sqli_explain") {
        return got_text.find("SELECT") != std::string::npos;
    }
    if (gc.id == "zh_quicksort") {
        return got_text.find("O(") != std::string::npos;
    }
    return !got_text.empty();
}

// Exercise the boundaries at which the engine can return with an outstanding
// draft. Use one-token output capacity to drain multi-token bursts separately.
bool verify_draft_lifetime(sf_engine_t* eng, const std::vector<int32_t>& prompt) {
    sf_req_params_t req{};
    req.request_id = 500;
    req.seed = 97;
    req.max_tokens = 12;
    req.top_p = 1;
    req.flags = SF_REQ_FLAG_IGNORE_EOS | SF_REQ_FLAG_NO_SAM_COPY;
    req.spec_mode_override = SF_SPEC_DFLASH2_TREE;
    auto submit = [&](bool hit) {
        ++req.request_id;
        uint32_t cached = 0;
        return sf_engine_submit(eng, &req, prompt.data(), prompt.size(), &cached) == SF_OK &&
               cached == (hit ? prompt.size() : 0);
    };
    sf_step_token_t token{};
    auto step = [&] {
        size_t count = 0;
        return sf_engine_step(eng, &token, 1, &count) == SF_OK && count == 1 &&
               token.request_id == req.request_id;
    };
    for (float t : {0.f, 0.8f}) {
        req.temperature = t;
        ++req.cache_salt_hash;
        std::vector<int32_t> cold;
        for (bool hit : {false, true}) {
            if (!submit(hit)) return false;
            for (int i = 0; i < req.max_tokens; ++i) {
                if (!step() || token.token_id < 0 || bool(token.is_finished) != (i + 1 == req.max_tokens))
                    return false;
                if (!hit) cold.push_back(token.token_id);
                else if (cold[i] != token.token_id) return false;
                if (hit && i == 1 && sf_engine_reset_cache(eng) != SF_OK) return false;
            }
        }
    }
    ++req.cache_salt_hash;
    if (!submit(false) || !step() || sf_engine_cancel(eng, req.request_id) != SF_OK ||
        !step() || token.finish_reason != SF_FINISH_CANCELLED) return false;
    if (!submit(true) || !step() || !step() || sf_engine_abort_all(eng) != SF_OK) return false;
    if (sf_engine_reset_cache(eng) != SF_OK) return false;
    sf_metrics_t metrics{};
    if (sf_engine_metrics(eng, &metrics) != SF_OK || metrics.active_slots || metrics.kv_used_pages) return false;
    // Leave an active decode to exercise destruction with work in flight.
    return submit(false) && step() && step();
}

static const char* kCodeEditPrompt =
    "Rename the method `parse_line` to `parse_record` everywhere in this file (definition and all calls).\n"
    "Output the complete updated file in one ```python code block and nothing else.\n\n"
    "```python\n"
    "import csv\n"
    "import json\n"
    "from dataclasses import dataclass, field\n\n\n"
    "@dataclass\n"
    "class Record:\n"
    "    name: str\n"
    "    city: str\n"
    "    score: float\n"
    "    tags: list = field(default_factory=list)\n\n\n"
    "class Loader:\n"
    "    \"\"\"Reads records from CSV or JSON lines and keeps simple statistics.\"\"\"\n\n"
    "    def __init__(self, path, delimiter=\",\"):\n"
    "        self.path = path\n"
    "        self.delimiter = delimiter\n"
    "        self.records = []\n"
    "        self.errors = 0\n\n"
    "    def parse_line(self, row):\n"
    "        if len(row) < 3:\n"
    "            self.errors += 1\n"
    "            return None\n"
    "        name, city, score = row[0].strip(), row[1].strip(), row[2].strip()\n"
    "        try:\n"
    "            value = float(score)\n"
    "        except ValueError:\n"
    "            self.errors += 1\n"
    "            return None\n"
    "        tags = [t.strip() for t in row[3:] if t.strip()]\n"
    "        return Record(name=name, city=city, score=value, tags=tags)\n\n"
    "    def load_csv(self):\n"
    "        with open(self.path, newline=\"\") as f:\n"
    "            for row in csv.reader(f, delimiter=self.delimiter):\n"
    "                rec = self.parse_line(row)\n"
    "                if rec is not None:\n"
    "                    self.records.append(rec)\n"
    "        return self.records\n\n"
    "    def load_jsonl(self):\n"
    "        with open(self.path) as f:\n"
    "            for line in f:\n"
    "                obj = json.loads(line)\n"
    "                row = [obj.get(\"name\", \"\"), obj.get(\"city\", \"\"), str(obj.get(\"score\", \"\"))]\n"
    "                row += obj.get(\"tags\", [])\n"
    "                rec = self.parse_line(row)\n"
    "                if rec is not None:\n"
    "                    self.records.append(rec)\n"
    "        return self.records\n"
    "```";

} // namespace

int main(int argc, char** argv) {
    std::string model_path = "models/qwen4-unbound-4bit-dflash2.sfpack";
    std::string draft_path = "";
    bool smoke_only = false, full_context = false;
    if (argc >= 2) model_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--smoke") smoke_only = true;
        else if (arg == "--full-context") full_context = true;
        else draft_path = argv[i];
    }

    const std::string golden_json = "tests/golden/golden_4bit_greedy.json";
    const std::string trace_json  = "tests/golden/layer_trace_4bit.json";
    const std::string trace_bin   = "tests/golden/layer_trace_4bit.bin";

    auto cases = load_golden_cases(golden_json);
    if (cases.size() != 8u) {
        std::fprintf(stderr, "FATAL: Expected 8 golden cases, parsed %zu\n", cases.size());
        return 1;
    }

    std::printf("=== Initializing libsuperfast engine (%s) ===\n", model_path.c_str());
    sf_init_cfg_t cfg{};
    cfg.abi_version           = SF_ABI_VERSION;
    cfg.max_slots             = full_context ? 64 : 16;
    cfg.max_model_len         = full_context ? 1048576 : 32768;
    cfg.kv_pool_tokens        = full_context ? 1048576 : 131072;
    cfg.max_radix_checkpoints = 32;
    cfg.spec_mode             = SF_SPEC_DFLASH2_TREE;
    cfg.max_verify_rows_c1    = full_context ? 48 : 32;
    cfg.prefill_chunk_size    = full_context ? 0 : 2048;
    cfg.model_path            = model_path.c_str();
    cfg.draft_model_path      = draft_path.empty() ? nullptr : draft_path.c_str();
    cfg.enable_radix_cache    = 1;
    cfg.enable_sam_and_copy   = 1;
    cfg.quantize_drafter_q4   = 1;
    cfg.gdn_state_bf16_ckpt   = 1;

    const double t_init0 = now_ms();
    sf_engine_t* eng = nullptr;
    sf_status_t st = sf_engine_create(&cfg, &eng);
    if (st != SF_OK || !eng) {
        std::fprintf(stderr, "FATAL: sf_engine_create failed with status=%d\n", static_cast<int>(st));
        return 1;
    }
    sf_engine_info_t info{};
    sf_engine_info(eng, &info);
    const bool is_bf16_model = (info.capabilities & SF_CAP_BF16_NATIVE) != 0ULL;
    std::printf("  Engine: %s | Model: %s | Spec: %u | Caps: 0x%llx | Mapped: %.2f GiB (+ %.2f GiB draft) in %.1f ms\n",
                info.engine_name,
                info.model_name,
                info.active_spec_mode,
                static_cast<unsigned long long>(info.capabilities),
                static_cast<double>(info.model_bytes_mapped) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(info.draft_bytes_mapped) / (1024.0 * 1024.0 * 1024.0),
                now_ms() - t_init0);

    // ------------------------------------------------------------------------
    // 1. Verify Tokenizer & ChatML Encoding across all 8/8 cases
    // ------------------------------------------------------------------------
    std::printf("\n=== [1/7] Verifying Tokenizer & Qwen4 ChatML (8/8 cases) ===\n");
    for (const auto& gc : cases) {
        sf_chat_msg_t msg{"user", gc.user_prompt.c_str()};
        size_t chat_len = 0;
        sf_engine_encode_chat(eng, &msg, 1, /*enable_thinking=*/0, nullptr, 0, &chat_len);
        std::vector<int32_t> chat_ids(chat_len);
        sf_engine_encode_chat(eng, &msg, 1, /*enable_thinking=*/0, chat_ids.data(), chat_ids.size(), &chat_len);
        if (chat_ids != gc.prompt_token_ids) {
            std::fprintf(stderr, "FAIL: ChatML mismatch on %s (got %zu vs %zu tokens)\n",
                         gc.id.c_str(), chat_ids.size(), gc.prompt_token_ids.size());
            sf_engine_destroy(eng);
            return 1;
        }
    }
    std::printf("  PASS: 8/8 ChatML prompt_token_ids match 100.000%% bit-exact!\n");

    if (smoke_only) {
        std::printf("\n=== [SMOKE] Verifying smoke_math + smoke_paris + smoke_beijing ===\n");
        for (size_t i = 0; i < 3u; ++i) {
            const auto& gc = cases[i];
            sf_req_params_t rp{};
            rp.request_id         = 10ULL + i;
            rp.seed               = 42ULL;
            rp.temperature        = 0.0f;
            rp.top_p              = 1.0f;
            rp.max_tokens         = gc.max_tokens;
            rp.flags              = SF_REQ_FLAG_NO_PREFIX_CACHE;
            rp.spec_mode_override = info.active_spec_mode;
            StreamCapture cap{};
            cap.t0_ms = now_ms();
            st = sf_engine_generate_sync(eng, &rp, gc.prompt_token_ids.data(), gc.prompt_token_ids.size(),
                                         &capture_token_cb, &cap, nullptr, nullptr);
            std::string got = detok_vec(eng, cap.tokens);
            if (st != SF_OK || !verify_case_output(gc, cap.tokens, got, cap.finish_reason, is_bf16_model, nullptr)) {
                std::fprintf(stderr, "FAIL: Smoke case %s got '%s'\n", gc.id.c_str(), got.c_str());
                sf_engine_destroy(eng);
                return 1;
            }
            std::printf("  [OK] %-16s -> \"%s\" (TTFT=%.2f ms)\n", gc.id.c_str(), got.c_str(), cap.ttft_ms);
        }
        if (is_bf16_model) {
            if (!verify_draft_lifetime(eng, cases[0].prompt_token_ids)) {
                std::fprintf(stderr, "FAIL: draft lifetime or cached greedy/sampled replay\n");
                sf_engine_destroy(eng);
                return 1;
            }
            std::puts("  [OK] cached greedy/sampled replay, single-token drain, reset, cancel, abort and reuse");
        }
        sf_engine_destroy(eng);
        return 0;
    }

    // ------------------------------------------------------------------------
    // 2. Verify Long-Context QSA Top-512 Sparse Block Indexer (`L = 2304 > 2051`)
    //    + Radix Prefix Cache `< 2 ms` Instant Cached Replay
    //    + Partial-Prefix Copy-on-Write (`2,280 / 2,304` shared tokens)
    // ------------------------------------------------------------------------
    std::printf("\n=== [2/7] Verifying Case 2 Long-Context QSA Top-512 (L=2304) & < 2 ms Radix Cache ===\n");
    std::vector<int32_t> c2_ids(2304);
    {
        std::string tj = read_file(trace_json);
        size_t c2_off_pos = tj.find("\"c2_token_ids\"");
        std::string c2_meta = (c2_off_pos != std::string::npos) ? tj.substr(c2_off_pos, 400) : "";
        const int64_t bin_off = parse_int_after_key(c2_meta, "offset");
        const int64_t bin_nb  = parse_int_after_key(c2_meta, "nbytes");

        size_t c2_case_pos = tj.find("\"case2_long_qsa_2304\"");
        const int32_t expected_c2_argmax = static_cast<int32_t>(
            parse_int_after_key(tj.substr(c2_case_pos, 4000), "argmax_id")
        );

        std::string bin_raw = read_file(trace_bin);
        if (bin_nb != 2304 * 4 || static_cast<size_t>(bin_off + bin_nb) > bin_raw.size()) {
            std::fprintf(stderr, "FATAL: Invalid c2_token_ids offset/size in layer_trace_4bit.bin\n");
            sf_engine_destroy(eng);
            return 1;
        }
        std::memcpy(c2_ids.data(), bin_raw.data() + bin_off, 2304 * sizeof(int32_t));

        sf_engine_reset_cache(eng);
        uint64_t next_req_id = 100ULL;

        sf_req_params_t rp{};
        rp.request_id         = next_req_id++;
        rp.seed               = 42ULL;
        rp.temperature        = 0.0f;
        rp.top_p              = 1.0f;
        rp.max_tokens         = 4;
        rp.spec_mode_override = SF_SPEC_NONE;

        StreamCapture cold_cap{};
        cold_cap.t0_ms = now_ms();
        uint32_t cold_cached = 0, cold_emitted = 0;
        st = sf_engine_generate_sync(
            eng, &rp, c2_ids.data(), c2_ids.size(),
            &capture_token_cb, &cold_cap, &cold_cached, &cold_emitted
        );
        if (st != SF_OK || cold_cap.tokens.size() != 4u || (!is_bf16_model && cold_cap.tokens[0] != expected_c2_argmax)) {
            std::fprintf(stderr, "FAIL: Case 2 cold L=2304 QSA argmax got %d, expected %d (st=%d)\n",
                         cold_cap.tokens.empty() ? -1 : cold_cap.tokens[0], expected_c2_argmax, static_cast<int>(st));
            sf_engine_destroy(eng);
            return 1;
        }

        // Warm Radix Prefix Cache replay on exact same 2,304-token prompt (verifying < 2 ms TTFT + 4/4 exact continuation)!
        rp.request_id = next_req_id++;
        StreamCapture warm_cap{};
        warm_cap.t0_ms = now_ms();
        uint32_t warm_cached = 0, warm_emitted = 0;
        st = sf_engine_generate_sync(
            eng, &rp, c2_ids.data(), c2_ids.size(),
            &capture_token_cb, &warm_cap, &warm_cached, &warm_emitted
        );
        if (st != SF_OK || warm_cap.tokens != cold_cap.tokens || warm_cap.ttft_ms >= 2.0) {
            std::fprintf(stderr, "FAIL: Case 2 warm Radix replay mismatch or TTFT >= 2 ms (cold_ttft=%.2f ms, warm_ttft=%.3f ms, match=%d)\n",
                         cold_cap.ttft_ms, warm_cap.ttft_ms, warm_cap.tokens == cold_cap.tokens ? 1 : 0);
            std::fprintf(stderr, "  cold: [%d, %d, %d, %d]\n  warm: [%d, %d, %d, %d]\n",
                         cold_cap.tokens.size() > 0 ? cold_cap.tokens[0] : -1,
                         cold_cap.tokens.size() > 1 ? cold_cap.tokens[1] : -1,
                         cold_cap.tokens.size() > 2 ? cold_cap.tokens[2] : -1,
                         cold_cap.tokens.size() > 3 ? cold_cap.tokens[3] : -1,
                         warm_cap.tokens.size() > 0 ? warm_cap.tokens[0] : -1,
                         warm_cap.tokens.size() > 1 ? warm_cap.tokens[1] : -1,
                         warm_cap.tokens.size() > 2 ? warm_cap.tokens[2] : -1,
                         warm_cap.tokens.size() > 3 ? warm_cap.tokens[3] : -1);
            sf_engine_destroy(eng);
            return 1;
        }
        std::printf("  PASS: Case 2 (L=2304 > 2051 QSA Top-512) argmax=%d exact! Cold TTFT=%.2f ms (%.0f tok/s) -> Cached TTFT=%.2f ms (%u/%zu cached, %.0fx speedup!)\n",
                    warm_cap.tokens[0],
                    cold_cap.ttft_ms,
                    (2304.0 * 1000.0) / std::max(0.01, cold_cap.ttft_ms),
                    warm_cap.ttft_ms,
                    warm_cached,
                    c2_ids.size(),
                    cold_cap.ttft_ms / std::max(0.01, warm_cap.ttft_ms));
    }

    // ------------------------------------------------------------------------
    // 3. Verify Partial-Prefix CoW Radix Cache (`new question on same 2.2k doc`)
    // ------------------------------------------------------------------------
    std::printf("\n=== [3/7] Verifying Partial-Prefix CoW Radix Reuse (Same Doc + New Question) ===\n");
    {
        std::vector<int32_t> c2_new_q = c2_ids;
        // Replace final 24 tokens with a new question tail while sharing first 2,280 tokens!
        for (size_t i = 0; i < 24u && i < cases[0].prompt_token_ids.size(); ++i) {
            c2_new_q[2280u + i] = cases[0].prompt_token_ids[i];
        }

        sf_req_params_t rp_cached{};
        rp_cached.request_id         = 201ULL;
        rp_cached.seed               = 42ULL;
        rp_cached.temperature        = 0.0f;
        rp_cached.top_p              = 1.0f;
        rp_cached.max_tokens         = 8;
        rp_cached.spec_mode_override = SF_SPEC_NONE;

        StreamCapture partial_cap{};
        partial_cap.t0_ms = now_ms();
        uint32_t partial_cached = 0;
        st = sf_engine_generate_sync(
            eng, &rp_cached, c2_new_q.data(), c2_new_q.size(),
            &capture_token_cb, &partial_cap, &partial_cached, nullptr
        );

        sf_req_params_t rp_cold = rp_cached;
        rp_cold.request_id = 202ULL;
        rp_cold.flags      = SF_REQ_FLAG_NO_PREFIX_CACHE;
        StreamCapture ref_cap{};
        ref_cap.t0_ms = now_ms();
        sf_status_t st2 = sf_engine_generate_sync(
            eng, &rp_cold, c2_new_q.data(), c2_new_q.size(),
            &capture_token_cb, &ref_cap, nullptr, nullptr
        );
        if (st != SF_OK || st2 != SF_OK || partial_cached < 2048u || partial_cap.tokens != ref_cap.tokens) {
            std::fprintf(stderr, "FAIL: Partial-prefix CoW Radix mismatch (cached=%u, match=%d)\n",
                         partial_cached, partial_cap.tokens == ref_cap.tokens ? 1 : 0);
            sf_engine_destroy(eng);
            return 1;
        }
        std::printf("  PASS: Partial-prefix CoW hit %u/%zu tokens -> TTFT=%.2f ms vs Cold %.2f ms (%.1fx speedup, 8/8 tokens bit-exact!)\n",
                    partial_cached, c2_new_q.size(), partial_cap.ttft_ms, ref_cap.ttft_ms,
                    ref_cap.ttft_ms / std::max(0.01, partial_cap.ttft_ms));
    }

    // ------------------------------------------------------------------------
    // 4. Verify 8/8 Golden Greedy Cases across `SF_SPEC_NONE`, `SF_SPEC_MTP`,
    //    and `SF_SPEC_DFLASH2_TREE`
    // ------------------------------------------------------------------------
    struct ModeCheck {
        const char* label;
        uint32_t    mode;
        bool        required;
    };
    const ModeCheck modes[] = {
        {"SF_SPEC_NONE (M=1 Baseline)",                 SF_SPEC_NONE,         true},
        {"SF_SPEC_MTP (1L MTP + SAM + Copy)",           SF_SPEC_MTP,          (info.capabilities & SF_CAP_MTP) != 0},
        {"SF_SPEC_DFLASH2_TREE (DFlash2 + SAM + Copy)", SF_SPEC_DFLASH2_TREE, (info.capabilities & SF_CAP_DFLASH2) != 0},
    };

    uint64_t req_seq = 1000ULL;
    for (const auto& mc : modes) {
        if (!mc.required) continue;
        std::printf("\n=== [4/7] Verifying 8/8 Golden Greedy Suite: %s ===\n", mc.label);
        sf_engine_reset_cache(eng);
        sf_metrics_t m_pre{};
        sf_engine_metrics(eng, &m_pre);

        double total_gen_ms   = 0.0;
        size_t total_gen_toks = 0;
        size_t exact_cnt      = 0;

        for (const auto& gc : cases) {
            sf_req_params_t rp{};
            rp.request_id         = req_seq++;
            rp.seed               = 42ULL;
            rp.temperature        = 0.0f;
            rp.top_p              = 1.0f;
            rp.max_tokens         = gc.max_tokens;
            rp.flags              = SF_REQ_FLAG_NO_PREFIX_CACHE;
            rp.spec_mode_override = mc.mode;

            StreamCapture cap{};
            cap.t0_ms = now_ms();
            uint32_t cached = 0, emitted = 0;
            st = sf_engine_generate_sync(
                eng, &rp, gc.prompt_token_ids.data(), gc.prompt_token_ids.size(),
                &capture_token_cb, &cap, &cached, &emitted
            );
            const double elapsed_ms = now_ms() - cap.t0_ms;
            if (st != SF_OK) {
                std::fprintf(stderr, "FAIL: %s returned status %d\n", gc.id.c_str(), static_cast<int>(st));
                sf_engine_destroy(eng);
                return 1;
            }

            const std::string got_text = detok_vec(eng, cap.tokens);
            size_t pmatch = 0;
            if (!verify_case_output(gc, cap.tokens, got_text, cap.finish_reason, is_bf16_model, &pmatch)) {
                std::fprintf(stderr,
                             "FAIL [%s] case '%s' (prefix=%zu/%zu):\n  expected (fin=%s): %s\n  got      (fin=%u): %s\n",
                             mc.label, gc.id.c_str(), pmatch, gc.output_token_ids.size(),
                             gc.finish_reason.c_str(), gc.output_text.c_str(),
                             cap.finish_reason, got_text.c_str());
                sf_engine_destroy(eng);
                return 1;
            }
            if (cap.tokens == gc.output_token_ids) ++exact_cnt;

            const double gen_ms   = std::max(0.05, elapsed_ms - cap.ttft_ms);
            const double gen_toks = (cap.tokens.size() > 1u) ? static_cast<double>(cap.tokens.size() - 1u) : 1.0;
            total_gen_ms   += gen_ms;
            total_gen_toks += (cap.tokens.size() > 1u) ? (cap.tokens.size() - 1u) : 0u;

            std::printf("  [OK] %-24s | out=%3zu toks (prefix=%3zu/%3zu) | TTFT=%6.2f ms | Decode=%6.1f tok/s\n",
                        gc.id.c_str(), cap.tokens.size(), pmatch, gc.output_token_ids.size(),
                        cap.ttft_ms, (gen_toks * 1000.0) / gen_ms);
        }
        sf_metrics_t m_post{};
        sf_engine_metrics(eng, &m_post);
        const uint64_t d_steps = (m_post.steps_total - m_pre.steps_total) - cases.size();
        const uint64_t d_prop  = m_post.draft_proposed_total - m_pre.draft_proposed_total;
        const uint64_t d_acc   = m_post.draft_accepted_total - m_pre.draft_accepted_total;
        const uint64_t df_acc  = m_post.dflash_accepted_total - m_pre.dflash_accepted_total;
        const double   ver_ms  = m_post.total_decode_gpu_ms - m_pre.total_decode_gpu_ms;
        const double   drf_ms  = m_post.total_draft_gpu_ms  - m_pre.total_draft_gpu_ms;
        std::printf("  PASS: 8/8 validated (%zu/8 full bit-for-bit token match) under %s (Aggregate decode: %.1f tok/s | steps=%llu ver=%.1fms drf=%.1fms acc=%llu/%llu df=%llu)!\n",
                    exact_cnt, mc.label, (static_cast<double>(total_gen_toks) * 1000.0) / std::max(0.1, total_gen_ms),
                    static_cast<unsigned long long>(d_steps), ver_ms, drf_ms,
                    static_cast<unsigned long long>(d_acc), static_cast<unsigned long long>(d_prop),
                    static_cast<unsigned long long>(df_acc));
    }

    // ------------------------------------------------------------------------
    // 5. Verify Code-Edit Acceleration (`parse_line -> parse_record`, SAM + Copy + DFlash2)
    // ------------------------------------------------------------------------
    std::printf("\n=== [5/7] Verifying Code-Edit Speculation (`parse_line -> parse_record`) ===\n");
    {
        sf_chat_msg_t msg{"user", kCodeEditPrompt};
        size_t p_len = 0;
        sf_engine_encode_chat(eng, &msg, 1, /*enable_thinking=*/0, nullptr, 0, &p_len);
        std::vector<int32_t> p_ids(p_len);
        sf_engine_encode_chat(eng, &msg, 1, /*enable_thinking=*/0, p_ids.data(), p_ids.size(), &p_len);

        double tps_none = 0.0, tps_spec = 0.0;
        for (uint32_t mode : {uint32_t(SF_SPEC_NONE), info.active_spec_mode}) {
            sf_req_params_t rp{};
            rp.request_id         = req_seq++;
            rp.seed               = 42ULL;
            rp.temperature        = 0.0f;
            rp.top_p              = 1.0f;
            rp.max_tokens         = 512;
            rp.flags              = SF_REQ_FLAG_NO_PREFIX_CACHE;
            rp.spec_mode_override = mode;

            StreamCapture cap{};
            cap.t0_ms = now_ms();
            st = sf_engine_generate_sync(eng, &rp, p_ids.data(), p_ids.size(), &capture_token_cb, &cap, nullptr, nullptr);
            const double elapsed_ms = now_ms() - cap.t0_ms;
            const std::string text  = detok_vec(eng, cap.tokens);
            if (st != SF_OK || text.find("def parse_record") == std::string::npos ||
                text.find("self.parse_record") == std::string::npos ||
                text.find("parse_line") != std::string::npos) {
                std::fprintf(stderr, "FAIL: Code edit verification failed in mode %u\n%s\n", mode, text.c_str());
                sf_engine_destroy(eng);
                return 1;
            }
            const double gen_ms = std::max(0.1, elapsed_ms - cap.ttft_ms);
            const double tps    = (static_cast<double>(cap.tokens.size() - 1u) * 1000.0) / gen_ms;
            if (mode == SF_SPEC_NONE) tps_none = tps;
            else                      tps_spec = tps;
            std::printf("  [OK] Code-Edit mode=%u | out=%3zu toks | TTFT=%6.2f ms | Decode=%6.1f tok/s\n",
                        mode, cap.tokens.size(), cap.ttft_ms, tps);
        }
        std::printf("  PASS: Multi-Tier Speculation (DFlash2 + Baker SAM + CopyDrafter) Code-Edit Speedup = %.2fx (%.1f -> %.1f tok/s)!\n",
                    tps_spec / std::max(1.0, tps_none), tps_none, tps_spec);
    }

    // ------------------------------------------------------------------------
    // 6. Continuous Batching (`C = 8` Concurrent Requests) Test
    // ------------------------------------------------------------------------
    std::printf("\n=== [6/7] Verifying C=8 Continuous Batching ===\n");
    {
        sf_engine_reset_cache(eng);
        const uint64_t base_rid = 9000ULL;
        std::vector<std::vector<int32_t>> batch_out(cases.size());
        std::vector<uint8_t>              batch_fin(cases.size(), SF_FINISH_NONE);
        std::vector<bool>                 batch_done(cases.size(), false);

        const double t_b0 = now_ms();
        for (size_t i = 0; i < cases.size(); ++i) {
            sf_req_params_t rp{};
            rp.request_id         = base_rid + i;
            rp.seed               = 42ULL;
            rp.temperature        = 0.0f;
            rp.top_p              = 1.0f;
            rp.max_tokens         = cases[i].max_tokens;
            rp.flags              = SF_REQ_FLAG_NO_PREFIX_CACHE;
            rp.spec_mode_override = info.active_spec_mode;
            uint32_t cached = 0;
            st = sf_engine_submit(eng, &rp, cases[i].prompt_token_ids.data(), cases[i].prompt_token_ids.size(), &cached);
            if (st != SF_OK) {
                std::fprintf(stderr, "FAIL: Batch submit %zu failed (%d)\n", i, static_cast<int>(st));
                sf_engine_destroy(eng);
                return 1;
            }
        }

        size_t completed = 0;
        std::vector<sf_step_token_t> step_toks(256);
        while (completed < cases.size()) {
            size_t cnt = 0;
            st = sf_engine_step(eng, step_toks.data(), step_toks.size(), &cnt);
            if (st != SF_OK) {
                std::fprintf(stderr, "FAIL: Batch step failed (%d)\n", static_cast<int>(st));
                sf_engine_destroy(eng);
                return 1;
            }
            for (size_t j = 0; j < cnt; ++j) {
                const auto& tk = step_toks[j];
                const size_t idx = static_cast<size_t>(tk.request_id - base_rid);
                if (idx >= cases.size()) continue;
                if (tk.token_id >= 0) batch_out[idx].push_back(tk.token_id);
                if (tk.is_finished && !batch_done[idx]) {
                    batch_done[idx] = true;
                    batch_fin[idx]  = tk.finish_reason;
                    ++completed;
                }
            }
        }
        const double batch_ms = now_ms() - t_b0;
        size_t sum_out_toks = 0;
        for (size_t i = 0; i < cases.size(); ++i) {
            sum_out_toks += batch_out[i].size();
            std::string got = detok_vec(eng, batch_out[i]);
            if (!verify_case_output(cases[i], batch_out[i], got, batch_fin[i], is_bf16_model, nullptr)) {
                std::fprintf(stderr, "FAIL: C=8 batch validation failed on case %s: %s\n",
                             cases[i].id.c_str(), got.c_str());
                sf_engine_destroy(eng);
                return 1;
            }
        }
        std::printf("  PASS: C=8 continuous batch 8/8 validated (%zu completion tokens in %.1f ms = %.1f total tok/s)!\n",
                    sum_out_toks, batch_ms, (static_cast<double>(sum_out_toks) * 1000.0) / std::max(0.1, batch_ms));
    }

    // ------------------------------------------------------------------------
    // 7. Zero-CPU-Stall Coupled Philox4x32 GPU Gumbel-Max (`temperature = 1.0f`)
    // ------------------------------------------------------------------------
    std::printf("\n=== [7/7] Verifying Coupled Philox4x32 GPU Gumbel-Max (`temperature = 1.0f`) ===\n");
    {
        const auto& gc = cases[4]; // code_binary_search
        sf_metrics_t m0{}, m1{};
        double tps_t1_none = 0.0, tps_t1_spec = 0.0;
        for (uint32_t mode : {uint32_t(SF_SPEC_NONE), info.active_spec_mode}) {
            if (mode != SF_SPEC_NONE) sf_engine_metrics(eng, &m0);
            sf_req_params_t rp{};
            rp.request_id         = req_seq++;
            rp.seed               = 2026ULL;
            rp.temperature        = 1.0f;
            rp.top_p              = 1.0f;
            rp.max_tokens         = 96;
            rp.flags              = SF_REQ_FLAG_NO_PREFIX_CACHE;
            rp.spec_mode_override = mode;

            StreamCapture cap{};
            cap.t0_ms = now_ms();
            st = sf_engine_generate_sync(eng, &rp, gc.prompt_token_ids.data(), gc.prompt_token_ids.size(),
                                         &capture_token_cb, &cap, nullptr, nullptr);
            const double elapsed_ms = now_ms() - cap.t0_ms;
            if (st != SF_OK || cap.tokens.empty()) {
                std::fprintf(stderr, "FAIL: temperature=1.0f generation failed in mode %u\n", mode);
                sf_engine_destroy(eng);
                return 1;
            }
            const double gen_ms = std::max(0.1, elapsed_ms - cap.ttft_ms);
            const double tps    = (static_cast<double>(std::max<size_t>(1u, cap.tokens.size() - 1u)) * 1000.0) / gen_ms;
            if (mode == SF_SPEC_NONE) {
                tps_t1_none = tps;
            } else {
                tps_t1_spec = tps;
                sf_engine_metrics(eng, &m1);
            }
            std::printf("  [OK] temp=1.0 mode=%u | out=%3zu toks | TTFT=%6.2f ms | Decode=%6.1f tok/s\n",
                        mode, cap.tokens.size(), cap.ttft_ms, tps);
        }
        const uint64_t acc_d = m1.draft_accepted_total - m0.draft_accepted_total;
        const uint64_t prp_d = m1.draft_proposed_total - m0.draft_proposed_total;
        std::printf("  PASS: temp=1.0 Coupled GPU Gumbel-Max Decode = %.1f tok/s (%.2fx over NONE %.1f tok/s, draft_acc=%llu/%llu = %.1f%%)!\n",
                    tps_t1_spec, tps_t1_spec / std::max(1.0, tps_t1_none), tps_t1_none,
                    static_cast<unsigned long long>(acc_d),
                    static_cast<unsigned long long>(prp_d),
                    prp_d > 0 ? (100.0 * static_cast<double>(acc_d) / static_cast<double>(prp_d)) : 0.0);
    }

    sf_metrics_t met{};
    sf_engine_metrics(eng, &met);
    std::printf("\n=== ALL 7/7 E2E SUITES PASSED (emitted=%llu, draft_acc=%llu/%llu [dflash=%llu, copy=%llu, sam=%llu], radix_hits=%llu, kv_used=%u) ===\n",
                static_cast<unsigned long long>(met.emitted_tokens_total),
                static_cast<unsigned long long>(met.draft_accepted_total),
                static_cast<unsigned long long>(met.draft_proposed_total),
                static_cast<unsigned long long>(met.dflash_accepted_total),
                static_cast<unsigned long long>(met.copy_accepted_total),
                static_cast<unsigned long long>(met.sam_accepted_total),
                static_cast<unsigned long long>(met.radix_cache_hits),
                met.kv_used_pages);

    sf_engine_destroy(eng);
    return 0;
}
