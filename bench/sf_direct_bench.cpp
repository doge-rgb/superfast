// ============================================================================
// bench/sf_direct_bench.cpp — Pure C++20 Zero-HTTP Direct C-ABI Benchmark Runner
//
// Dynamically loads `libsuperfast.dylib` via POSIX `dlopen`/`dlsym` (`sf_abi.h`)
// and executes:
//   1. 8/8 Deterministic Greedy Golden Verification (`tests/golden/golden_4bit_greedy.json`)
//   2. C1 Direct GPU Decode:
//        - C1 Prose (`spec_ab.py` Mars lighthouse story, 3x 256 tok)
//        - C1 Code Rename (`spec_ab.py` `parse_line -> parse_record`, 2x ~600 tok)
//        - C1 Structured / Copy-Rich Refactor (+ Predicted Outputs hint A/B)
//   3. Multi-Stream Continuous Batching (`C = 1, 2, 4, 8, 16, 32, 64`)
//   4. Cold Long-Context Prefill (`7.5k, 29.3k, 61.3k` from `tests/golden/qwen4_bench_docs.json`)
//   5. Radix Cached Multi-Turn TTFT (`ms` & effective `tok/s`, 5-turn `~29.3k` replay)
//
// Build:
//   clang++ -std=c++20 -O3 -mcpu=apple-m3 -Wall -Wextra -Werror -Wno-unused-parameter \
//       -I. -Iinclude bench/sf_direct_bench.cpp -o bin/sf-direct-bench
// ============================================================================

#include "sf_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <strings.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

// ============================================================================
// Minimal Self-Contained RFC-8259 JSON Parser & Writer (Zero External Deps)
// ============================================================================
struct JsonVal {
    enum Kind { kNull, kBool, kInt, kNum, kStr, kArr, kObj } kind = kNull;
    bool bval = false;
    int64_t ival = 0;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    const JsonVal* get(const std::string& key) const {
        if (kind != kObj) return nullptr;
        for (auto it = obj.rbegin(); it != obj.rend(); ++it) {
            if (it->first == key) return &it->second;
        }
        return nullptr;
    }

    std::string str_or(const std::string& def = "") const {
        return (kind == kStr) ? sval : def;
    }

    int64_t int_or(int64_t def = 0) const {
        if (kind == kInt) return ival;
        if (kind == kNum) return static_cast<int64_t>(nval);
        return def;
    }

    double num_or(double def = 0.0) const {
        if (kind == kNum) return nval;
        if (kind == kInt) return static_cast<double>(ival);
        return def;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    JsonVal parse() {
        skip_ws();
        JsonVal v = parse_val();
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::runtime_error("JSON trailing bytes at offset " + std::to_string(pos_));
        }
        return v;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[pos_]);
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    JsonVal parse_val() {
        skip_ws();
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected EOF in JSON");
        char c = s_[pos_];
        if (c == 'n') return parse_lit("null", JsonVal{});
        if (c == 't') {
            JsonVal v; v.kind = JsonVal::kBool; v.bval = true;
            return parse_lit("true", v);
        }
        if (c == 'f') {
            JsonVal v; v.kind = JsonVal::kBool; v.bval = false;
            return parse_lit("false", v);
        }
        if (c == '"') {
            JsonVal v; v.kind = JsonVal::kStr; v.sval = parse_str();
            return v;
        }
        if (c == '[') return parse_arr();
        if (c == '{') return parse_obj();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_num();
        throw std::runtime_error(std::string("Unexpected JSON char '") + c + "'");
    }

    JsonVal parse_lit(const char* lit, JsonVal v) {
        size_t len = std::strlen(lit);
        if (pos_ + len > s_.size() || s_.compare(pos_, len, lit) != 0) {
            throw std::runtime_error(std::string("Expected JSON literal ") + lit);
        }
        pos_ += len;
        return v;
    }

    uint16_t parse_hex4() {
        if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated \\uXXXX");
        uint16_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            uint16_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint16_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint16_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<uint16_t>(c - 'A' + 10);
            else throw std::runtime_error("Bad hex in \\uXXXX");
            v = static_cast<uint16_t>((v << 4) | d);
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    std::string parse_str() {
        ++pos_; // '"'
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= s_.size()) throw std::runtime_error("EOF in string escape");
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint16_t u1 = parse_hex4();
                        uint32_t cp = u1;
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu &&
                            pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint16_t u2 = parse_hex4();
                            if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                                cp = 0x10000u + (((static_cast<uint32_t>(u1) - 0xD800u) << 10) |
                                                 (static_cast<uint32_t>(u2) - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        throw std::runtime_error("Invalid JSON escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonVal parse_arr() {
        ++pos_; // '['
        JsonVal v; v.kind = JsonVal::kArr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return v;
        }
        while (true) {
            v.arr.push_back(parse_val());
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                return v;
            }
            throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
    }

    JsonVal parse_obj() {
        ++pos_; // '{'
        JsonVal v; v.kind = JsonVal::kObj;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return v;
        }
        while (true) {
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != '"') {
                throw std::runtime_error("Expected string key in JSON object");
            }
            std::string key = parse_str();
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                throw std::runtime_error("Expected ':' in JSON object");
            }
            ++pos_;
            v.obj.emplace_back(std::move(key), parse_val());
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                return v;
            }
            throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
    }

    JsonVal parse_num() {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        std::string raw = s_.substr(start, pos_ - start);
        JsonVal v;
        if (!is_float) {
            try {
                v.kind = JsonVal::kInt;
                v.ival = std::stoll(raw);
                return v;
            } catch (...) {}
        }
        v.kind = JsonVal::kNum;
        v.nval = std::stod(raw);
        return v;
    }
};

std::string read_file_str(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open file: " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

std::string json_escape(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

// ============================================================================
// Dynamic Library Table (`dlopen` / `dlsym` against `sf_abi.h`)
// ============================================================================
struct SfApi {
    void* handle = nullptr;
    decltype(&sf_engine_create)       create = nullptr;
    decltype(&sf_engine_destroy)      destroy = nullptr;
    decltype(&sf_engine_info)         info = nullptr;
    decltype(&sf_engine_metrics)      metrics = nullptr;
    decltype(&sf_engine_reset_cache)  reset_cache = nullptr;
    decltype(&sf_engine_tokenize)     tokenize = nullptr;
    decltype(&sf_engine_encode_chat)  encode_chat = nullptr;
    decltype(&sf_engine_detokenize)   detokenize = nullptr;
    decltype(&sf_engine_submit)       submit = nullptr;
    decltype(&sf_engine_cancel)       cancel = nullptr;
    decltype(&sf_engine_abort_all)    abort_all = nullptr;
    decltype(&sf_engine_step)         step = nullptr;

    void load(const std::string& lib_path) {
        handle = ::dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            const char* err = ::dlerror();
            throw std::runtime_error("dlopen('" + lib_path + "') failed: " + (err ? err : "unknown"));
        }
        auto sym = [&](const char* name, auto& dst) {
            ::dlerror();
            void* p = ::dlsym(handle, name);
            if (!p) {
                const char* err = ::dlerror();
                throw std::runtime_error(std::string("missing symbol ") + name + ": " + (err ? err : ""));
            }
            dst = reinterpret_cast<std::decay_t<decltype(dst)>>(p);
        };
        sym("sf_engine_create", create);
        sym("sf_engine_destroy", destroy);
        sym("sf_engine_info", info);
        sym("sf_engine_metrics", metrics);
        sym("sf_engine_reset_cache", reset_cache);
        sym("sf_engine_tokenize", tokenize);
        sym("sf_engine_encode_chat", encode_chat);
        sym("sf_engine_detokenize", detokenize);
        sym("sf_engine_submit", submit);
        sym("sf_engine_cancel", cancel);
        sym("sf_engine_abort_all", abort_all);
        sym("sf_engine_step", step);
    }

    ~SfApi() {
        if (handle) ::dlclose(handle);
    }
};

constexpr int32_t kQwen4TokEndOfText = 248044;
constexpr int32_t kQwen4TokImEnd     = 248046;

std::vector<int32_t> encode_user_prompt(
    const SfApi& api,
    const sf_engine_t* engine,
    const std::string& user_text,
    int enable_thinking = 0
) {
    sf_chat_msg_t msg{"user", user_text.c_str()};
    size_t len = 0;
    sf_status_t qrc = api.encode_chat(engine, &msg, 1, enable_thinking, nullptr, 0, &len);
    std::vector<int32_t> buf(std::max<size_t>(len, user_text.size() + 64));
    size_t out_len = 0;
    sf_status_t rc = api.encode_chat(engine, &msg, 1, enable_thinking, buf.data(), buf.size(), &out_len);
    if (rc != SF_OK && qrc != SF_OK) {
        throw std::runtime_error("sf_engine_encode_chat failed rc=" + std::to_string(rc));
    }
    if (out_len > buf.size()) {
        buf.resize(out_len);
        rc = api.encode_chat(engine, &msg, 1, enable_thinking, buf.data(), buf.size(), &out_len);
        if (rc != SF_OK) throw std::runtime_error("sf_engine_encode_chat retry failed");
    }
    buf.resize(out_len);
    return buf;
}

std::vector<int32_t> encode_messages(
    const SfApi& api,
    const sf_engine_t* engine,
    const std::vector<std::pair<std::string, std::string>>& turns,
    int enable_thinking = 0
) {
    std::vector<sf_chat_msg_t> msgs;
    msgs.reserve(turns.size());
    for (const auto& kv : turns) {
        msgs.push_back(sf_chat_msg_t{kv.first.c_str(), kv.second.c_str()});
    }
    size_t total_chars = 64;
    for (const auto& kv : turns) total_chars += kv.second.size() + 32;
    std::vector<int32_t> buf(total_chars);
    size_t out_len = 0;
    sf_status_t rc = api.encode_chat(engine, msgs.data(), msgs.size(), enable_thinking, buf.data(), buf.size(), &out_len);
    if (rc != SF_OK || out_len > buf.size()) {
        size_t exact = out_len;
        if (exact <= buf.size()) {
            api.encode_chat(engine, msgs.data(), msgs.size(), enable_thinking, nullptr, 0, &exact);
        }
        buf.resize(std::max<size_t>(exact, 1));
        rc = api.encode_chat(engine, msgs.data(), msgs.size(), enable_thinking, buf.data(), buf.size(), &out_len);
        if (rc != SF_OK) throw std::runtime_error("sf_engine_encode_chat multi-turn failed");
    }
    buf.resize(out_len);
    return buf;
}

std::vector<int32_t> tokenize_raw(const SfApi& api, const sf_engine_t* engine, const std::string& text) {
    if (text.empty()) return {};
    std::vector<int32_t> buf(text.size() + 32);
    size_t out_len = 0;
    sf_status_t rc = api.tokenize(engine, text.data(), text.size(), buf.data(), buf.size(), &out_len);
    if (rc != SF_OK || out_len > buf.size()) {
        size_t exact = out_len;
        if (exact <= buf.size()) {
            api.tokenize(engine, text.data(), text.size(), nullptr, 0, &exact);
        }
        buf.resize(std::max<size_t>(exact, 1));
        rc = api.tokenize(engine, text.data(), text.size(), buf.data(), buf.size(), &out_len);
        if (rc != SF_OK) throw std::runtime_error("sf_engine_tokenize failed");
    }
    buf.resize(out_len);
    return buf;
}

std::string detokenize_ids(const SfApi& api, const sf_engine_t* engine, const std::vector<int32_t>& ids) {
    if (ids.empty()) return {};
    std::vector<char> buf(ids.size() * 16 + 64);
    size_t out_bytes = 0;
    sf_status_t rc = api.detokenize(engine, ids.data(), ids.size(), buf.data(), buf.size(), &out_bytes);
    if (rc != SF_OK || out_bytes > buf.size()) {
        size_t exact = out_bytes;
        if (exact <= buf.size()) {
            api.detokenize(engine, ids.data(), ids.size(), nullptr, 0, &exact);
        }
        buf.resize(std::max<size_t>(exact, 1));
        rc = api.detokenize(engine, ids.data(), ids.size(), buf.data(), buf.size(), &out_bytes);
        if (rc != SF_OK) return {};
    }
    return std::string(buf.data(), out_bytes);
}

// ============================================================================
// Single & Batched Step Runner Utilities
// ============================================================================
struct SingleRunResult {
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t emitted_tokens = 0;
    uint32_t steps = 0;
    uint32_t dflash_accepted = 0;
    uint32_t mtp_accepted = 0;
    uint32_t sam_accepted = 0;
    uint32_t copy_accepted = 0;
    uint8_t  finish_reason = SF_FINISH_NONE;
    double   ttft_ms = 0.0;
    double   e2e_ms = 0.0;
    double   decode_tps = 0.0;
    double   prefill_tps = 0.0;
    std::vector<int32_t> token_ids;
};

uint64_t g_next_req_id = 1;

SingleRunResult run_single_direct(
    const SfApi& api,
    sf_engine_t* engine,
    const std::vector<int32_t>& prompt_tokens,
    int32_t max_tokens,
    float temperature,
    uint32_t flags,
    const std::vector<int32_t>& prediction_tokens = {}
) {
    SingleRunResult res;
    res.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());

    sf_req_params_t params{};
    params.request_id = g_next_req_id++;
    params.seed = 20261226ULL;
    params.cache_salt_hash = 0;
    params.temperature = temperature;
    params.top_p = 1.0f;
    params.top_k = 0;
    params.max_tokens = max_tokens;
    params.flags = flags;
    params.spec_mode_override = SF_SPEC_DEFAULT;
    params.prediction_tokens = prediction_tokens.empty() ? nullptr : prediction_tokens.data();
    params.prediction_len = static_cast<uint32_t>(prediction_tokens.size());
    params.reserved = 0;

    const bool ignore_eos = (flags & SF_REQ_FLAG_IGNORE_EOS) != 0;
    std::vector<sf_step_token_t> step_buf(256);

    const auto t0 = Clock::now();
    auto t_first = t0;
    auto t_last = t0;
    bool got_first = false;

    sf_status_t sub_rc = api.submit(
        engine, &params, prompt_tokens.data(), prompt_tokens.size(), &res.cached_tokens);
    if (sub_rc != SF_OK) {
        throw std::runtime_error("sf_engine_submit failed rc=" + std::to_string(sub_rc));
    }

    bool done = false;
    while (!done) {
        size_t count = 0;
        sf_status_t rc = api.step(engine, step_buf.data(), step_buf.size(), &count);
        if (rc != SF_OK) {
            throw std::runtime_error("sf_engine_step failed rc=" + std::to_string(rc));
        }
        if (count > 0) ++res.steps;
        const auto now = Clock::now();

        for (size_t i = 0; i < count; ++i) {
            const auto& tok = step_buf[i];
            if (tok.request_id != params.request_id) continue;
            if (tok.token_id >= 0) {
                const bool is_eos = (tok.token_id == kQwen4TokImEnd || tok.token_id == kQwen4TokEndOfText);
                if (!(!ignore_eos && is_eos)) {
                    if (!got_first) {
                        t_first = now;
                        got_first = true;
                    }
                    t_last = now;
                    res.token_ids.push_back(tok.token_id);
                    ++res.emitted_tokens;
                    if (tok.draft_source == 1) ++res.dflash_accepted;
                    else if (tok.draft_source == 2) ++res.mtp_accepted;
                    else if (tok.draft_source == 3) ++res.sam_accepted;
                    else if (tok.draft_source == 4) ++res.copy_accepted;
                }
            }
            if (tok.is_finished) {
                if (!got_first) {
                    t_first = now;
                    t_last = now;
                    got_first = true;
                }
                res.finish_reason = tok.finish_reason;
                done = true;
                break;
            }
        }
    }

    const auto t_end = Clock::now();
    res.ttft_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();
    res.e2e_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
    const double decode_s = std::chrono::duration<double>(t_last - t_first).count();
    if (res.emitted_tokens > 1 && decode_s > 1e-9) {
        res.decode_tps = static_cast<double>(res.emitted_tokens - 1) / decode_s;
    } else if (res.emitted_tokens >= 1 && res.e2e_ms > 1e-6) {
        // Single-step speculative burst completed all tokens in one verify step!
        res.decode_tps = static_cast<double>(res.emitted_tokens) / (res.e2e_ms / 1000.0);
    }
    if (res.ttft_ms > 1e-6) {
        res.prefill_tps = static_cast<double>(res.prompt_tokens) / (res.ttft_ms / 1000.0);
    }
    return res;
}

struct BatchRunResult {
    int concurrency = 1;
    uint32_t total_emitted = 0;
    uint32_t steps = 0;
    double wall_ms = 0.0;
    double per_req_tps = 0.0;
    double sum_tps = 0.0;
    double wall_tps = 0.0;
    double mean_ttft_ms = 0.0;
    double p50_ttft_ms = 0.0;
    double p95_ttft_ms = 0.0;
};

const std::vector<std::string> kBatchPrompts = {
    "Write a detailed technical essay of at least 1500 words explaining how transformer language models generate text: tokenization, attention, the KV cache, sampling and speculative decoding.",
    "请写一篇不少于两千字的文章，分章节详细论述中国古代四大发明的起源、传播以及对世界文明的影响。",
    "Write a complete, production-quality Python module implementing an LRU cache with TTL expiry, thread safety and statistics, with full docstrings, type hints and a pytest test suite.",
    "Explain the history of the Roman Empire from the founding of the city to the fall of Constantinople in great detail, period by period.",
    "用中文详细讲解快速排序、归并排序和堆排序的原理、时间与空间复杂度、稳定性和适用场景，并为每种算法给出带注释的 C++ 实现。",
    "Write a long short story of about 2000 words about an engineer who builds a lighthouse on Mars.",
    "Write a comprehensive step-by-step guide to running a production Kubernetes cluster: networking, storage, security, observability and upgrades, explaining the reasoning behind every step.",
    "请详细规划一次从成都到拉萨的十天自驾旅行，包括每天的路线、里程、景点、住宿建议、高原反应的预防和车辆准备。",
};

BatchRunResult run_batch_direct(
    const SfApi& api,
    sf_engine_t* engine,
    int concurrency,
    int32_t decode_tokens,
    float temperature
) {
    struct SlotState {
        uint64_t req_id = 0;
        Clock::time_point t_sub{};
        Clock::time_point t_first{};
        Clock::time_point t_last{};
        bool got_first = false;
        bool finished = false;
        uint32_t emitted = 0;
    };

    std::vector<std::vector<int32_t>> prompts(static_cast<size_t>(concurrency));
    for (int i = 0; i < concurrency; ++i) {
        // Prepend stream index tag so all C concurrent slots have distinct uncached prompts
        std::string p = "[stream-" + std::to_string(i) + "] " +
                        kBatchPrompts[static_cast<size_t>(i) % kBatchPrompts.size()];
        prompts[static_cast<size_t>(i)] = encode_user_prompt(api, engine, p, 0);
    }

    std::unordered_map<uint64_t, size_t> id_to_idx;
    std::vector<SlotState> states(static_cast<size_t>(concurrency));
    std::queue<size_t> pending;

    const auto w0 = Clock::now();
    int active_count = 0;
    int finished_count = 0;

    auto try_submit = [&](size_t idx) -> bool {
        sf_req_params_t params{};
        params.request_id = g_next_req_id++;
        params.seed = 20261226ULL + idx;
        params.temperature = temperature;
        params.top_p = 1.0f;
        params.top_k = 0;
        params.max_tokens = decode_tokens;
        params.flags = SF_REQ_FLAG_IGNORE_EOS | SF_REQ_FLAG_NO_PREFIX_CACHE;
        uint32_t cached = 0;
        const auto now = Clock::now();
        sf_status_t rc = api.submit(
            engine, &params, prompts[idx].data(), prompts[idx].size(), &cached);
        if (rc == SF_OK) {
            states[idx].req_id = params.request_id;
            states[idx].t_sub = now;
            id_to_idx[params.request_id] = idx;
            ++active_count;
            return true;
        }
        if (rc == SF_ERR_ADMISSION_FULL) {
            return false;
        }
        throw std::runtime_error("batch sf_engine_submit failed rc=" + std::to_string(rc));
    };

    for (size_t i = 0; i < static_cast<size_t>(concurrency); ++i) {
        if (!try_submit(i)) {
            for (size_t j = i; j < static_cast<size_t>(concurrency); ++j) {
                pending.push(j);
            }
            break;
        }
    }

    std::vector<sf_step_token_t> step_buf(4096);
    uint32_t steps = 0;

    while (finished_count < concurrency) {
        while (!pending.empty()) {
            size_t nxt = pending.front();
            if (try_submit(nxt)) pending.pop();
            else break;
        }
        size_t count = 0;
        sf_status_t rc = api.step(engine, step_buf.data(), step_buf.size(), &count);
        if (rc != SF_OK) {
            throw std::runtime_error("batch sf_engine_step failed rc=" + std::to_string(rc));
        }
        if (count > 0) ++steps;
        const auto now = Clock::now();

        for (size_t k = 0; k < count; ++k) {
            const auto& tok = step_buf[k];
            auto it = id_to_idx.find(tok.request_id);
            if (it == id_to_idx.end()) continue;
            auto& st = states[it->second];
            if (tok.token_id >= 0) {
                if (!st.got_first) {
                    st.t_first = now;
                    st.got_first = true;
                }
                st.t_last = now;
                ++st.emitted;
            }
            if (tok.is_finished && !st.finished) {
                if (!st.got_first) {
                    st.t_first = now;
                    st.t_last = now;
                    st.got_first = true;
                }
                st.finished = true;
                --active_count;
                ++finished_count;
            }
        }
    }
    const auto w1 = Clock::now();

    BatchRunResult out;
    out.concurrency = concurrency;
    out.steps = steps;
    out.wall_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();

    std::vector<double> ttfts;
    double sum_tps = 0.0;
    for (const auto& st : states) {
        out.total_emitted += st.emitted;
        double ttft = std::chrono::duration<double, std::milli>(st.t_first - w0).count();
        ttfts.push_back(ttft);
        double dec_s = std::chrono::duration<double>(st.t_last - st.t_first).count();
        double req_tps = 0.0;
        if (st.emitted > 1 && dec_s > 1e-9) {
            req_tps = static_cast<double>(st.emitted - 1) / dec_s;
        } else if (st.emitted >= 1 && out.wall_ms > 1e-6) {
            req_tps = static_cast<double>(st.emitted) / (out.wall_ms / 1000.0);
        }
        sum_tps += req_tps;
    }
    std::sort(ttfts.begin(), ttfts.end());
    out.sum_tps = sum_tps;
    out.per_req_tps = sum_tps / static_cast<double>(concurrency);
    out.wall_tps = (out.wall_ms > 1e-6)
                       ? (static_cast<double>(out.total_emitted) / (out.wall_ms / 1000.0))
                       : 0.0;
    out.mean_ttft_ms = std::accumulate(ttfts.begin(), ttfts.end(), 0.0) / static_cast<double>(ttfts.size());
    out.p50_ttft_ms = ttfts[ttfts.size() / 2];
    out.p95_ttft_ms = ttfts[std::min(ttfts.size() - 1, (ttfts.size() * 95) / 100)];
    return out;
}

// ============================================================================
// Prompts shared with the HTTP benchmarks
// ============================================================================
const char* kStoryPrompt =
    "Write a 300-word story about an engineer who builds a lighthouse on Mars.";

const char* kCodeRenamePrompt = R"(Rename the method `parse_line` to `parse_record` everywhere in this file (definition and all calls).
Output the complete updated file in one ```python code block and nothing else.

```python
import csv
import json
from dataclasses import dataclass, field


@dataclass
class Record:
    name: str
    city: str
    score: float
    tags: list = field(default_factory=list)


class Loader:
    """Reads records from CSV or JSON lines and keeps simple statistics."""

    def __init__(self, path, delimiter=","):
        self.path = path
        self.delimiter = delimiter
        self.records = []
        self.errors = 0

    def parse_line(self, row):
        if len(row) < 3:
            self.errors += 1
            return None
        name, city, score = row[0].strip(), row[1].strip(), row[2].strip()
        try:
            value = float(score)
        except ValueError:
            self.errors += 1
            return None
        tags = [t.strip() for t in row[3:] if t.strip()]
        return Record(name=name, city=city, score=value, tags=tags)

    def load_csv(self):
        with open(self.path, newline="") as f:
            for row in csv.reader(f, delimiter=self.delimiter):
                rec = self.parse_line(row)
                if rec is not None:
                    self.records.append(rec)
        return self.records

    def load_jsonl(self):
        with open(self.path) as f:
            for line in f:
                obj = json.loads(line)
                row = [obj.get("name", ""), obj.get("city", ""), str(obj.get("score", ""))]
                row += obj.get("tags", [])
                rec = self.parse_line(row)
                if rec is not None:
                    self.records.append(rec)
        return self.records

    def by_city(self):
        groups = {}
        for rec in self.records:
            groups.setdefault(rec.city, []).append(rec)
        return groups

    def average(self, city=None):
        values = [r.score for r in self.records if city is None or r.city == city]
        return sum(values) / len(values) if values else 0.0

    def top(self, n=3):
        return sorted(self.records, key=lambda r: r.score, reverse=True)[:n]


if __name__ == "__main__":
    loader = Loader("people.csv")
    loader.load_csv()
    print(len(loader.records), "records,", loader.errors, "errors")
    for city, recs in loader.by_city().items():
        print(city, round(loader.average(city), 2), [r.name for r in recs])
    print("top:", [r.name for r in loader.top()])
```)";

const char* kStructRefactorBase = R"(```cpp
struct ClusterPoolConfig {
    uint32_t max_active_slots = 32;
    uint32_t kv_page_tokens = 16;
    uint32_t kv_pool_capacity = 524288;
    uint32_t radix_checkpoint_limit = 128;
    bool enable_dflash2_tree = true;
    bool enable_skeleton_sam = true;
    bool enable_copy_drafter = true;

    uint64_t total_kv_bytes(uint32_t bytes_per_tok) const noexcept {
        return static_cast<uint64_t>(kv_pool_capacity) * bytes_per_tok;
    }

    bool validate_pool_limits() const noexcept {
        return max_active_slots >= 1 && max_active_slots <= 64 &&
               (kv_pool_capacity % kv_page_tokens) == 0 &&
               radix_checkpoint_limit >= 1;
    }
};
```)";

const std::vector<std::string> kDocQuestions = {
    "Summarize the document above in detail, section by section.",
    "List every command-line option mentioned in the document above and explain what each one does.",
    "What are the main design trade-offs discussed in the document above? Answer at length.",
    "Write a FAQ with twenty questions and answers based on the document above.",
    "Explain the document above to a new engineer joining the team, with examples.",
};

double median_of(std::vector<double> xs) {
    if (xs.empty()) return 0.0;
    std::sort(xs.begin(), xs.end());
    return xs[xs.size() / 2];
}

uint32_t parse_spec_mode(const std::string& s) {
    if (s == "none") return SF_SPEC_NONE;
    if (s == "mtp") return SF_SPEC_MTP;
    if (s == "dflash2") return SF_SPEC_DFLASH2;
    if (s == "dflash2-tree" || s == "tree") return SF_SPEC_DFLASH2_TREE;
    throw std::runtime_error("Unknown --spec-mode: " + s);
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
#if defined(SF_DEFAULT_BACKEND) && SF_DEFAULT_BACKEND == SF_BACKEND_METAL
    std::string lib_path = "@executable_path/../../build/metal-ref/libsuperfast.dylib";
#else
    std::string lib_path = "@executable_path/../build/libsuperfast.dylib";
#endif
    uint8_t backend_mode = SF_BACKEND_AUTO;
    std::string model_path = fs::exists("models/qwen4-unbound-4bit-dflash2.sfpack")
                                 ? "models/qwen4-unbound-4bit-dflash2.sfpack"
                                 : "models/Qwen4-35B-A3B-Unbound-MLX-4bit";
    std::string draft_path = "models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent";
    std::string spec_str = "dflash2-tree";
    std::string golden_path = "tests/golden/golden_4bit_greedy.json";
    std::string docs_path = "tests/golden/qwen4_bench_docs.json";
    std::string only = "all";
    std::string json_out_path;
    std::string conc_csv = "1,2,4,8,16,32,64";
    std::string prefill_csv = "7500,29300,61300";
    uint32_t max_slots = 64;
    uint32_t max_verify_rows = 0;  // Use the active backend's default.
    int32_t decode_tokens = 400;
    float c1_temperature = 0.0f;
    bool enable_sam_copy = true;
    bool enable_radix = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--lib") lib_path = next();
        else if (a == "--backend") {
            const char* value = i + 1 < argc ? argv[++i] : "";
            if (!strcasecmp(value, "auto")) backend_mode = SF_BACKEND_AUTO;
            else if (!strcasecmp(value, "direct")) backend_mode = SF_BACKEND_DIRECT;
            else if (!strcasecmp(value, "metal")) backend_mode = SF_BACKEND_METAL;
            else {
                std::cerr << "Invalid --backend '" << value << "' (expected auto, direct or metal)\n";
                return 2;
            }
        }
        else if (a == "--model" || a == "-m") model_path = next();
        else if (a == "--draft-model" || a == "--drafter") draft_path = next();
        else if (a == "--no-drafter") draft_path.clear();
        else if (a == "--spec-mode") spec_str = next();
        else if (a == "--golden") golden_path = next();
        else if (a == "--docs") docs_path = next();
        else if (a == "--only") only = next();
        else if (a == "--json-out") json_out_path = next();
        else if (a == "--concurrency") conc_csv = next();
        else if (a == "--prefill-sizes") prefill_csv = next();
        else if (a == "--max-slots") max_slots = static_cast<uint32_t>(std::stoul(next()));
        else if (a == "--max-verify-rows") max_verify_rows = static_cast<uint32_t>(std::stoul(next()));
        else if (a == "--decode-tokens") decode_tokens = std::stoi(next());
        else if (a == "--temperature") c1_temperature = std::stof(next());
        else if (a == "--no-sam-copy") enable_sam_copy = false;
        else if (a == "--no-radix-cache") enable_radix = false;
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: sf-bench [--backend auto|direct|metal] [--lib PATH] [--model PATH] "
                         "[--draft-model PATH] [--spec-mode dflash2-tree|dflash2|mtp|none] "
                         "[--only all|golden|c1|batch|prefill|radix] [--json-out FILE]\n";
            return 0;
        } else {
            std::cerr << "Unknown option: " << a << "\n";
            return 2;
        }
    }

    try {
        uint32_t spec_mode = parse_spec_mode(spec_str);
        const bool is_combined_sfpack =
            model_path.size() >= 15 &&
            model_path.find("dflash2") != std::string::npos &&
            model_path.substr(model_path.size() - 7) == ".sfpack";
        if (is_combined_sfpack || spec_mode == SF_SPEC_NONE || spec_mode == SF_SPEC_MTP ||
            (!draft_path.empty() && !fs::exists(draft_path))) {
            if (is_combined_sfpack || spec_mode == SF_SPEC_NONE || spec_mode == SF_SPEC_MTP) {
                draft_path.clear();
            }
        }

        SfApi api;
        api.load(lib_path);

        sf_init_cfg_t cfg{};
        cfg.abi_version = SF_ABI_VERSION;
        cfg.backend_mode = backend_mode;
        cfg.max_slots = max_slots;
        cfg.max_model_len = 131072;
        cfg.kv_pool_tokens = 524288;
        cfg.max_radix_checkpoints = 128;
        cfg.spec_mode = spec_mode;
        cfg.max_verify_rows_c1 = max_verify_rows;
        cfg.prefill_chunk_size = 0;  // Use the same device default as the HTTP server.
        cfg.model_path = model_path.c_str();
        cfg.draft_model_path = draft_path.empty() ? nullptr : draft_path.c_str();
        cfg.tokenizer_path = nullptr;
        cfg.binary_archive_path = nullptr;
        cfg.enable_radix_cache = enable_radix ? 1 : 0;
        cfg.enable_sam_and_copy = enable_sam_copy ? 1 : 0;
        cfg.quantize_drafter_q4 = 1;
        cfg.gdn_state_bf16_ckpt = 1;

        const auto t_init0 = Clock::now();
        sf_engine_t* engine = nullptr;
        sf_status_t init_rc = api.create(&cfg, &engine);
        if (init_rc != SF_OK || !engine) {
            std::cerr << "[sf-direct-bench] sf_engine_create failed: " << init_rc << "\n";
            return 1;
        }
        const double init_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_init0).count();

        sf_engine_info_t info{};
        if (api.info(engine, &info) != SF_OK) {
            api.destroy(engine);
            throw std::runtime_error("sf_engine_info failed");
        }
        const char* backend = (info.capabilities & SF_CAP_DIRECT_M5) ? "direct" : "metal";
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "============================================================================\n"
                  << " superfast C-ABI GPU Benchmark (`sf-bench`)\n"
                  << "   engine     : " << info.engine_name << " (ABI v" << info.abi_version << ")\n"
                  << "   backend    : " << backend << "\n"
                  << "   model      : " << info.model_name << " ("
                  << (static_cast<double>(info.model_bytes_mapped) / (1024.0 * 1024.0 * 1024.0))
                  << " GiB mapped, draft "
                  << (static_cast<double>(info.draft_bytes_mapped) / (1024.0 * 1024.0 * 1024.0))
                  << " GiB)\n"
                  << "   spec_mode  : " << spec_str << " (active=" << info.active_spec_mode
                  << ", max_slots=" << info.max_slots << ", load=" << init_ms << " ms)\n"
                  << "============================================================================\n";

        // Warmup 4 tokens
        {
            auto warm_toks = encode_user_prompt(api, engine, "Hi", 0);
            (void)run_single_direct(api, engine, warm_toks, 4, 0.0f, SF_REQ_FLAG_NO_PREFIX_CACHE);
            api.reset_cache(engine);
        }

        std::ostringstream json_report;
        json_report << "{\n"
                    << "  \"engine\": " << json_escape(info.engine_name) << ",\n"
                    << "  \"backend\": " << json_escape(backend) << ",\n"
                    << "  \"model\": " << json_escape(info.model_name) << ",\n"
                    << "  \"spec_mode\": " << json_escape(spec_str) << ",\n"
                    << "  \"load_ms\": " << init_ms;

        int golden_exact_tokens = 0;
        int golden_exact_text = 0;
        int golden_total = 0;

        // --------------------------------------------------------------------
        // 1. 8/8 Deterministic Greedy Golden Verification
        // --------------------------------------------------------------------
        if ((only == "all" || only == "golden") && fs::exists(golden_path)) {
            std::cout << "\n[1/5] Verifying 8/8 Greedy Golden Cases (" << golden_path << ")...\n";
            JsonVal gdoc = JsonParser(read_file_str(golden_path)).parse();
            const JsonVal* cases = gdoc.get("cases");
            if (cases && cases->kind == JsonVal::kArr) {
                json_report << ",\n  \"golden\": {\n    \"cases\": [\n";
                for (size_t idx = 0; idx < cases->arr.size(); ++idx) {
                    const auto& c = cases->arr[idx];
                    std::string cid = c.get("id") ? c.get("id")->str_or() : ("case_" + std::to_string(idx));
                    std::string uprompt = c.get("user_prompt") ? c.get("user_prompt")->str_or() : "";
                    int32_t max_toks = static_cast<int32_t>(c.get("max_tokens") ? c.get("max_tokens")->int_or(64) : 64);
                    std::string exp_text = c.get("output_text") ? c.get("output_text")->str_or() : "";

                    std::vector<int32_t> exp_prompt_ids;
                    if (const auto* pids = c.get("prompt_token_ids"); pids && pids->kind == JsonVal::kArr) {
                        for (const auto& x : pids->arr) exp_prompt_ids.push_back(static_cast<int32_t>(x.int_or()));
                    }
                    std::vector<int32_t> exp_out_ids;
                    if (const auto* oids = c.get("output_token_ids"); oids && oids->kind == JsonVal::kArr) {
                        for (const auto& x : oids->arr) exp_out_ids.push_back(static_cast<int32_t>(x.int_or()));
                    }

                    auto prompt_ids = encode_user_prompt(api, engine, uprompt, 0);
                    bool prompt_match = (!exp_prompt_ids.empty() && prompt_ids == exp_prompt_ids);
                    auto r = run_single_direct(
                        api, engine, prompt_ids, max_toks, 0.0f, SF_REQ_FLAG_NO_PREFIX_CACHE);
                    std::string got_text = detokenize_ids(api, engine, r.token_ids);

                    bool tok_match = (!exp_out_ids.empty() && r.token_ids == exp_out_ids);
                    bool txt_match = (got_text == exp_text);
                    size_t common_prefix = 0;
                    const size_t min_len = std::min(r.token_ids.size(), exp_out_ids.size());
                    while (common_prefix < min_len && r.token_ids[common_prefix] == exp_out_ids[common_prefix]) {
                        ++common_prefix;
                    }
                    bool non_empty_valid = !got_text.empty() && got_text.find("<think>") == std::string::npos;
                    if (tok_match) ++golden_exact_tokens;
                    if (txt_match) ++golden_exact_text;
                    ++golden_total;

                    std::cout << "  [" << (txt_match ? "EXACT" : (non_empty_valid ? "VALID" : "FAIL ")) << "] "
                              << std::left << std::setw(24) << cid
                              << std::right << " | prompt=" << (prompt_match ? "exact" : "diff")
                              << " | prefix=" << std::setw(3) << common_prefix << "/" << std::setw(3) << exp_out_ids.size()
                              << " | ttft=" << std::setw(6) << r.ttft_ms << " ms"
                              << " | " << std::setw(7) << r.decode_tps << " tok/s\n";

                    if (idx > 0) json_report << ",\n";
                    json_report << "      {\"id\": " << json_escape(cid)
                                << ", \"prompt_exact\": " << (prompt_match ? "true" : "false")
                                << ", \"tokens_exact\": " << (tok_match ? "true" : "false")
                                << ", \"text_exact\": " << (txt_match ? "true" : "false")
                                << ", \"common_prefix_tokens\": " << common_prefix
                                << ", \"expected_tokens\": " << exp_out_ids.size()
                                << ", \"ttft_ms\": " << r.ttft_ms
                                << ", \"decode_tps\": " << r.decode_tps << "}";
                }
                std::cout << "  => Greedy Exact Match: " << golden_exact_text << "/" << golden_total
                          << " text (" << golden_exact_tokens << "/" << golden_total << " token IDs)\n";
                json_report << "\n    ],\n"
                            << "    \"exact_text_matches\": " << golden_exact_text << ",\n"
                            << "    \"exact_token_matches\": " << golden_exact_tokens << ",\n"
                            << "    \"total\": " << golden_total << "\n  }";
            }
        }

        // --------------------------------------------------------------------
        // 2. C1 Direct GPU Speed (Prose, Code Rename, Structured Copy Refactor)
        // --------------------------------------------------------------------
        if (only == "all" || only == "c1") {
            std::cout << "\n[2/5] C1 Single-Stream Direct GPU Speed (temperature=" << c1_temperature << ")...\n";
            auto story_toks = encode_user_prompt(api, engine, kStoryPrompt, 0);
            std::vector<double> story_tps, story_ttft;
            SingleRunResult last_story{};
            for (int r = 0; r < 3; ++r) {
                last_story = run_single_direct(
                    api, engine, story_toks, 256, c1_temperature,
                    SF_REQ_FLAG_IGNORE_EOS | SF_REQ_FLAG_NO_PREFIX_CACHE);
                story_tps.push_back(last_story.decode_tps);
                story_ttft.push_back(last_story.ttft_ms);
            }
            double story_med = median_of(story_tps);
            double story_ttft_med = median_of(story_ttft);
            double story_tok_per_step = last_story.steps ? (double(last_story.emitted_tokens) / last_story.steps) : 0.0;
            std::cout << "  C1 Prose (Mars 256 tok)       : median " << std::setw(7) << story_med
                      << " tok/s | TTFT " << std::setw(6) << story_ttft_med << " ms | "
                      << story_tok_per_step << " tok/step [dflash=" << last_story.dflash_accepted
                      << ", sam=" << last_story.sam_accepted << ", copy=" << last_story.copy_accepted << "]\n";

            auto code_toks = encode_user_prompt(api, engine, kCodeRenamePrompt, 0);
            std::vector<double> code_tps, code_ttft;
            SingleRunResult last_code{};
            for (int r = 0; r < 2; ++r) {
                last_code = run_single_direct(
                    api, engine, code_toks, 900, c1_temperature, SF_REQ_FLAG_NO_PREFIX_CACHE);
                code_tps.push_back(last_code.decode_tps);
                code_ttft.push_back(last_code.ttft_ms);
            }
            double code_med = median_of(code_tps);
            double code_ttft_med = median_of(code_ttft);
            double code_tok_per_step = last_code.steps ? (double(last_code.emitted_tokens) / last_code.steps) : 0.0;
            std::cout << "  C1 Code Rename (parse_record) : median " << std::setw(7) << code_med
                      << " tok/s | TTFT " << std::setw(6) << code_ttft_med << " ms | "
                      << code_tok_per_step << " tok/step [dflash=" << last_code.dflash_accepted
                      << ", sam=" << last_code.sam_accepted << ", copy=" << last_code.copy_accepted << "]\n";

            std::string refactor_prompt =
                std::string("Rename `max_active_slots` to `max_concurrent_slots` and `kv_pool_capacity` to "
                            "`paged_kv_capacity` everywhere in this C++20 struct. Output only the updated ```cpp block.\n\n") +
                kStructRefactorBase;
            auto ref_toks = encode_user_prompt(api, engine, refactor_prompt, 0);
            auto ref_no_hint = run_single_direct(
                api, engine, ref_toks, 256, 0.0f, SF_REQ_FLAG_NO_PREFIX_CACHE);
            auto hint_toks = tokenize_raw(api, engine, kStructRefactorBase);
            auto ref_hint = run_single_direct(
                api, engine, ref_toks, 256, 0.0f, SF_REQ_FLAG_NO_PREFIX_CACHE, hint_toks);
            std::cout << "  C1 Structured Refactor        : " << std::setw(7) << ref_no_hint.decode_tps
                      << " tok/s (unhinted) | " << std::setw(7) << ref_hint.decode_tps
                      << " tok/s (with Predicted-Output hint)\n";

            json_report << ",\n  \"c1\": {\n"
                        << "    \"prose_median_tps\": " << story_med << ",\n"
                        << "    \"prose_ttft_ms\": " << story_ttft_med << ",\n"
                        << "    \"prose_tok_per_step\": " << story_tok_per_step << ",\n"
                        << "    \"prose_last_dflash_accepted\": " << last_story.dflash_accepted << ",\n"
                        << "    \"prose_last_sam_accepted\": " << last_story.sam_accepted << ",\n"
                        << "    \"prose_last_copy_accepted\": " << last_story.copy_accepted << ",\n"
                        << "    \"code_median_tps\": " << code_med << ",\n"
                        << "    \"code_ttft_ms\": " << code_ttft_med << ",\n"
                        << "    \"code_tok_per_step\": " << code_tok_per_step << ",\n"
                        << "    \"code_last_dflash_accepted\": " << last_code.dflash_accepted << ",\n"
                        << "    \"code_last_sam_accepted\": " << last_code.sam_accepted << ",\n"
                        << "    \"code_last_copy_accepted\": " << last_code.copy_accepted << ",\n"
                        << "    \"refactor_tps\": " << ref_no_hint.decode_tps << ",\n"
                        << "    \"refactor_predicted_output_tps\": " << ref_hint.decode_tps << "\n  }";
        }

        // --------------------------------------------------------------------
        // 3. Multi-Stream Continuous Batching (C = 1, 2, 4, 8, 16, 32, 64)
        // --------------------------------------------------------------------
        if (only == "all" || only == "batch") {
            auto levels = parse_csv_ints(conc_csv);
            std::cout << "\n[3/5] Multi-Stream Continuous Batching (" << decode_tokens << " tok/stream)...\n";
            json_report << ",\n  \"batch\": {\n";
            bool first_b = true;
            for (int c : levels) {
                if (c < 1) continue;
                api.reset_cache(engine);
                auto b = run_batch_direct(api, engine, c, decode_tokens, c1_temperature);
                std::cout << "  C=" << std::left << std::setw(3) << c << std::right
                          << " | per-stream " << std::setw(7) << b.per_req_tps << " tok/s"
                          << " | sum " << std::setw(8) << b.sum_tps << " tok/s"
                          << " | wall " << std::setw(8) << b.wall_tps << " tok/s"
                          << " | p50 TTFT " << std::setw(7) << b.p50_ttft_ms << " ms\n";
                if (!first_b) json_report << ",\n";
                first_b = false;
                json_report << "    \"" << c << "\": {\"per_req_tps\": " << b.per_req_tps
                            << ", \"sum_tps\": " << b.sum_tps
                            << ", \"wall_tps\": " << b.wall_tps
                            << ", \"mean_ttft_ms\": " << b.mean_ttft_ms
                            << ", \"p50_ttft_ms\": " << b.p50_ttft_ms
                            << ", \"p95_ttft_ms\": " << b.p95_ttft_ms << "}";
            }
            json_report << "\n  }";
        }

        // Load pre-cut corpus docs for Phase 4 & 5
        JsonVal docs_root;
        bool has_docs = fs::exists(docs_path);
        if (has_docs && (only == "all" || only == "prefill" || only == "radix")) {
            docs_root = JsonParser(read_file_str(docs_path)).parse();
        }
        const JsonVal* docs_obj = docs_root.get("docs");

        // --------------------------------------------------------------------
        // 4. Cold Long-Context Prefill (7.5k, 29.3k, 61.3k)
        // --------------------------------------------------------------------
        if ((only == "all" || only == "prefill") && docs_obj) {
            auto sizes = parse_csv_ints(prefill_csv);
            std::cout << "\n[4/5] Cold Long-Context Prefill (" << docs_path << ")...\n";
            json_report << ",\n  \"cold_prefill\": {\n";
            size_t offset = 0;
            bool first_p = true;
            for (int sz : sizes) {
                std::string key = std::to_string(sz) + "@" + std::to_string(offset);
                offset += static_cast<size_t>(sz) * 4;
                const JsonVal* dval = docs_obj->get(key);
                if (!dval) continue;
                std::string full_prompt =
                    "[document ctx" + std::to_string(sz) + " directcold]\n" +
                    dval->str_or() + "\n\n" + kDocQuestions[0];

                api.reset_cache(engine);
                auto p_toks = encode_user_prompt(api, engine, full_prompt, 0);
                auto r = run_single_direct(
                    api, engine, p_toks, 64, 0.0f, SF_REQ_FLAG_NO_PREFIX_CACHE);
                std::cout << "  ~" << std::setw(6) << r.prompt_tokens << " tok"
                          << " | prefill " << std::setw(8) << r.ttft_ms << " ms"
                          << " (" << std::setw(8) << r.prefill_tps << " tok/s)"
                          << " | post-read decode " << std::setw(7) << r.decode_tps << " tok/s\n";

                if (!first_p) json_report << ",\n";
                first_p = false;
                json_report << "    \"" << sz << "\": {\"prompt_tokens\": " << r.prompt_tokens
                            << ", \"prefill_ms\": " << r.ttft_ms
                            << ", \"prefill_tps\": " << r.prefill_tps
                            << ", \"post_decode_tps\": " << r.decode_tps << "}";
            }
            json_report << "\n  }";
        }

        // --------------------------------------------------------------------
        // 5. Radix Cached Multi-Turn TTFT (5-Turn ~29.3k Replay)
        // --------------------------------------------------------------------
        if ((only == "all" || only == "radix") && docs_obj) {
            const JsonVal* doc29k = docs_obj->get("29300@400000");
            if (!doc29k) doc29k = docs_obj->get("29300@30000");
            if (doc29k) {
                std::cout << "\n[5/5] Radix Prefix-Cache 5-Turn ~29.3k Multi-Turn TTFT...\n";
                api.reset_cache(engine);
                std::string doc = "[document cache29300 radixbench]\n" + doc29k->str_or();

                struct TurnSpec {
                    std::string label;
                    std::vector<std::pair<std::string, std::string>> messages;
                    int32_t max_toks;
                    double omlx_ttft_ms;
                };

                std::string q_turn1 = doc + "\n\n" + kDocQuestions[2];
                auto p1 = encode_user_prompt(api, engine, q_turn1, 0);
                auto r1 = run_single_direct(api, engine, p1, 64, 0.0f, 0);
                std::string ans1 = detokenize_ids(api, engine, r1.token_ids);
                if (ans1.empty()) ans1 = "OK.";

                std::vector<TurnSpec> turns = {
                    {"turn2_identical_reask", {{"user", q_turn1}}, 32, 515.0},
                    {"turn3_new_question_1", {{"user", doc + "\n\n" + kDocQuestions[3]}}, 32, 633.0},
                    {"turn4_new_question_2", {{"user", doc + "\n\n" + kDocQuestions[4]}}, 32, 423.0},
                    {"turn5_followup_dialog",
                     {{"user", q_turn1},
                      {"assistant", ans1},
                      {"user", "Thanks. Now give three concrete examples."}},
                     32,
                     405.0},
                };

                std::cout << "  turn1_cold_prefill    : TTFT " << std::setw(8) << r1.ttft_ms
                          << " ms | prompt " << r1.prompt_tokens << " | cached " << std::setw(5)
                          << r1.cached_tokens << " | eff " << std::setw(9) << r1.prefill_tps
                          << " tok/s (oMLX: 10326.00 ms)\n";

                json_report << ",\n  \"radix_cache_29k\": {\n"
                            << "    \"turn1_cold_prefill\": {\"ttft_ms\": " << r1.ttft_ms
                            << ", \"prompt_tokens\": " << r1.prompt_tokens
                            << ", \"cached_tokens\": " << r1.cached_tokens
                            << ", \"effective_prompt_tps\": " << r1.prefill_tps
                            << ", \"decode_tps\": " << r1.decode_tps << "}";

                for (const auto& ts : turns) {
                    auto ptoks = encode_messages(api, engine, ts.messages, 0);
                    auto r = run_single_direct(api, engine, ptoks, ts.max_toks, 0.0f, 0);
                    double vs_omlx = (r.ttft_ms > 1e-6) ? (ts.omlx_ttft_ms / r.ttft_ms) : 0.0;
                    std::cout << "  " << std::left << std::setw(22) << ts.label << std::right
                              << ": TTFT " << std::setw(8) << r.ttft_ms
                              << " ms | prompt " << r.prompt_tokens << " | cached " << std::setw(5)
                              << r.cached_tokens << " | eff " << std::setw(9) << r.prefill_tps
                              << " tok/s (" << vs_omlx << "x faster TTFT vs oMLX " << ts.omlx_ttft_ms << " ms)\n";

                    json_report << ",\n    " << json_escape(ts.label) << ": {\"ttft_ms\": " << r.ttft_ms
                                << ", \"prompt_tokens\": " << r.prompt_tokens
                                << ", \"cached_tokens\": " << r.cached_tokens
                                << ", \"effective_prompt_tps\": " << r.prefill_tps
                                << ", \"decode_tps\": " << r.decode_tps
                                << ", \"speedup_vs_omlx_ttft\": " << vs_omlx << "}";
                }
                json_report << "\n  }";
            }
        }

        sf_metrics_t final_m{};
        api.metrics(engine, &final_m);
        json_report << ",\n  \"engine_metrics\": {\n"
                    << "    \"steps_total\": " << final_m.steps_total << ",\n"
                    << "    \"prefill_tokens_total\": " << final_m.prefill_tokens_total << ",\n"
                    << "    \"cached_prefix_tokens_total\": " << final_m.cached_prefix_tokens_total << ",\n"
                    << "    \"emitted_tokens_total\": " << final_m.emitted_tokens_total << ",\n"
                    << "    \"draft_proposed_total\": " << final_m.draft_proposed_total << ",\n"
                    << "    \"draft_accepted_total\": " << final_m.draft_accepted_total << ",\n"
                    << "    \"dflash_accepted_total\": " << final_m.dflash_accepted_total << ",\n"
                    << "    \"sam_accepted_total\": " << final_m.sam_accepted_total << ",\n"
                    << "    \"copy_accepted_total\": " << final_m.copy_accepted_total << ",\n"
                    << "    \"radix_cache_hits\": " << final_m.radix_cache_hits << ",\n"
                    << "    \"radix_cache_misses\": " << final_m.radix_cache_misses << ",\n"
                    << "    \"total_prefill_gpu_ms\": " << final_m.total_prefill_gpu_ms << ",\n"
                    << "    \"total_decode_gpu_ms\": " << final_m.total_decode_gpu_ms << ",\n"
                    << "    \"total_draft_gpu_ms\": " << final_m.total_draft_gpu_ms << "\n  }\n}\n";

        if (!json_out_path.empty()) {
            fs::path outp(json_out_path);
            if (outp.has_parent_path()) fs::create_directories(outp.parent_path());
            std::ofstream ofs(json_out_path);
            ofs << json_report.str();
            std::cout << "\n[sf-direct-bench] Wrote JSON results to " << json_out_path << "\n";
        }

        api.destroy(engine);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[sf-direct-bench] ERROR: " << ex.what() << "\n";
        return 1;
    }
}
