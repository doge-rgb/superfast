#pragma once
// Shared parser for checked-in token fixtures and C ABI streaming captures.
#include "sf_abi.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace sf::test {

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline std::string read_file(const std::string& path) {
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

inline void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}

inline std::string parse_json_string(const std::string& s, size_t& i) {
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

inline std::vector<int32_t> parse_int_array_after_key(const std::string& obj, const std::string& key) {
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

inline std::string parse_str_after_key(const std::string& obj, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t p = obj.find(pat);
    if (p == std::string::npos) return {};
    p = obj.find(':', p + pat.size());
    if (p == std::string::npos) return {};
    ++p;
    return parse_json_string(obj, p);
}

inline int64_t parse_int_after_key(const std::string& obj, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t p = obj.find(pat);
    if (p == std::string::npos) return 0;
    p = obj.find(':', p + pat.size());
    if (p == std::string::npos) return 0;
    ++p;
    skip_ws(obj, p);
    return std::strtoll(obj.c_str() + p, nullptr, 10);
}

inline std::vector<GoldenCase> load_golden_cases(const std::string& json_path) {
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

inline int capture_token_cb(void* ctx, const sf_step_token_t* tok) {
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

} // namespace sf::test
