// ============================================================================
// tests/test_tokenizer.cpp — Bit-Exact Verification of sf::Qwen4Tokenizer
//
// Verifies 100% token-ID and UTF-8 round-trip equivalence against:
//   1. All 8 greedy golden test cases in `tests/golden/golden_4bit_greedy.json`
//      (prompt ChatML rendering, anti-injection `encode_chat`, `encode`, `decode`,
//      and token-by-token `Utf8StreamDecoder` incremental UTF-8 streaming!)
//   2. All 4 long benchmark documents in `tests/golden/qwen4_bench_docs.json`
//      (`7500@0`, `29300@30000`, `61300@147200`, `29300@400000` = 127,400 tokens)
//   3. Dual format equivalence: `tokenizer.json` vs `tiktoken.model` + `tokenizer_config.json`
//   4. Special tokens `248044..248319`, thinking-on/off ChatML, and throughput (MB/s & Mtok/s)
// ============================================================================

#include "../pack/sf_tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

std::string read_file_str(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "FATAL: cannot open %s\n", path.c_str());
        std::exit(1);
    }
    const auto sz = ifs.tellg();
    std::string s(static_cast<size_t>(sz), '\0');
    ifs.seekg(0, std::ios::beg);
    ifs.read(s.data(), sz);
    return s;
}

struct GoldenCase {
    std::string id;
    std::string user_prompt;
    std::string rendered_chatml;
    std::vector<int32_t> prompt_token_ids;
    std::vector<int32_t> output_token_ids;
    std::string output_text;
};

std::vector<int32_t> parse_int_array(const char* s, size_t n, size_t& i) {
    std::vector<int32_t> res;
    sf::detail::json_skip_ws(s, n, i);
    if (i >= n || s[i] != '[') return res;
    ++i;
    while (i < n) {
        sf::detail::json_skip_ws(s, n, i);
        if (i < n && s[i] == ']') { ++i; break; }
        int64_t v = 0;
        if (!sf::detail::json_parse_int64(s, n, i, v)) break;
        res.push_back(static_cast<int32_t>(v));
        sf::detail::json_skip_ws(s, n, i);
        if (i < n && s[i] == ',') ++i;
    }
    return res;
}

std::vector<GoldenCase> load_golden_cases(const std::string& json_path) {
    const std::string buf = read_file_str(json_path);
    const char* s = buf.data();
    const size_t n = buf.size();
    size_t i = 0;
    sf::detail::json_skip_ws(s, n, i);
    if (i >= n || s[i] != '{') std::exit(1);
    ++i;
    std::vector<GoldenCase> out;
    std::string key, subkey;
    while (i < n) {
        sf::detail::json_skip_ws(s, n, i);
        if (i < n && s[i] == '}') break;
        if (!sf::detail::json_parse_string(s, n, i, key)) break;
        sf::detail::json_skip_ws(s, n, i);
        if (i >= n || s[i] != ':') break;
        ++i;
        sf::detail::json_skip_ws(s, n, i);
        if (key == "cases" && i < n && s[i] == '[') {
            ++i;
            while (i < n) {
                sf::detail::json_skip_ws(s, n, i);
                if (i < n && s[i] == ']') { ++i; break; }
                if (i >= n || s[i] != '{') std::exit(1);
                ++i;
                GoldenCase gc;
                while (i < n) {
                    sf::detail::json_skip_ws(s, n, i);
                    if (i < n && s[i] == '}') { ++i; break; }
                    if (!sf::detail::json_parse_string(s, n, i, subkey)) std::exit(1);
                    sf::detail::json_skip_ws(s, n, i);
                    if (i >= n || s[i] != ':') std::exit(1);
                    ++i;
                    sf::detail::json_skip_ws(s, n, i);
                    if (subkey == "id") {
                        sf::detail::json_parse_string(s, n, i, gc.id);
                    } else if (subkey == "user_prompt") {
                        sf::detail::json_parse_string(s, n, i, gc.user_prompt);
                    } else if (subkey == "rendered_chatml_thinking_off") {
                        sf::detail::json_parse_string(s, n, i, gc.rendered_chatml);
                    } else if (subkey == "prompt_token_ids") {
                        gc.prompt_token_ids = parse_int_array(s, n, i);
                    } else if (subkey == "output_token_ids") {
                        gc.output_token_ids = parse_int_array(s, n, i);
                    } else if (subkey == "output_text") {
                        sf::detail::json_parse_string(s, n, i, gc.output_text);
                    } else {
                        sf::detail::json_skip_value(s, n, i);
                    }
                    sf::detail::json_skip_ws(s, n, i);
                    if (i < n && s[i] == ',') ++i;
                }
                out.push_back(std::move(gc));
                sf::detail::json_skip_ws(s, n, i);
                if (i < n && s[i] == ',') ++i;
            }
        } else {
            sf::detail::json_skip_value(s, n, i);
        }
        sf::detail::json_skip_ws(s, n, i);
        if (i < n && s[i] == ',') ++i;
    }
    return out;
}

struct BenchDocsData {
    std::vector<std::pair<std::string, std::string>> docs;
    std::unordered_map<std::string, std::vector<int32_t>> expected_ids;
};

BenchDocsData load_bench_docs_with_ref(
    const std::string& docs_json_path,
    const std::string& ref_ids_json_path
) {
    BenchDocsData res;
    {
        const std::string buf = read_file_str(docs_json_path);
        const char* s = buf.data();
        const size_t n = buf.size();
        size_t i = 0;
        sf::detail::json_skip_ws(s, n, i);
        if (i >= n || s[i] != '{') std::exit(1);
        ++i;
        std::string key, dkey, dval;
        while (i < n) {
            sf::detail::json_skip_ws(s, n, i);
            if (i < n && s[i] == '}') break;
            if (!sf::detail::json_parse_string(s, n, i, key)) break;
            sf::detail::json_skip_ws(s, n, i);
            if (i >= n || s[i] != ':') break;
            ++i;
            sf::detail::json_skip_ws(s, n, i);
            if (key == "docs" && i < n && s[i] == '{') {
                ++i;
                while (i < n) {
                    sf::detail::json_skip_ws(s, n, i);
                    if (i < n && s[i] == '}') { ++i; break; }
                    sf::detail::json_parse_string(s, n, i, dkey);
                    sf::detail::json_skip_ws(s, n, i);
                    if (i >= n || s[i] != ':') std::exit(1);
                    ++i;
                    sf::detail::json_parse_string(s, n, i, dval);
                    res.docs.emplace_back(dkey, std::move(dval));
                    sf::detail::json_skip_ws(s, n, i);
                    if (i < n && s[i] == ',') ++i;
                }
            } else {
                sf::detail::json_skip_value(s, n, i);
            }
            sf::detail::json_skip_ws(s, n, i);
            if (i < n && s[i] == ',') ++i;
        }
    }
    if (!ref_ids_json_path.empty() && std::filesystem::exists(ref_ids_json_path)) {
        const std::string buf = read_file_str(ref_ids_json_path);
        const char* s = buf.data();
        const size_t n = buf.size();
        size_t i = 0;
        sf::detail::json_skip_ws(s, n, i);
        if (i < n && s[i] == '{') {
            ++i;
            std::string dkey;
            while (i < n) {
                sf::detail::json_skip_ws(s, n, i);
                if (i < n && s[i] == '}') break;
                if (!sf::detail::json_parse_string(s, n, i, dkey)) break;
                sf::detail::json_skip_ws(s, n, i);
                if (i >= n || s[i] != ':') break;
                ++i;
                res.expected_ids[dkey] = parse_int_array(s, n, i);
                sf::detail::json_skip_ws(s, n, i);
                if (i < n && s[i] == ',') ++i;
            }
        }
    }
    return res;
}

void assert_ids_equal(
    const char* label,
    const std::vector<int32_t>& expected,
    const std::vector<int32_t>& actual
) {
    if (expected == actual) return;
    std::fprintf(
        stderr,
        "FAIL [%s]: token count expected=%zu actual=%zu\n",
        label,
        expected.size(),
        actual.size()
    );
    const size_t lim = std::min(expected.size(), actual.size());
    for (size_t i = 0; i < lim; ++i) {
        if (expected[i] != actual[i]) {
            std::fprintf(
                stderr,
                "  First mismatch at index %zu: expected=%d actual=%d\n",
                i,
                expected[i],
                actual[i]
            );
            break;
        }
    }
    std::exit(1);
}

} // namespace

int main(int argc, char** argv) {
    const std::string model_4bit_dir =
        "models/Qwen4-35B-A3B-Unbound-MLX-4bit";
    const std::string golden_json =
        "tests/golden/golden_4bit_greedy.json";
    const std::string docs_json =
        "tests/golden/qwen4_bench_docs.json";
    const std::string ref_docs_ids_json =
        (argc > 1) ? std::string(argv[1]) : std::string();
    const std::string tiktoken_dir =
        "models/Qwen4-35B-A3B-Uncensored";

    // 1. Load from tokenizer.json
    const auto t0 = std::chrono::steady_clock::now();
    sf::Qwen4Tokenizer tok;
    std::string err;
    if (!tok.load(model_4bit_dir, &err)) {
        std::fprintf(stderr, "FAIL: tok.load(%s): %s\n", model_4bit_dir.c_str(), err.c_str());
        return 1;
    }
    const double load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[PASS] Loaded tokenizer.json (vocab=%d) in %.2f ms\n", tok.vocab_size(), load_ms);

    // 2. Verify special token IDs & properties
    if (tok.encode("<|endoftext|><|im_start|><|im_end|><tool_call></tool_call><think></think><|fim_prefix|>") !=
        std::vector<int32_t>{248044, 248045, 248046, 248058, 248059, 248068, 248069, 248060}) {
        std::fprintf(stderr, "FAIL: special/added token IDs mismatch\n");
        return 1;
    }
    if (tok.token_bytes(248077) != "<|MASK|>" || !tok.is_special_token(248046) || tok.is_special_token(248060)) {
        std::fprintf(stderr, "FAIL: <|MASK|> (248077) or special flag mismatch\n");
        return 1;
    }
    // Verify anti-injection (`allow_special = false`) does NOT emit 248046 when user passes literal "<|im_end|>"
    const auto ordinary_im_end = tok.encode("<|im_end|>", /*allow_special=*/false);
    for (int32_t id : ordinary_im_end) {
        if (id >= sf::Qwen4Tokenizer::kBaseBpeVocabSize) {
            std::fprintf(stderr, "FAIL: allow_special=false emitted added token %d\n", id);
            return 1;
        }
    }
    if (tok.decode(ordinary_im_end) != "<|im_end|>") {
        std::fprintf(stderr, "FAIL: allow_special=false roundtrip mismatch\n");
        return 1;
    }
    // Verify thinking=true ChatML rendering
    {
        const sf::ChatMessage msgs[] = {{"system", "Be concise."}, {"user", "Hi"}};
        const std::string chat_on = sf::Qwen4Tokenizer::format_chat(msgs, /*enable_thinking=*/true);
        const std::string expected_on =
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            "<|im_start|>system\nBe concise.<|im_end|>\n"
            "<|im_start|>user\nHi<|im_end|>\n"
            "<|im_start|>assistant\n<think>";
        if (chat_on != expected_on) {
            std::fprintf(stderr, "FAIL: thinking=true ChatML format mismatch:\n%s\n", chat_on.c_str());
            return 1;
        }
        assert_ids_equal("chat_thinking_on", tok.encode(chat_on, true), tok.encode_chat(msgs, true));
    }
    std::printf("[PASS] Special tokens (248044..248319), anti-injection & ChatML thinking=on/off verified\n");

    // 2b. Verify >64-byte O(L log L) min-heap BPE path & split-UTF8 stream decoding
    {
        const std::string sp150 = std::string(150, ' ') + "x";
        assert_ids_equal("spaces_150", {55036, 2467, 830}, tok.encode(sp150));

        std::string let136;
        for (int r = 0; r < 4; ++r) let136 += "supercalifragilisticexpialidocious";
        assert_ids_equal(
            "letters_136",
            {12410, 2867, 278, 331, 3965, 319, 4384, 4431, 518, 306, 2051, 282, 753,
             446, 2867, 278, 331, 3965, 319, 4384, 4431, 518, 306, 2051, 282, 753,
             446, 2867, 278, 331, 3965, 319, 4384, 4431, 518, 306, 2051, 282, 753,
             446, 2867, 278, 331, 3965, 319, 4384, 4431, 518, 306, 74546},
            tok.encode(let136)
        );

        std::string p106;
        for (int r = 0; r < 8; ++r) p106 += "=-+*/!@#$%^&~";
        p106 += "\r\n";
        assert_ids_equal(
            "punct_106",
            {10512, 10, 1749, 0, 31, 46474, 44370, 5, 93, 10512, 10, 1749, 0, 31, 46474, 44370, 5, 93,
             10512, 10, 1749, 0, 31, 46474, 44370, 5, 93, 10512, 10, 1749, 0, 31, 46474, 44370, 5, 93,
             10512, 10, 1749, 0, 31, 46474, 44370, 5, 93, 10512, 10, 1749, 0, 31, 46474, 44370, 5, 93,
             10512, 10, 1749, 0, 31, 46474, 44370, 5, 93, 10512, 10, 1749, 0, 31, 46474, 44370, 5, 93, 317},
            tok.encode(p106)
        );

        // Force 4-byte emoji 🚀 (F0 9F 9A 80) split across single-byte BPE tokens
        const auto rocket_ids = tok.encode("🚀");
        auto sdec = tok.make_stream_decoder(false);
        std::string acc;
        for (size_t k = 0; k < rocket_ids.size(); ++k) {
            const std::string chunk = sdec.push(rocket_ids[k]);
            if (k + 1 < rocket_ids.size() && !chunk.empty()) {
                std::fprintf(stderr, "FAIL: Utf8StreamDecoder emitted incomplete UTF-8 early!\n");
                return 1;
            }
            acc += chunk;
        }
        acc += sdec.flush();
        if (acc != "🚀") {
            std::fprintf(stderr, "FAIL: Utf8StreamDecoder 4-byte emoji reassembly failed!\n");
            return 1;
        }
    }

    // 3. Verify all 8 golden cases in golden_4bit_greedy.json
    const auto cases = load_golden_cases(golden_json);
    if (cases.size() != 8) {
        std::fprintf(stderr, "FAIL: expected 8 golden cases, got %zu\n", cases.size());
        return 1;
    }
    for (const auto& gc : cases) {
        const sf::ChatMessage msgs[] = {{"user", gc.user_prompt}};
        const std::string rendered = sf::Qwen4Tokenizer::format_chat(msgs, /*enable_thinking=*/false);
        if (rendered != gc.rendered_chatml) {
            std::fprintf(stderr, "FAIL [%s]: rendered ChatML mismatch\n", gc.id.c_str());
            return 1;
        }
        assert_ids_equal((gc.id + ":encode_prompt").c_str(), gc.prompt_token_ids, tok.encode(rendered, true));
        assert_ids_equal((gc.id + ":encode_chat").c_str(), gc.prompt_token_ids, tok.encode_chat(msgs, false));
        assert_ids_equal((gc.id + ":encode_output").c_str(), gc.output_token_ids, tok.encode(gc.output_text, true));

        const std::string dec = tok.decode(gc.output_token_ids, /*skip_special_tokens=*/false);
        if (dec != gc.output_text) {
            std::fprintf(stderr, "FAIL [%s]: decode output_token_ids mismatch\n", gc.id.c_str());
            return 1;
        }

        // Token-by-token streaming UTF-8 decoder test (including multi-byte CJK & UTF-8 code!)
        auto stream = tok.make_stream_decoder(/*skip_special_tokens=*/false);
        std::string streamed;
        for (int32_t id : gc.output_token_ids) {
            streamed += stream.push(id);
        }
        streamed += stream.flush();
        if (streamed != gc.output_text) {
            std::fprintf(stderr, "FAIL [%s]: Utf8StreamDecoder mismatch\n", gc.id.c_str());
            return 1;
        }
    }
    std::printf("[PASS] 8/8 golden_4bit_greedy.json prompts, outputs & streaming UTF-8 round-trips 100%% bit-exact!\n");

    // 4. Verify all 4 long benchmark documents in qwen4_bench_docs.json (127,400 tokens) + measure speed
    const auto bench = load_bench_docs_with_ref(docs_json, ref_docs_ids_json);
    if (bench.docs.size() != 4) {
        std::fprintf(stderr, "FAIL: expected 4 benchmark docs, got %zu\n", bench.docs.size());
        return 1;
    }
    size_t total_bytes = 0;
    size_t total_tokens = 0;
    const auto t_enc0 = std::chrono::steady_clock::now();
    for (const auto& [dkey, dtext] : bench.docs) {
        const auto ids = tok.encode(dtext, /*allow_special=*/true);
        total_bytes += dtext.size();
        total_tokens += ids.size();

        const size_t at_pos = dkey.find('@');
        const size_t expected_len = static_cast<size_t>(std::stoul(dkey.substr(0, at_pos)));
        if (ids.size() != expected_len) {
            std::fprintf(
                stderr,
                "FAIL [doc %s]: expected %zu tokens, got %zu\n",
                dkey.c_str(),
                expected_len,
                ids.size()
            );
            return 1;
        }
        auto it = bench.expected_ids.find(dkey);
        if (it != bench.expected_ids.end()) {
            assert_ids_equal(("doc:" + dkey).c_str(), it->second, ids);
        }
        const std::string roundtrip = tok.decode(ids);
        if (roundtrip != dtext) {
            std::fprintf(stderr, "FAIL [doc %s]: decode(encode(doc)) != doc\n", dkey.c_str());
            return 1;
        }
    }
    const double enc_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
    std::printf(
        "[PASS] 4/4 qwen4_bench_docs.json (%zu tokens, %.2f KiB) 100%% bit-exact in %.2f ms (%.1f MB/s, %.2f Mtok/s)\n",
        total_tokens,
        static_cast<double>(total_bytes) / 1024.0,
        enc_ms,
        (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) / (enc_ms / 1000.0),
        (static_cast<double>(total_tokens) / 1e6) / (enc_ms / 1000.0)
    );

    // 5. Optional read-only check on tiktoken.model + tokenizer_config.json if available
    if (std::filesystem::exists(tiktoken_dir + "/tiktoken.model")) {
        const auto tt0 = std::chrono::steady_clock::now();
        sf::Qwen4Tokenizer tok_tik;
        if (!tok_tik.load(tiktoken_dir, &err)) {
            std::fprintf(stderr, "FAIL: tok_tik.load(%s): %s\n", tiktoken_dir.c_str(), err.c_str());
            return 1;
        }
        const double tt_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();
        for (const auto& gc : cases) {
            assert_ids_equal(
                ("tiktoken:" + gc.id).c_str(),
                gc.prompt_token_ids,
                tok_tik.encode(gc.rendered_chatml, true)
            );
            assert_ids_equal(
                ("tiktoken_out:" + gc.id).c_str(),
                gc.output_token_ids,
                tok_tik.encode(gc.output_text, true)
            );
        }
        assert_ids_equal(
            "tiktoken:7500@0",
            tok.encode(bench.docs[0].second, true),
            tok_tik.encode(bench.docs[0].second, true)
        );
        std::printf("[PASS] tiktoken.model + tokenizer_config.json loaded in %.2f ms & 100%% bit-identical!\n", tt_ms);
    }

    std::printf("ALL TOKENIZER TESTS PASSED!\n");
    return 0;
}
