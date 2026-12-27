// CPU-only diagnostic after the paired suite. Reads one user prompt on stdin.
// No page-cache flush. Compare first access with immediate replay per chunk.
#include "src/sf_ple_host.h"
#include "pack/sf_tokenizer.hpp"
#include "sf_pack.h"
#include "sf_state.hpp"

#include <fstream>
#include <iostream>
#include <libproc.h>
#include <stdexcept>
#include <unistd.h>

namespace {
std::string manifest(const char* path) {
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    sf::pack::SfPackHeader h;
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (std::memcmp(h.magic, sf::pack::kSfPackMagicV2, 8))
        throw std::runtime_error("expected SFPACK02");
    in.seekg(h.table_offset);
    for (uint32_t i = 0; i < h.num_tensors; ++i) {
        sf::pack::SfTensorDesc d;
        in.read(reinterpret_cast<char*>(&d), sizeof(d));
        if (d.role != sf::pack::SF_ROLE_PLE_SHARD) continue;
        if (!(d.flags & sf::pack::SF_TENSOR_FLAG_EXTERNAL_PLE) || d.data_nbytes > (1u << 20))
            throw std::runtime_error("invalid external PLE descriptor");
        std::string data(d.data_nbytes, '\0');
        in.seekg(d.data_offset);
        in.read(data.data(), data.size());
        return data;
    }
    throw std::runtime_error("missing external PLE manifest");
}

proc_taskinfo sample() {
    proc_taskinfo t{};
    if (proc_pidinfo(getpid(), PROC_PIDTASKINFO, 0, &t, sizeof t) != sizeof t)
        throw std::runtime_error("proc_pidinfo failed");
    return t;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: m5_ple_probe PACK TOKENIZER < prompt.txt");
    std::string error;
    sf::Qwen4Tokenizer tokenizer;
    if (!tokenizer.load(argv[2], &error)) throw std::runtime_error(error);
    const std::string prompt{std::istreambuf_iterator<char>(std::cin), {}};
    if (prompt.empty()) throw std::runtime_error("empty prompt");
    const sf::ChatMessage chat{"user", prompt};
    const auto ids = tokenizer.encode_chat({&chat, 1}, false, true);
    sf::SfPleHost host;
    auto data = manifest(argv[1]);
    if (!host.open(data.data(), data.size(), &error) || !host.active())
        throw std::runtime_error(error);

    constexpr size_t chunk = 4096;
    sf::state::SfPleHistory history;
    std::vector<SfTokenRowMeta> meta(chunk);
    std::vector<uint16_t> outputs[2] = {std::vector<uint16_t>(chunk * sf::kHiddenSize),
                                        std::vector<uint16_t>(chunk * sf::kHiddenSize)};
    std::cout << R"({"tokens":)" << ids.size() << R"(,"chunk":4096,"samples":[)";
    for (size_t i = 0; i < ids.size(); i += chunk) {
        const size_t n = std::min(chunk, ids.size() - i);
        for (size_t j = 0; j < n; ++j) {
            meta[j].tok_prev1 = history.prev1;
            meta[j].tok_prev2 = history.prev2;
            history.push(ids[i + j]);
        }
        if (i) std::cout << ',';
        std::cout << '[';
        for (int pass = 0; pass < 2; ++pass) {
            const auto pre = sample();
            const auto us = host.start(ids.data() + i, meta.data(), n, outputs[pass].data(), true).finish();
            const auto post = sample();
            if (pass) std::cout << ',';
            std::cout << R"({"gather_us":)" << us << R"(,"faults":)" << post.pti_faults - pre.pti_faults
                      << R"(,"pageins":)" << post.pti_pageins - pre.pti_pageins << '}';
        }
        if (outputs[0] != outputs[1]) throw std::runtime_error("PLE replay mismatch");
        std::cout << ']';
    }
    std::cout << "]}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
