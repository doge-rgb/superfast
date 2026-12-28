#include "src/sf_metal_ctx.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>

// No packs needed. Test both the public errors and the selection used by
// standalone contexts, including the library's own build default.
int main() {
    @autoreleasepool {
        sf::SfMetalContext context;
        const bool apple10 = [MTLCreateSystemDefaultDevice() supportsFamily:MTLGPUFamilyApple10];
        const auto automatic = apple10 ? SF_DEFAULT_BACKEND : SF_BACKEND_METAL;
        auto check = [&](uint8_t mode, const char* env, const char* scalar,
                         uint8_t expected, sf_status_t status = SF_OK) {
            if (env) setenv("SF_BACKEND", env, 1);
            else unsetenv("SF_BACKEND");
            if (scalar) setenv("SF_SCALAR_ORDER", scalar, 1);
            else unsetenv("SF_SCALAR_ORDER");
            sf::SfContextConfig cfg;
            cfg.backend_mode = mode;
            std::string error;
            assert(context.select_backend(cfg, &error) == status);
            if (status == SF_OK) {
                assert(cfg.backend_mode == expected);
                assert(cfg.enable_mpp == (expected == SF_BACKEND_DIRECT));
                return;
            }
            assert(!error.empty());
            sf_init_cfg_t invalid{};
            invalid.abi_version = SF_ABI_VERSION;
            invalid.model_path = "missing.sfpack";
            invalid.backend_mode = mode;
            sf_engine_t* engine = nullptr;
            assert(sf_engine_create(&invalid, &engine) == status && !engine);
        };
        check(SF_BACKEND_AUTO, nullptr, nullptr, automatic);
        check(SF_BACKEND_AUTO, "", "0", automatic);
        check(SF_BACKEND_AUTO, "AuTo", "1", SF_BACKEND_METAL);
        check(SF_BACKEND_AUTO, "MeTaL", nullptr, SF_BACKEND_METAL);
        check(SF_BACKEND_METAL, "direct", nullptr, SF_BACKEND_METAL);
        check(SF_BACKEND_METAL, "invalid", "1", SF_BACKEND_METAL);
        const auto direct = apple10 ? SF_OK : SF_ERR_METAL_INIT;
        check(SF_BACKEND_AUTO, "DiReCt", "1", SF_BACKEND_DIRECT, direct);
        check(SF_BACKEND_DIRECT, "metal", "1", SF_BACKEND_DIRECT, direct);
        check(SF_BACKEND_AUTO, "invalid", "1", 0, SF_ERR_INVALID_ARG);
        check(3, "metal", nullptr, 0, SF_ERR_INVALID_ARG);
        std::puts("PASS backend defaults, overrides, legacy selection and invalid requests");
    }
}
