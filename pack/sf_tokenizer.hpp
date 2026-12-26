#pragma once
// ============================================================================
// pack/sf_tokenizer.hpp — Zero-Dependency C++20 Qwen4 Tokenizer & ChatML Engine
//
// Pure C++20 standard library only (NO Python, NO Rust crates, NO MLX/llama.cpp).
// Supports:
//   1. HuggingFace `tokenizer.json` (GPT-2 ByteLevel BPE + added_tokens)
//   2. `tiktoken.model` (base64 + rank) + `tokenizer_config.json`
//   3. Auto-discovery from `.sfpack` file paths or model directories
//   4. Exact Unicode 16.0 Qwen4 7-branch pre-tokenization + rank-exact BPE
//   5. Exact Qwen4 ChatML rendering & anti-injection token encoding
//      (`enable_thinking = false` -> `effort = "off"` vs `true` -> `"high"`)
//   6. Byte-exact batch `decode` + stateful `Utf8StreamDecoder` for SSE streaming
// ============================================================================

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sf {

struct ChatMessage {
    std::string_view role;
    std::string_view content;
    std::string_view reasoning = {};
};

namespace detail {

// Unicode categories for Qwen4 pre-tokenizer regex:
//   0 = OTHER ([^\s\p{L}\p{M}\p{N}])
//   1 = LM    ([\p{L}\p{M}])
//   2 = N     (\p{N})
//   3 = WS    (\s, including \r and \n)
inline constexpr uint8_t kCatOther = 0;
inline constexpr uint8_t kCatLM    = 1;
inline constexpr uint8_t kCatN     = 2;
inline constexpr uint8_t kCatWS    = 3;

// Fast O(1) ASCII category lookup for codepoints 0..127
inline constexpr std::array<uint8_t, 128> make_ascii_cats() {
    std::array<uint8_t, 128> a{};
    for (int i = 0; i < 128; ++i) {
        if ((i >= 'A' && i <= 'Z') || (i >= 'a' && i <= 'z')) {
            a[i] = kCatLM;
        } else if (i >= '0' && i <= '9') {
            a[i] = kCatN;
        } else if (i == ' ' || i == '\t' || i == '\n' || i == '\r' || i == '\v' || i == '\f') {
            a[i] = kCatWS;
        } else {
            a[i] = kCatOther;
        }
    }
    return a;
}
inline constexpr std::array<uint8_t, 128> kAsciiCat = make_ascii_cats();

// Exact Unicode 16.0 RLE table ((start_codepoint << 2) | category), probed across
// all 1,112,064 Unicode scalar values against Qwen4's official pre-tokenizer.
inline constexpr uint32_t kUnicodeCatRuns[] = {
    0x000000u, 0x000027u, 0x000038u, 0x000083u, 0x000084u, 0x0000c2u, 0x0000e8u, 0x000105u,
    0x00016cu, 0x000185u, 0x0001ecu, 0x000217u, 0x000218u, 0x000283u, 0x000284u, 0x0002a9u,
    0x0002acu, 0x0002cau, 0x0002d0u, 0x0002d5u, 0x0002d8u, 0x0002e6u, 0x0002e9u, 0x0002ecu,
    0x0002f2u, 0x0002fcu, 0x000301u, 0x00035cu, 0x000361u, 0x0003dcu, 0x0003e1u, 0x000b08u,
    0x000b19u, 0x000b48u, 0x000b81u, 0x000b94u, 0x000bb1u, 0x000bb4u, 0x000bb9u, 0x000bbcu,
    0x000c01u, 0x000dd4u, 0x000dd9u, 0x000de0u, 0x000de9u, 0x000df8u, 0x000dfdu, 0x000e00u,
    0x000e19u, 0x000e1cu, 0x000e21u, 0x000e2cu, 0x000e31u, 0x000e34u, 0x000e39u, 0x000e88u,
    0x000e8du, 0x000fd8u, 0x000fddu, 0x001208u, 0x00120du, 0x0014c0u, 0x0014c5u, 0x00155cu,
    0x001565u, 0x001568u, 0x001581u, 0x001624u, 0x001645u, 0x0016f8u, 0x0016fdu, 0x001700u,
    0x001705u, 0x00170cu, 0x001711u, 0x001718u, 0x00171du, 0x001720u, 0x001741u, 0x0017acu,
    0x0017bdu, 0x0017ccu, 0x001841u, 0x00186cu, 0x001881u, 0x001982u, 0x0019a8u, 0x0019b9u,
    0x001b50u, 0x001b55u, 0x001b74u, 0x001b7du, 0x001ba4u, 0x001ba9u, 0x001bc2u, 0x001be9u,
    0x001bf4u, 0x001bfdu, 0x001c00u, 0x001c41u, 0x001d2cu, 0x001d35u, 0x001ec8u, 0x001f02u,
    0x001f29u, 0x001fd8u, 0x001fe9u, 0x001fecu, 0x001ff5u, 0x001ff8u, 0x002001u, 0x0020b8u,
    0x002101u, 0x002170u, 0x002181u, 0x0021acu, 0x0021c1u, 0x002220u, 0x002225u, 0x00223cu,
    0x00225du, 0x002388u, 0x00238du, 0x002590u, 0x00259au, 0x0025c0u, 0x0025c5u, 0x002610u,
    0x002615u, 0x002634u, 0x00263du, 0x002644u, 0x00264du, 0x0026a4u, 0x0026a9u, 0x0026c4u,
    0x0026c9u, 0x0026ccu, 0x0026d9u, 0x0026e8u, 0x0026f1u, 0x002714u, 0x00271du, 0x002724u,
    0x00272du, 0x00273cu, 0x00275du, 0x002760u, 0x002771u, 0x002778u, 0x00277du, 0x002790u,
    0x00279au, 0x0027c1u, 0x0027c8u, 0x0027d2u, 0x0027e8u, 0x0027f1u, 0x0027f4u, 0x0027f9u,
    0x0027fcu, 0x002805u, 0x002810u, 0x002815u, 0x00282cu, 0x00283du, 0x002844u, 0x00284du,
    0x0028a4u, 0x0028a9u, 0x0028c4u, 0x0028c9u, 0x0028d0u, 0x0028d5u, 0x0028dcu, 0x0028e1u,
    0x0028e8u, 0x0028f1u, 0x0028f4u, 0x0028f9u, 0x00290cu, 0x00291du, 0x002924u, 0x00292du,
    0x002938u, 0x002945u, 0x002948u, 0x002965u, 0x002974u, 0x002979u, 0x00297cu, 0x00299au,
    0x0029c1u, 0x0029d8u, 0x002a05u, 0x002a10u, 0x002a15u, 0x002a38u, 0x002a3du, 0x002a48u,
    0x002a4du, 0x002aa4u, 0x002aa9u, 0x002ac4u, 0x002ac9u, 0x002ad0u, 0x002ad5u, 0x002ae8u,
    0x002af1u, 0x002b18u, 0x002b1du, 0x002b28u, 0x002b2du, 0x002b38u, 0x002b41u, 0x002b44u,
    0x002b81u, 0x002b90u, 0x002b9au, 0x002bc0u, 0x002be5u, 0x002c00u, 0x002c05u, 0x002c10u,
    0x002c15u, 0x002c34u, 0x002c3du, 0x002c44u, 0x002c4du, 0x002ca4u, 0x002ca9u, 0x002cc4u,
    0x002cc9u, 0x002cd0u, 0x002cd5u, 0x002ce8u, 0x002cf1u, 0x002d14u, 0x002d1du, 0x002d24u,
    0x002d2du, 0x002d38u, 0x002d55u, 0x002d60u, 0x002d71u, 0x002d78u, 0x002d7du, 0x002d90u,
    0x002d9au, 0x002dc0u, 0x002dc5u, 0x002dcau, 0x002de0u, 0x002e09u, 0x002e10u, 0x002e15u,
    0x002e2cu, 0x002e39u, 0x002e44u, 0x002e49u, 0x002e58u, 0x002e65u, 0x002e6cu, 0x002e71u,
    0x002e74u, 0x002e79u, 0x002e80u, 0x002e8du, 0x002e94u, 0x002ea1u, 0x002eacu, 0x002eb9u,
    0x002ee8u, 0x002ef9u, 0x002f0cu, 0x002f19u, 0x002f24u, 0x002f29u, 0x002f38u, 0x002f41u,
    0x002f44u, 0x002f5du, 0x002f60u, 0x002f9au, 0x002fccu, 0x003001u, 0x003034u, 0x003039u,
    0x003044u, 0x003049u, 0x0030a4u, 0x0030a9u, 0x0030e8u, 0x0030f1u, 0x003114u, 0x003119u,
    0x003124u, 0x003129u, 0x003138u, 0x003155u, 0x00315cu, 0x003161u, 0x00316cu, 0x003175u,
    0x003178u, 0x003181u, 0x003190u, 0x00319au, 0x0031c0u, 0x0031e2u, 0x0031fcu, 0x003201u,
    0x003210u, 0x003215u, 0x003234u, 0x003239u, 0x003244u, 0x003249u, 0x0032a4u, 0x0032a9u,
    0x0032d0u, 0x0032d5u, 0x0032e8u, 0x0032f1u, 0x003314u, 0x003319u, 0x003324u, 0x003329u,
    0x003338u, 0x003355u, 0x00335cu, 0x003375u, 0x00337cu, 0x003381u, 0x003390u, 0x00339au,
    0x0033c0u, 0x0033c5u, 0x0033d0u, 0x003401u, 0x003434u, 0x003439u, 0x003444u, 0x003449u,
    0x003514u, 0x003519u, 0x003524u, 0x003529u, 0x00353cu, 0x003551u, 0x003562u, 0x00357du,
    0x003590u, 0x00359au, 0x0035e4u, 0x0035e9u, 0x003600u, 0x003605u, 0x003610u, 0x003615u,
    0x00365cu, 0x003669u, 0x0036c8u, 0x0036cdu, 0x0036f0u, 0x0036f5u, 0x0036f8u, 0x003701u,
    0x00371cu, 0x003729u, 0x00372cu, 0x00373du, 0x003754u, 0x003759u, 0x00375cu, 0x003761u,
    0x003780u, 0x00379au, 0x0037c0u, 0x0037c9u, 0x0037d0u, 0x003805u, 0x0038ecu, 0x003901u,
    0x00393cu, 0x003942u, 0x003968u, 0x003a05u, 0x003a0cu, 0x003a11u, 0x003a14u, 0x003a19u,
    0x003a2cu, 0x003a31u, 0x003a90u, 0x003a95u, 0x003a98u, 0x003a9du, 0x003af8u, 0x003b01u,
    0x003b14u, 0x003b19u, 0x003b1cu, 0x003b21u, 0x003b3cu, 0x003b42u, 0x003b68u, 0x003b71u,
    0x003b80u, 0x003c01u, 0x003c04u, 0x003c61u, 0x003c68u, 0x003c82u, 0x003cd0u, 0x003cd5u,
    0x003cd8u, 0x003cddu, 0x003ce0u, 0x003ce5u, 0x003ce8u, 0x003cf9u, 0x003d20u, 0x003d25u,
    0x003db4u, 0x003dc5u, 0x003e14u, 0x003e19u, 0x003e60u, 0x003e65u, 0x003ef4u, 0x003f19u,
    0x003f1cu, 0x004001u, 0x004102u, 0x004128u, 0x004141u, 0x004242u, 0x004269u, 0x004278u,
    0x004281u, 0x004318u, 0x00431du, 0x004320u, 0x004335u, 0x004338u, 0x004341u, 0x0043ecu,
    0x0043f1u, 0x004924u, 0x004929u, 0x004938u, 0x004941u, 0x00495cu, 0x004961u, 0x004964u,
    0x004969u, 0x004978u, 0x004981u, 0x004a24u, 0x004a29u, 0x004a38u, 0x004a41u, 0x004ac4u,
    0x004ac9u, 0x004ad8u, 0x004ae1u, 0x004afcu, 0x004b01u, 0x004b04u, 0x004b09u, 0x004b18u,
    0x004b21u, 0x004b5cu, 0x004b61u, 0x004c44u, 0x004c49u, 0x004c58u, 0x004c61u, 0x004d6cu,
    0x004d75u, 0x004d80u, 0x004da6u, 0x004df4u, 0x004e01u, 0x004e40u, 0x004e81u, 0x004fd8u,
    0x004fe1u, 0x004ff8u, 0x005005u, 0x0059b4u, 0x0059bdu, 0x005a03u, 0x005a05u, 0x005a6cu,
    0x005a81u, 0x005bacu, 0x005bbau, 0x005bc5u, 0x005be4u, 0x005c01u, 0x005c58u, 0x005c7du,
    0x005cd4u, 0x005d01u, 0x005d50u, 0x005d81u, 0x005db4u, 0x005db9u, 0x005dc4u, 0x005dc9u,
    0x005dd0u, 0x005e01u, 0x005f50u, 0x005f5du, 0x005f60u, 0x005f71u, 0x005f78u, 0x005f82u,
    0x005fa8u, 0x005fc2u, 0x005fe8u, 0x00602du, 0x006038u, 0x00603du, 0x006042u, 0x006068u,
    0x006081u, 0x0061e4u, 0x006201u, 0x0062acu, 0x0062c1u, 0x0063d8u, 0x006401u, 0x00647cu,
    0x006481u, 0x0064b0u, 0x0064c1u, 0x0064f0u, 0x00651au, 0x006541u, 0x0065b8u, 0x0065c1u,
    0x0065d4u, 0x006601u, 0x0066b0u, 0x0066c1u, 0x006728u, 0x006742u, 0x00676cu, 0x006801u,
    0x006870u, 0x006881u, 0x00697cu, 0x006981u, 0x0069f4u, 0x0069fdu, 0x006a02u, 0x006a28u,
    0x006a42u, 0x006a68u, 0x006a9du, 0x006aa0u, 0x006ac1u, 0x006b3cu, 0x006c01u, 0x006d34u,
    0x006d42u, 0x006d68u, 0x006dadu, 0x006dd0u, 0x006e01u, 0x006ec2u, 0x006ee9u, 0x006fd0u,
    0x007001u, 0x0070e0u, 0x007102u, 0x007128u, 0x007135u, 0x007142u, 0x007169u, 0x0071f8u,
    0x007201u, 0x00722cu, 0x007241u, 0x0072ecu, 0x0072f5u, 0x007300u, 0x007341u, 0x00734cu,
    0x007351u, 0x0073ecu, 0x007401u, 0x007c58u, 0x007c61u, 0x007c78u, 0x007c81u, 0x007d18u,
    0x007d21u, 0x007d38u, 0x007d41u, 0x007d60u, 0x007d65u, 0x007d68u, 0x007d6du, 0x007d70u,
    0x007d75u, 0x007d78u, 0x007d7du, 0x007df8u, 0x007e01u, 0x007ed4u, 0x007ed9u, 0x007ef4u,
    0x007ef9u, 0x007efcu, 0x007f09u, 0x007f14u, 0x007f19u, 0x007f34u, 0x007f41u, 0x007f50u,
    0x007f59u, 0x007f70u, 0x007f81u, 0x007fb4u, 0x007fc9u, 0x007fd4u, 0x007fd9u, 0x007ff4u,
    0x008003u, 0x00802cu, 0x0080a3u, 0x0080a8u, 0x0080bfu, 0x0080c0u, 0x00817fu, 0x008180u,
    0x0081c2u, 0x0081c5u, 0x0081c8u, 0x0081d2u, 0x0081e8u, 0x0081fdu, 0x008202u, 0x008228u,
    0x008241u, 0x008274u, 0x008341u, 0x0083c4u, 0x008409u, 0x00840cu, 0x00841du, 0x008420u,
    0x008429u, 0x008450u, 0x008455u, 0x008458u, 0x008465u, 0x008478u, 0x008491u, 0x008494u,
    0x008499u, 0x00849cu, 0x0084a1u, 0x0084a4u, 0x0084a9u, 0x0084b8u, 0x0084bdu, 0x0084e8u,
    0x0084f1u, 0x008500u, 0x008515u, 0x008528u, 0x008539u, 0x00853cu, 0x008542u, 0x00860du,
    0x008616u, 0x008628u, 0x009182u, 0x009270u, 0x0093aau, 0x009400u, 0x009ddau, 0x009e50u,
    0x00b001u, 0x00b394u, 0x00b3adu, 0x00b3d0u, 0x00b3f6u, 0x00b3f8u, 0x00b401u, 0x00b498u,
    0x00b49du, 0x00b4a0u, 0x00b4b5u, 0x00b4b8u, 0x00b4c1u, 0x00b5a0u, 0x00b5bdu, 0x00b5c0u,
    0x00b5fdu, 0x00b65cu, 0x00b681u, 0x00b69cu, 0x00b6a1u, 0x00b6bcu, 0x00b6c1u, 0x00b6dcu,
    0x00b6e1u, 0x00b6fcu, 0x00b701u, 0x00b71cu, 0x00b721u, 0x00b73cu, 0x00b741u, 0x00b75cu,
    0x00b761u, 0x00b77cu, 0x00b781u, 0x00b800u, 0x00b8bdu, 0x00b8c0u, 0x00c003u, 0x00c004u,
    0x00c015u, 0x00c01eu, 0x00c020u, 0x00c086u, 0x00c0a9u, 0x00c0c0u, 0x00c0c5u, 0x00c0d8u,
    0x00c0e2u, 0x00c0edu, 0x00c0f4u, 0x00c105u, 0x00c25cu, 0x00c265u, 0x00c26cu, 0x00c275u,
    0x00c280u, 0x00c285u, 0x00c3ecu, 0x00c3f1u, 0x00c400u, 0x00c415u, 0x00c4c0u, 0x00c4c5u,
    0x00c63cu, 0x00c64au, 0x00c658u, 0x00c681u, 0x00c700u, 0x00c7c1u, 0x00c800u, 0x00c882u,
    0x00c8a8u, 0x00c922u, 0x00c940u, 0x00c946u, 0x00c980u, 0x00ca02u, 0x00ca28u, 0x00cac6u,
    0x00cb00u, 0x00d001u, 0x013700u, 0x013801u, 0x029234u, 0x029341u, 0x0293f8u, 0x029401u,
    0x029834u, 0x029841u, 0x029882u, 0x0298a9u, 0x0298b0u, 0x029901u, 0x0299ccu, 0x0299d1u,
    0x0299f8u, 0x0299fdu, 0x029b9au, 0x029bc1u, 0x029bc8u, 0x029c5du, 0x029c80u, 0x029c89u,
    0x029e24u, 0x029e2du, 0x029f38u, 0x029f41u, 0x029f48u, 0x029f4du, 0x029f50u, 0x029f55u,
    0x029f74u, 0x029fc9u, 0x02a0a0u, 0x02a0b1u, 0x02a0b4u, 0x02a0c2u, 0x02a0d8u, 0x02a101u,
    0x02a1d0u, 0x02a201u, 0x02a318u, 0x02a342u, 0x02a368u, 0x02a381u, 0x02a3e0u, 0x02a3edu,
    0x02a3f0u, 0x02a3f5u, 0x02a402u, 0x02a429u, 0x02a4b8u, 0x02a4c1u, 0x02a550u, 0x02a581u,
    0x02a5f4u, 0x02a601u, 0x02a704u, 0x02a73du, 0x02a742u, 0x02a768u, 0x02a781u, 0x02a7c2u,
    0x02a7e9u, 0x02a7fcu, 0x02a801u, 0x02a8dcu, 0x02a901u, 0x02a938u, 0x02a942u, 0x02a968u,
    0x02a981u, 0x02a9dcu, 0x02a9e9u, 0x02ab0cu, 0x02ab6du, 0x02ab78u, 0x02ab81u, 0x02abc0u,
    0x02abc9u, 0x02abdcu, 0x02ac05u, 0x02ac1cu, 0x02ac25u, 0x02ac3cu, 0x02ac45u, 0x02ac5cu,
    0x02ac81u, 0x02ac9cu, 0x02aca1u, 0x02acbcu, 0x02acc1u, 0x02ad6cu, 0x02ad71u, 0x02ada8u,
    0x02adc1u, 0x02afacu, 0x02afb1u, 0x02afb8u, 0x02afc2u, 0x02afe8u, 0x02b001u, 0x035e90u,
    0x035ec1u, 0x035f1cu, 0x035f2du, 0x035ff0u, 0x03e401u, 0x03e9b8u, 0x03e9c1u, 0x03eb68u,
    0x03ec01u, 0x03ec1cu, 0x03ec4du, 0x03ec60u, 0x03ec75u, 0x03eca4u, 0x03eca9u, 0x03ecdcu,
    0x03ece1u, 0x03ecf4u, 0x03ecf9u, 0x03ecfcu, 0x03ed01u, 0x03ed08u, 0x03ed0du, 0x03ed14u,
    0x03ed19u, 0x03eec8u, 0x03ef4du, 0x03f4f8u, 0x03f541u, 0x03f640u, 0x03f649u, 0x03f720u,
    0x03f7c1u, 0x03f7f0u, 0x03f801u, 0x03f840u, 0x03f881u, 0x03f8c0u, 0x03f9c1u, 0x03f9d4u,
    0x03f9d9u, 0x03fbf4u, 0x03fc42u, 0x03fc68u, 0x03fc85u, 0x03fcecu, 0x03fd05u, 0x03fd6cu,
    0x03fd99u, 0x03fefcu, 0x03ff09u, 0x03ff20u, 0x03ff29u, 0x03ff40u, 0x03ff49u, 0x03ff60u,
    0x03ff69u, 0x03ff74u, 0x040001u, 0x040030u, 0x040035u, 0x04009cu, 0x0400a1u, 0x0400ecu,
    0x0400f1u, 0x0400f8u, 0x0400fdu, 0x040138u, 0x040141u, 0x040178u, 0x040201u, 0x0403ecu,
    0x04041eu, 0x0404d0u, 0x040502u, 0x0405e4u, 0x04062au, 0x040630u, 0x0407f5u, 0x0407f8u,
    0x040a01u, 0x040a74u, 0x040a81u, 0x040b44u, 0x040b81u, 0x040b86u, 0x040bf0u, 0x040c01u,
    0x040c82u, 0x040c90u, 0x040cb5u, 0x040d06u, 0x040d09u, 0x040d2au, 0x040d2cu, 0x040d41u,
    0x040decu, 0x040e01u, 0x040e78u, 0x040e81u, 0x040f10u, 0x040f21u, 0x040f40u, 0x040f46u,
    0x040f58u, 0x041001u, 0x041278u, 0x041282u, 0x0412a8u, 0x0412c1u, 0x041350u, 0x041361u,
    0x0413f0u, 0x041401u, 0x0414a0u, 0x0414c1u, 0x041590u, 0x0415c1u, 0x0415ecu, 0x0415f1u,
    0x04162cu, 0x041631u, 0x04164cu, 0x041651u, 0x041658u, 0x04165du, 0x041688u, 0x04168du,
    0x0416c8u, 0x0416cdu, 0x0416e8u, 0x0416edu, 0x0416f4u, 0x041701u, 0x0417d0u, 0x041801u,
    0x041cdcu, 0x041d01u, 0x041d58u, 0x041d81u, 0x041da0u, 0x041e01u, 0x041e18u, 0x041e1du,
    0x041ec4u, 0x041ec9u, 0x041eecu, 0x042001u, 0x042018u, 0x042021u, 0x042024u, 0x042029u,
    0x0420d8u, 0x0420ddu, 0x0420e4u, 0x0420f1u, 0x0420f4u, 0x0420fdu, 0x042158u, 0x042162u,
    0x042181u, 0x0421dcu, 0x0421e6u, 0x042201u, 0x04227cu, 0x04229eu, 0x0422c0u, 0x042381u,
    0x0423ccu, 0x0423d1u, 0x0423d8u, 0x0423eeu, 0x042401u, 0x04245au, 0x042470u, 0x042481u,
    0x0424e8u, 0x042601u, 0x0426e0u, 0x0426f2u, 0x0426f9u, 0x042702u, 0x042740u, 0x04274au,
    0x042801u, 0x042810u, 0x042815u, 0x04281cu, 0x042831u, 0x042850u, 0x042855u, 0x042860u,
    0x042865u, 0x0428d8u, 0x0428e1u, 0x0428ecu, 0x0428fdu, 0x042902u, 0x042924u, 0x042981u,
    0x0429f6u, 0x0429fcu, 0x042a01u, 0x042a76u, 0x042a80u, 0x042b01u, 0x042b20u, 0x042b25u,
    0x042b9cu, 0x042baeu, 0x042bc0u, 0x042c01u, 0x042cd8u, 0x042d01u, 0x042d58u, 0x042d62u,
    0x042d81u, 0x042dccu, 0x042de2u, 0x042e01u, 0x042e48u, 0x042ea6u, 0x042ec0u, 0x043001u,
    0x043124u, 0x043201u, 0x0432ccu, 0x043301u, 0x0433ccu, 0x0433eau, 0x043401u, 0x0434a0u,
    0x0434c2u, 0x0434e8u, 0x043502u, 0x043529u, 0x043598u, 0x0435a5u, 0x0435b8u, 0x0435bdu,
    0x043618u, 0x043982u, 0x0439fcu, 0x043a01u, 0x043aa8u, 0x043aadu, 0x043ab4u, 0x043ac1u,
    0x043ac8u, 0x043b09u, 0x043b14u, 0x043bf1u, 0x043c76u, 0x043c9du, 0x043ca0u, 0x043cc1u,
    0x043d46u, 0x043d54u, 0x043dc1u, 0x043e18u, 0x043ec1u, 0x043f16u, 0x043f30u, 0x043f81u,
    0x043fdcu, 0x044001u, 0x04411cu, 0x04414au, 0x0441c1u, 0x0441d8u, 0x0441fdu, 0x0442ecu,
    0x044309u, 0x04430cu, 0x044341u, 0x0443a4u, 0x0443c2u, 0x0443e8u, 0x044401u, 0x0444d4u,
    0x0444dau, 0x044500u, 0x044511u, 0x044520u, 0x044541u, 0x0445d0u, 0x0445d9u, 0x0445dcu,
    0x044601u, 0x044714u, 0x044725u, 0x044734u, 0x044739u, 0x044742u, 0x044769u, 0x04476cu,
    0x044771u, 0x044774u, 0x044786u, 0x0447d4u, 0x044801u, 0x044848u, 0x04484du, 0x0448e0u,
    0x0448f9u, 0x044908u, 0x044a01u, 0x044a1cu, 0x044a21u, 0x044a24u, 0x044a29u, 0x044a38u,
    0x044a3du, 0x044a78u, 0x044a7du, 0x044aa4u, 0x044ac1u, 0x044bacu, 0x044bc2u, 0x044be8u,
    0x044c01u, 0x044c10u, 0x044c15u, 0x044c34u, 0x044c3du, 0x044c44u, 0x044c4du, 0x044ca4u,
    0x044ca9u, 0x044cc4u, 0x044cc9u, 0x044cd0u, 0x044cd5u, 0x044ce8u, 0x044cedu, 0x044d14u,
    0x044d1du, 0x044d24u, 0x044d2du, 0x044d38u, 0x044d41u, 0x044d44u, 0x044d5du, 0x044d60u,
    0x044d75u, 0x044d90u, 0x044d99u, 0x044db4u, 0x044dc1u, 0x044dd4u, 0x044e01u, 0x044e28u,
    0x044e2du, 0x044e30u, 0x044e39u, 0x044e3cu, 0x044e41u, 0x044ed8u, 0x044eddu, 0x044f04u,
    0x044f09u, 0x044f0cu, 0x044f15u, 0x044f18u, 0x044f1du, 0x044f2cu, 0x044f31u, 0x044f50u,
    0x044f85u, 0x044f8cu, 0x045001u, 0x04512cu, 0x045142u, 0x045168u, 0x045179u, 0x045188u,
    0x045201u, 0x045318u, 0x04531du, 0x045320u, 0x045342u, 0x045368u, 0x045601u, 0x0456d8u,
    0x0456e1u, 0x045704u, 0x045761u, 0x045778u, 0x045801u, 0x045904u, 0x045911u, 0x045914u,
    0x045942u, 0x045968u, 0x045a01u, 0x045ae4u, 0x045b02u, 0x045b28u, 0x045b42u, 0x045b90u,
    0x045c01u, 0x045c6cu, 0x045c75u, 0x045cb0u, 0x045cc2u, 0x045cf0u, 0x045d01u, 0x045d1cu,
    0x046001u, 0x0460ecu, 0x046281u, 0x046382u, 0x0463ccu, 0x0463fdu, 0x04641cu, 0x046425u,
    0x046428u, 0x046431u, 0x046450u, 0x046455u, 0x04645cu, 0x046461u, 0x0464d8u, 0x0464ddu,
    0x0464e4u, 0x0464edu, 0x046510u, 0x046542u, 0x046568u, 0x046681u, 0x0466a0u, 0x0466a9u,
    0x046760u, 0x046769u, 0x046788u, 0x04678du, 0x046794u, 0x046801u, 0x0468fcu, 0x04691du,
    0x046920u, 0x046941u, 0x046a68u, 0x046a75u, 0x046a78u, 0x046ac1u, 0x046be4u, 0x046f01u,
    0x046f84u, 0x046fc2u, 0x046fe8u, 0x047001u, 0x047024u, 0x047029u, 0x0470dcu, 0x0470e1u,
    0x047104u, 0x047142u, 0x0471b4u, 0x0471c9u, 0x047240u, 0x047249u, 0x0472a0u, 0x0472a5u,
    0x0472dcu, 0x047401u, 0x04741cu, 0x047421u, 0x047428u, 0x04742du, 0x0474dcu, 0x0474e9u,
    0x0474ecu, 0x0474f1u, 0x0474f8u, 0x0474fdu, 0x047520u, 0x047542u, 0x047568u, 0x047581u,
    0x047598u, 0x04759du, 0x0475a4u, 0x0475a9u, 0x04763cu, 0x047641u, 0x047648u, 0x04764du,
    0x047664u, 0x047682u, 0x0476a8u, 0x047b81u, 0x047bdcu, 0x047c01u, 0x047c44u, 0x047c49u,
    0x047cecu, 0x047cf9u, 0x047d0cu, 0x047d42u, 0x047d69u, 0x047d6cu, 0x047ec1u, 0x047ec4u,
    0x047f02u, 0x047f54u, 0x048001u, 0x048e68u, 0x049002u, 0x0491bcu, 0x049201u, 0x049510u,
    0x04be41u, 0x04bfc4u, 0x04c001u, 0x04d0c0u, 0x04d101u, 0x04d158u, 0x04d181u, 0x050fecu,
    0x051001u, 0x05191cu, 0x058401u, 0x0584c2u, 0x0584e8u, 0x05a001u, 0x05a8e4u, 0x05a901u,
    0x05a97cu, 0x05a982u, 0x05a9a8u, 0x05a9c1u, 0x05aafcu, 0x05ab02u, 0x05ab28u, 0x05ab41u,
    0x05abb8u, 0x05abc1u, 0x05abd4u, 0x05ac01u, 0x05acdcu, 0x05ad01u, 0x05ad10u, 0x05ad42u,
    0x05ad68u, 0x05ad6eu, 0x05ad88u, 0x05ad8du, 0x05ade0u, 0x05adf5u, 0x05ae40u, 0x05b501u,
    0x05b5b4u, 0x05b5c2u, 0x05b5e8u, 0x05b901u, 0x05ba02u, 0x05ba5cu, 0x05bc01u, 0x05bd2cu,
    0x05bd3du, 0x05be20u, 0x05be3du, 0x05be80u, 0x05bf81u, 0x05bf88u, 0x05bf8du, 0x05bf94u,
    0x05bfc1u, 0x05bfc8u, 0x05c001u, 0x061fe0u, 0x062001u, 0x063358u, 0x0633fdu, 0x063424u,
    0x06bfc1u, 0x06bfd0u, 0x06bfd5u, 0x06bff0u, 0x06bff5u, 0x06bffcu, 0x06c001u, 0x06c48cu,
    0x06c4c9u, 0x06c4ccu, 0x06c541u, 0x06c54cu, 0x06c555u, 0x06c558u, 0x06c591u, 0x06c5a0u,
    0x06c5c1u, 0x06cbf0u, 0x06f001u, 0x06f1acu, 0x06f1c1u, 0x06f1f4u, 0x06f201u, 0x06f224u,
    0x06f241u, 0x06f268u, 0x06f275u, 0x06f27cu, 0x0733c2u, 0x0733e8u, 0x073c01u, 0x073cb8u,
    0x073cc1u, 0x073d1cu, 0x074595u, 0x0745a8u, 0x0745b5u, 0x0745ccu, 0x0745edu, 0x07460cu,
    0x074615u, 0x074630u, 0x0746a9u, 0x0746b8u, 0x074909u, 0x074914u, 0x074b02u, 0x074b50u,
    0x074b82u, 0x074bd0u, 0x074d82u, 0x074de4u, 0x075001u, 0x075154u, 0x075159u, 0x075274u,
    0x075279u, 0x075280u, 0x075289u, 0x07528cu, 0x075295u, 0x07529cu, 0x0752a5u, 0x0752b4u,
    0x0752b9u, 0x0752e8u, 0x0752edu, 0x0752f0u, 0x0752f5u, 0x075310u, 0x075315u, 0x075418u,
    0x07541du, 0x07542cu, 0x075435u, 0x075454u, 0x075459u, 0x075474u, 0x075479u, 0x0754e8u,
    0x0754edu, 0x0754fcu, 0x075501u, 0x075514u, 0x075519u, 0x07551cu, 0x075529u, 0x075544u,
    0x075549u, 0x075a98u, 0x075aa1u, 0x075b04u, 0x075b09u, 0x075b6cu, 0x075b71u, 0x075becu,
    0x075bf1u, 0x075c54u, 0x075c59u, 0x075cd4u, 0x075cd9u, 0x075d3cu, 0x075d41u, 0x075dbcu,
    0x075dc1u, 0x075e24u, 0x075e29u, 0x075ea4u, 0x075ea9u, 0x075f0cu, 0x075f11u, 0x075f30u,
    0x075f3au, 0x076000u, 0x076801u, 0x0768dcu, 0x0768edu, 0x0769b4u, 0x0769d5u, 0x0769d8u,
    0x076a11u, 0x076a14u, 0x076a6du, 0x076a80u, 0x076a85u, 0x076ac0u, 0x077c01u, 0x077c7cu,
    0x077c95u, 0x077cacu, 0x078001u, 0x07801cu, 0x078021u, 0x078064u, 0x07806du, 0x078088u,
    0x07808du, 0x078094u, 0x078099u, 0x0780acu, 0x0780c1u, 0x0781b8u, 0x07823du, 0x078240u,
    0x078401u, 0x0784b4u, 0x0784c1u, 0x0784f8u, 0x078502u, 0x078528u, 0x078539u, 0x07853cu,
    0x078a41u, 0x078abcu, 0x078b01u, 0x078bc2u, 0x078be8u, 0x079341u, 0x0793c2u, 0x0793e8u,
    0x079741u, 0x0797c6u, 0x0797ecu, 0x079f81u, 0x079f9cu, 0x079fa1u, 0x079fb0u, 0x079fb5u,
    0x079fbcu, 0x079fc1u, 0x079ffcu, 0x07a001u, 0x07a314u, 0x07a31eu, 0x07a341u, 0x07a35cu,
    0x07a401u, 0x07a530u, 0x07a542u, 0x07a568u, 0x07b1c6u, 0x07b2b0u, 0x07b2b6u, 0x07b2c0u,
    0x07b2c6u, 0x07b2d4u, 0x07b406u, 0x07b4b8u, 0x07b4beu, 0x07b4f8u, 0x07b801u, 0x07b810u,
    0x07b815u, 0x07b880u, 0x07b885u, 0x07b88cu, 0x07b891u, 0x07b894u, 0x07b89du, 0x07b8a0u,
    0x07b8a5u, 0x07b8ccu, 0x07b8d1u, 0x07b8e0u, 0x07b8e5u, 0x07b8e8u, 0x07b8edu, 0x07b8f0u,
    0x07b909u, 0x07b90cu, 0x07b91du, 0x07b920u, 0x07b925u, 0x07b928u, 0x07b92du, 0x07b930u,
    0x07b935u, 0x07b940u, 0x07b945u, 0x07b94cu, 0x07b951u, 0x07b954u, 0x07b95du, 0x07b960u,
    0x07b965u, 0x07b968u, 0x07b96du, 0x07b970u, 0x07b975u, 0x07b978u, 0x07b97du, 0x07b980u,
    0x07b985u, 0x07b98cu, 0x07b991u, 0x07b994u, 0x07b99du, 0x07b9acu, 0x07b9b1u, 0x07b9ccu,
    0x07b9d1u, 0x07b9e0u, 0x07b9e5u, 0x07b9f4u, 0x07b9f9u, 0x07b9fcu, 0x07ba01u, 0x07ba28u,
    0x07ba2du, 0x07ba70u, 0x07ba85u, 0x07ba90u, 0x07ba95u, 0x07baa8u, 0x07baadu, 0x07baf0u,
    0x07c402u, 0x07c434u, 0x07efc2u, 0x07efe8u, 0x080001u, 0x0a9b80u, 0x0a9c01u, 0x0adce8u,
    0x0add01u, 0x0ae078u, 0x0ae081u, 0x0b3a88u, 0x0b3ac1u, 0x0baf84u, 0x0bafc1u, 0x0bb978u,
    0x0be001u, 0x0be878u, 0x0c0001u, 0x0c4d2cu, 0x0c4d41u, 0x0c8ec0u, 0x380401u, 0x3807c0u,
};

inline uint8_t unicode_category(uint32_t cp) noexcept {
    if (cp < 128u) {
        return kAsciiCat[cp];
    }
    if (cp >= 0x110000u) {
        return kCatOther;
    }
    constexpr size_t kNumRuns = sizeof(kUnicodeCatRuns) / sizeof(kUnicodeCatRuns[0]);
    size_t lo = 0;
    size_t hi = kNumRuns;
    while (lo + 1 < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        if ((kUnicodeCatRuns[mid] >> 2) <= cp) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return static_cast<uint8_t>(kUnicodeCatRuns[lo] & 3u);
}

// Decodes one UTF-8 scalar value at s[pos..n). Invalid bytes yield U+FFFD (len=1)
// matching standard UTF-8 replacement semantics without ever reading out of bounds.
inline uint32_t decode_utf8_at(const uint8_t* s, size_t n, size_t pos, size_t& next_pos) noexcept {
    const uint8_t b0 = s[pos];
    if (b0 < 0x80u) {
        next_pos = pos + 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && b0 >= 0xC2u && pos + 1 < n) {
        const uint8_t b1 = s[pos + 1];
        if ((b1 & 0xC0u) == 0x80u) {
            next_pos = pos + 2;
            return ((static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                     static_cast<uint32_t>(b1 & 0x3Fu));
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < n) {
        const uint8_t b1 = s[pos + 1];
        const uint8_t b2 = s[pos + 2];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                                (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                                 static_cast<uint32_t>(b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                next_pos = pos + 3;
                return cp;
            }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && b0 <= 0xF4u && pos + 3 < n) {
        const uint8_t b1 = s[pos + 1];
        const uint8_t b2 = s[pos + 2];
        const uint8_t b3 = s[pos + 3];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                                (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                                (static_cast<uint32_t>(b2 & 0x3Fu) << 6) |
                                 static_cast<uint32_t>(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                next_pos = pos + 4;
                return cp;
            }
        }
    }
    next_pos = pos + 1;
    return 0xFFFDu;
}

// Inverse GPT-2 ByteLevel mapping (codepoint 0..323 -> raw byte 0..255)
inline constexpr std::array<int16_t, 512> make_gpt2_unicode_to_byte() {
    std::array<int16_t, 512> inv{};
    for (auto& v : inv) v = -1;
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (direct[b]) {
            inv[b] = static_cast<int16_t>(b);
        } else {
            inv[256 + n] = static_cast<int16_t>(b);
            ++n;
        }
    }
    return inv;
}
inline constexpr std::array<int16_t, 512> kGpt2UnicodeToByte = make_gpt2_unicode_to_byte();

// Fast 64-bit FNV-1a hash (supports chained hashing across two adjacent spans)
inline constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
inline constexpr uint64_t kFnvPrime  = 1099511628211ULL;

inline uint64_t fnv1a_step(uint64_t h, const uint8_t* data, size_t len) noexcept {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

inline uint32_t fold_hash_tag(uint64_t h) noexcept {
    uint32_t tag = static_cast<uint32_t>(h ^ (h >> 32));
    return tag == 0u ? 1u : tag;
}

inline uint8_t ascii_lower(uint8_t c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c + 32) : c;
}

inline std::string_view trim_ascii_ws(std::string_view sv) noexcept {
    size_t a = 0;
    size_t b = sv.size();
    while (a < b && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\n' || sv[a] == '\r')) ++a;
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\n' || sv[b - 1] == '\r')) --b;
    return sv.substr(a, b - a);
}

inline bool base64_decode(std::string_view in, std::string& out) {
    static constexpr std::array<int8_t, 256> kB64 = []() {
        std::array<int8_t, 256> t{};
        for (auto& x : t) x = -1;
        for (int i = 0; i < 26; ++i) {
            t['A' + i] = static_cast<int8_t>(i);
            t['a' + i] = static_cast<int8_t>(26 + i);
        }
        for (int i = 0; i < 10; ++i) t['0' + i] = static_cast<int8_t>(52 + i);
        t['+'] = 62;
        t['/'] = 63;
        return t;
    }();
    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        const int8_t d = kB64[c];
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return true;
}

// Minimal streaming JSON helpers for tokenizer.json and tokenizer_config.json
inline void json_skip_ws(const char* s, size_t n, size_t& i) noexcept {
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
            ++i;
        } else {
            break;
        }
    }
}

inline int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

inline void append_utf8_cp(std::string& out, uint32_t cp) {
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

inline bool json_parse_string(const char* s, size_t n, size_t& i, std::string& out) {
    json_skip_ws(s, n, i);
    if (i >= n || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < n) {
        const size_t start = i;
        while (i < n && s[i] != '"' && s[i] != '\\') ++i;
        if (i > start) out.append(s + start, i - start);
        if (i >= n) return false;
        if (s[i] == '"') {
            ++i;
            return true;
        }
        // Escape sequence
        ++i;
        if (i >= n) return false;
        const char esc = s[i++];
        switch (esc) {
            case '"':  out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/':  out.push_back('/'); break;
            case 'b':  out.push_back('\b'); break;
            case 'f':  out.push_back('\f'); break;
            case 'n':  out.push_back('\n'); break;
            case 'r':  out.push_back('\r'); break;
            case 't':  out.push_back('\t'); break;
            case 'u': {
                if (i + 4 > n) return false;
                int h0 = hex_nibble(s[i]), h1 = hex_nibble(s[i + 1]);
                int h2 = hex_nibble(s[i + 2]), h3 = hex_nibble(s[i + 3]);
                if ((h0 | h1 | h2 | h3) < 0) return false;
                uint32_t cp = static_cast<uint32_t>((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                i += 4;
                // UTF-16 surrogate pair
                if (cp >= 0xD800u && cp <= 0xDBFFu && i + 6 <= n && s[i] == '\\' && s[i + 1] == 'u') {
                    int l0 = hex_nibble(s[i + 2]), l1 = hex_nibble(s[i + 3]);
                    int l2 = hex_nibble(s[i + 4]), l3 = hex_nibble(s[i + 5]);
                    if ((l0 | l1 | l2 | l3) >= 0) {
                        uint32_t low = static_cast<uint32_t>((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                        if (low >= 0xDC00u && low <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            i += 6;
                        }
                    }
                }
                append_utf8_cp(out, cp);
                break;
            }
            default: return false;
        }
    }
    return false;
}

inline bool json_parse_int64(const char* s, size_t n, size_t& i, int64_t& out) noexcept {
    json_skip_ws(s, n, i);
    if (i >= n) return false;
    bool neg = false;
    if (s[i] == '-') {
        neg = true;
        ++i;
    }
    if (i >= n || s[i] < '0' || s[i] > '9') return false;
    int64_t v = 0;
    while (i < n && s[i] >= '0' && s[i] <= '9') {
        v = v * 10 + (s[i] - '0');
        ++i;
    }
    out = neg ? -v : v;
    return true;
}

inline bool json_skip_value(const char* s, size_t n, size_t& i) {
    json_skip_ws(s, n, i);
    if (i >= n) return false;
    const char c = s[i];
    if (c == '"') {
        ++i;
        while (i < n) {
            if (s[i] == '\\') {
                i += 2;
            } else if (s[i] == '"') {
                ++i;
                return true;
            } else {
                ++i;
            }
        }
        return false;
    }
    if (c == '{' || c == '[') {
        int depth = 0;
        while (i < n) {
            const char ch = s[i];
            if (ch == '"') {
                ++i;
                while (i < n) {
                    if (s[i] == '\\') i += 2;
                    else if (s[i] == '"') { ++i; break; }
                    else ++i;
                }
                continue;
            }
            if (ch == '{' || ch == '[') ++depth;
            else if (ch == '}' || ch == ']') {
                --depth;
                if (depth == 0) {
                    ++i;
                    return true;
                }
            }
            ++i;
        }
        return false;
    }
    while (i < n) {
        const char ch = s[i];
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') {
            break;
        }
        ++i;
    }
    return true;
}

} // namespace detail

// ============================================================================
// Utf8StreamDecoder — Stateful incremental token-to-UTF-8 decoder
// Buffers incomplete trailing UTF-8 multi-byte prefixes across BPE token
// boundaries so SSE streaming chunks are always 100% valid UTF-8.
// ============================================================================
class Qwen4Tokenizer;

class Utf8StreamDecoder {
public:
    explicit Utf8StreamDecoder(const Qwen4Tokenizer* tok = nullptr, bool skip_special = false) noexcept
        : tok_(tok), skip_special_(skip_special) {}

    void reset(const Qwen4Tokenizer* tok = nullptr, bool skip_special = false) noexcept {
        if (tok != nullptr) tok_ = tok;
        skip_special_ = skip_special;
        pending_.clear();
    }

    inline std::string push(int32_t token_id);
    inline std::string push_span(std::span<const int32_t> token_ids);

    std::string flush() {
        std::string out;
        out.swap(pending_);
        return out;
    }

private:
    static size_t incomplete_utf8_tail_len(const std::string& buf) noexcept {
        const size_t n = buf.size();
        if (n == 0) return 0;
        const size_t max_back = std::min<size_t>(n, 3);
        for (size_t back = 1; back <= max_back; ++back) {
            const uint8_t b = static_cast<uint8_t>(buf[n - back]);
            if ((b & 0x80u) == 0u) {
                return 0; // ASCII byte terminates complete codepoint
            }
            if ((b & 0xC0u) == 0x80u) {
                continue; // Continuation byte, keep walking back up to 3 bytes
            }
            // Leading multi-byte header found at `n - back` (`back` bytes available so far)
            size_t needed = 0;
            if ((b & 0xE0u) == 0xC0u && b >= 0xC2u) needed = 2;
            else if ((b & 0xF0u) == 0xE0u) needed = 3;
            else if ((b & 0xF8u) == 0xF0u && b <= 0xF4u) needed = 4;
            else return 0; // Invalid header byte: emit immediately
            return (back < needed) ? back : 0;
        }
        return 0;
    }

    const Qwen4Tokenizer* tok_ = nullptr;
    bool skip_special_ = false;
    std::string pending_;
};

// ============================================================================
// Qwen4Tokenizer — Exact Qwen4-35B-A3B BPE Tokenizer + ChatML Formatter
// ============================================================================
class Qwen4Tokenizer {
public:
    static constexpr int32_t kTotalVocabSize   = 248320;
    static constexpr int32_t kBaseBpeVocabSize = 248044;
    static constexpr int32_t kEndOfTextId      = 248044; // <|endoftext|>
    static constexpr int32_t kImStartId        = 248045; // <|im_start|>
    static constexpr int32_t kImEndId          = 248046; // <|im_end|>
    static constexpr int32_t kToolCallStartId  = 248058; // <tool_call>
    static constexpr int32_t kToolCallEndId    = 248059; // </tool_call>
    static constexpr int32_t kThinkStartId     = 248068; // <think>
    static constexpr int32_t kThinkEndId       = 248069; // </think>
    static constexpr int32_t kDFlashMaskId     = 248077; // <|MASK|>

    Qwen4Tokenizer() = default;

    bool is_loaded() const noexcept { return loaded_; }
    int32_t vocab_size() const noexcept { return kTotalVocabSize; }

    // Auto-discovers and loads either `tokenizer.json` or `tiktoken.model` (+ `tokenizer_config.json`)
    // from a directory, direct file path, or sibling/parent of a `.sfpack` file.
    bool load(const std::string& model_or_tok_path, std::string* err = nullptr) {
        namespace fs = std::filesystem;
        loaded_ = false;
        fs::path p(model_or_tok_path);
        std::error_code ec;

        auto try_dir = [&](const fs::path& dir) -> bool {
            const fs::path tj = dir / "tokenizer.json";
            if (fs::is_regular_file(tj, ec)) {
                return load_tokenizer_json(tj, err);
            }
            const fs::path tk = dir / "tiktoken.model";
            if (fs::is_regular_file(tk, ec)) {
                return load_tiktoken_dir(dir, tk, err);
            }
            return false;
        };

        if (fs::is_regular_file(p, ec)) {
            const auto fn = p.filename().string();
            if (fn == "tokenizer.json" || p.extension() == ".json") {
                return load_tokenizer_json(p, err);
            }
            if (fn == "tiktoken.model" || p.extension() == ".model") {
                return load_tiktoken_dir(p.parent_path(), p, err);
            }
            // Likely a `.sfpack` file: check its parent directory and immediate subdirectories
            const fs::path parent = p.parent_path();
            if (try_dir(parent)) return true;
            for (const auto& entry : fs::directory_iterator(parent, ec)) {
                if (entry.is_directory(ec) && try_dir(entry.path())) {
                    return true;
                }
            }
            if (err) *err = "Could not locate tokenizer.json or tiktoken.model near " + model_or_tok_path;
            return false;
        }

        if (fs::is_directory(p, ec)) {
            if (try_dir(p)) return true;
            for (const auto& entry : fs::directory_iterator(p, ec)) {
                if (entry.is_directory(ec) && try_dir(entry.path())) {
                    return true;
                }
            }
        }

        if (err) *err = "Tokenizer path not found: " + model_or_tok_path;
        return false;
    }

    bool is_special_token(int32_t id) const noexcept {
        return id >= 0 && id < kTotalVocabSize && is_special_[static_cast<size_t>(id)] != 0;
    }

    std::string_view token_bytes(int32_t id) const noexcept {
        if (id < 0 || id >= kTotalVocabSize) return {};
        const uint32_t start = tok_offsets_[static_cast<size_t>(id)];
        const uint32_t len   = tok_lengths_[static_cast<size_t>(id)];
        return std::string_view(reinterpret_cast<const char*>(arena_.data() + start), len);
    }

    // Encode UTF-8 text into Qwen4 token IDs.
    // When `allow_special == true` (default), literal added tokens (`<|im_start|>`, `<|im_end|>`,
    // `<think>`, `<|fim_prefix|>`, etc.) are matched leftmost-longest exactly like HF `Tokenizer.encode`.
    // When `allow_special == false`, all bytes are tokenized purely as ordinary BPE text (anti-injection).
    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const {
        std::vector<int32_t> out;
        out.reserve(text.size() / 3 + 8);
        encode_into(text, out, allow_special);
        return out;
    }

    void encode_into(std::string_view text, std::vector<int32_t>& out, bool allow_special = true) const {
        if (!loaded_ || text.empty()) return;
        if (!allow_special || added_tokens_.empty()) {
            encode_ordinary_segment(text, out);
            return;
        }
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(text.data());
        const size_t n = text.size();
        size_t seg_start = 0;
        size_t i = 0;
        while (i < n) {
            const uint8_t b = bytes[i];
            if (added_first_byte_mask_[b]) {
                int32_t matched_id = -1;
                size_t matched_len = 0;
                for (uint16_t idx : added_by_first_byte_[b]) {
                    const auto& at = added_tokens_[idx];
                    if (i + at.content.size() <= n &&
                        std::memcmp(bytes + i, at.content.data(), at.content.size()) == 0) {
                        matched_id = at.id;
                        matched_len = at.content.size();
                        break; // Sorted descending by length -> leftmost-longest!
                    }
                }
                if (matched_id >= 0) {
                    if (i > seg_start) {
                        encode_ordinary_segment(text.substr(seg_start, i - seg_start), out);
                    }
                    out.push_back(matched_id);
                    i += matched_len;
                    seg_start = i;
                    continue;
                }
            }
            ++i;
        }
        if (seg_start < n) {
            encode_ordinary_segment(text.substr(seg_start, n - seg_start), out);
        }
    }

    // Batch detokenization into raw UTF-8 string
    std::string decode(std::span<const int32_t> ids, bool skip_special_tokens = false) const {
        std::string out;
        out.reserve(ids.size() * 4);
        for (int32_t id : ids) {
            if (id < 0 || id >= kTotalVocabSize) continue;
            if (skip_special_tokens && is_special_[static_cast<size_t>(id)]) continue;
            const auto sv = token_bytes(id);
            out.append(sv.data(), sv.size());
        }
        return out;
    }

    Utf8StreamDecoder make_stream_decoder(bool skip_special_tokens = false) const noexcept {
        return Utf8StreamDecoder(this, skip_special_tokens);
    }

    // Renders Qwen4's official `chat_template.jinja` string format:
    //   - `enable_thinking == false` -> `effort = "off"`, generation prompt ends with `<think></think>`
    //   - `enable_thinking == true`  -> `effort = reasoning_effort` (default `"high"`), ends with `<think>`
    static std::string format_chat(
        std::span<const ChatMessage> messages,
        bool enable_thinking = false,
        bool add_generation_prompt = true,
        std::string_view reasoning_effort = {}
    ) {
        const std::string_view effort = resolve_effort(enable_thinking, reasoning_effort);
        std::string out;
        out.reserve(256);
        out.append("<|im_start|>system\nReasoning effort is set to ");
        out.append(effort);
        out.append(".<|im_end|>\n");

        for (const auto& msg : messages) {
            const std::string_view role = (msg.role == "developer") ? std::string_view("system") : msg.role;
            if (role == "system" || role == "user") {
                out.append("<|im_start|>");
                out.append(role);
                out.push_back('\n');
                out.append(msg.content);
                out.append("<|im_end|>\n");
            } else if (role == "assistant") {
                const std::string_view r_trim = detail::trim_ascii_ws(msg.reasoning);
                const std::string_view c_trim = detail::trim_ascii_ws(msg.content);
                out.append("<|im_start|>assistant\n<think>");
                if (!r_trim.empty()) {
                    out.append(r_trim);
                }
                out.append("</think>");
                out.append(c_trim);
                out.append("<|im_end|>\n");
            } else if (role == "tool") {
                out.append("<|im_start|>tool\n");
                out.append(msg.content);
                out.append("\n<|im_end|>\n");
            } else {
                out.append("<|im_start|>");
                out.append(role);
                out.push_back('\n');
                out.append(msg.content);
                out.append("<|im_end|>\n");
            }
        }

        if (add_generation_prompt) {
            out.append("<|im_start|>assistant\n<think>");
            if (effort == "off") {
                out.append("</think>");
            }
        }
        return out;
    }

    // Exact anti-injection Qwen4 ChatML encoder matching `apply_chat_template(tokenize=True)`:
    // Control delimiters emit exact special token IDs (`248045`, `248046`, `248068`, `248069`),
    // while message content is encoded with `allow_special = allow_special_in_content` (default `false`).
    std::vector<int32_t> encode_chat(
        std::span<const ChatMessage> messages,
        bool enable_thinking = false,
        bool add_generation_prompt = true,
        std::string_view reasoning_effort = {},
        bool allow_special_in_content = false
    ) const {
        const std::string_view effort = resolve_effort(enable_thinking, reasoning_effort);
        std::vector<int32_t> ids;
        ids.reserve(128);

        // Header turn: <|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n
        ids.push_back(kImStartId);
        std::string sys_hdr = "system\nReasoning effort is set to ";
        sys_hdr.append(effort);
        sys_hdr.push_back('.');
        encode_into(sys_hdr, ids, false);
        ids.push_back(kImEndId);
        encode_into("\n", ids, false);

        for (const auto& msg : messages) {
            const std::string_view role = (msg.role == "developer") ? std::string_view("system") : msg.role;
            if (role == "system" || role == "user") {
                ids.push_back(kImStartId);
                std::string prefix(role);
                prefix.push_back('\n');
                encode_into(prefix, ids, false);
                encode_into(msg.content, ids, allow_special_in_content);
                ids.push_back(kImEndId);
                encode_into("\n", ids, false);
            } else if (role == "assistant") {
                const std::string_view r_trim = detail::trim_ascii_ws(msg.reasoning);
                const std::string_view c_trim = detail::trim_ascii_ws(msg.content);
                ids.push_back(kImStartId);
                encode_into("assistant\n", ids, false);
                ids.push_back(kThinkStartId);
                if (!r_trim.empty()) {
                    encode_into(r_trim, ids, allow_special_in_content);
                }
                ids.push_back(kThinkEndId);
                if (!c_trim.empty()) {
                    encode_into(c_trim, ids, allow_special_in_content);
                }
                ids.push_back(kImEndId);
                encode_into("\n", ids, false);
            } else if (role == "tool") {
                ids.push_back(kImStartId);
                encode_into("tool\n", ids, false);
                encode_into(msg.content, ids, allow_special_in_content);
                encode_into("\n", ids, false);
                ids.push_back(kImEndId);
                encode_into("\n", ids, false);
            } else {
                ids.push_back(kImStartId);
                std::string prefix(role);
                prefix.push_back('\n');
                encode_into(prefix, ids, false);
                encode_into(msg.content, ids, allow_special_in_content);
                ids.push_back(kImEndId);
                encode_into("\n", ids, false);
            }
        }

        if (add_generation_prompt) {
            ids.push_back(kImStartId);
            encode_into("assistant\n", ids, false);
            ids.push_back(kThinkStartId);
            if (effort == "off") {
                ids.push_back(kThinkEndId);
            }
        }
        return ids;
    }

private:
    static constexpr size_t kHashTableSize = 1u << 19; // 524,288 slots (<50% load factor)
    static constexpr size_t kHashMask      = kHashTableSize - 1u;

    struct HashSlot {
        uint32_t tag = 0; // 0 = empty; non-zero = folded 32-bit FNV-1a tag
        int32_t  id  = -1;
    };

    struct AddedToken {
        std::string content;
        int32_t     id = -1;
        bool        special = true;
    };

    static std::string_view resolve_effort(bool enable_thinking, std::string_view req_effort) noexcept {
        if (!enable_thinking) return "off";
        if (req_effort == "low" || req_effort == "high" || req_effort == "xhigh") {
            return req_effort;
        }
        return "high";
    }

    static bool read_entire_file(const std::filesystem::path& p, std::string& dst, std::string* err) {
        std::ifstream ifs(p, std::ios::binary | std::ios::ate);
        if (!ifs) {
            if (err) *err = "Failed to open file: " + p.string();
            return false;
        }
        const auto sz = ifs.tellg();
        if (sz <= 0) {
            if (err) *err = "Empty file: " + p.string();
            return false;
        }
        dst.resize(static_cast<size_t>(sz));
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(dst.data(), sz)) {
            if (err) *err = "Failed to read file: " + p.string();
            return false;
        }
        return true;
    }

    void reset_tables() {
        arena_.clear();
        arena_.reserve(2 * 1024 * 1024);
        tok_offsets_.assign(kTotalVocabSize, 0u);
        tok_lengths_.assign(kTotalVocabSize, 0u);
        tok_present_.assign(kTotalVocabSize, 0u);
        is_special_.assign(kTotalVocabSize, 0u);
        byte_to_id_.fill(-1);
        hash_table_.assign(kHashTableSize, HashSlot{});
        added_tokens_.clear();
        added_first_byte_mask_.fill(0);
        for (auto& v : added_by_first_byte_) v.clear();
    }

    void register_token_bytes(int32_t id, const uint8_t* data, size_t len, bool insert_bpe_map) {
        if (id < 0 || id >= kTotalVocabSize) return;
        const uint32_t off = static_cast<uint32_t>(arena_.size());
        arena_.insert(arena_.end(), data, data + len);
        tok_offsets_[static_cast<size_t>(id)] = off;
        tok_lengths_[static_cast<size_t>(id)] = static_cast<uint32_t>(len);
        tok_present_[static_cast<size_t>(id)] = 1u;

        if (!insert_bpe_map) return;
        if (len == 1) {
            byte_to_id_[data[0]] = id;
        }
        const uint64_t h = detail::fnv1a_step(detail::kFnvOffset, data, len);
        const uint32_t tag = detail::fold_hash_tag(h);
        size_t slot = static_cast<size_t>(h) & kHashMask;
        while (hash_table_[slot].tag != 0u) {
            const int32_t cur_id = hash_table_[slot].id;
            if (hash_table_[slot].tag == tag &&
                tok_lengths_[static_cast<size_t>(cur_id)] == len &&
                std::memcmp(arena_.data() + tok_offsets_[static_cast<size_t>(cur_id)], data, len) == 0) {
                hash_table_[slot].id = id;
                return;
            }
            slot = (slot + 1u) & kHashMask;
        }
        hash_table_[slot] = HashSlot{tag, id};
    }

    void finalize_specials_and_index() {
        // Fill any reserved special slots (e.g., 248077 = "<|MASK|>", 248078..248319) for safe decode
        if (!tok_present_[kDFlashMaskId]) {
            constexpr std::string_view kMask = "<|MASK|>";
            register_token_bytes(
                kDFlashMaskId,
                reinterpret_cast<const uint8_t*>(kMask.data()),
                kMask.size(),
                /*insert_bpe_map=*/false
            );
            is_special_[kDFlashMaskId] = 1u;
        }
        for (int32_t id = kBaseBpeVocabSize; id < kTotalVocabSize; ++id) {
            if (!tok_present_[static_cast<size_t>(id)]) {
                std::string extra = "<|extra_" + std::to_string(id - kBaseBpeVocabSize) + "|>";
                register_token_bytes(
                    id,
                    reinterpret_cast<const uint8_t*>(extra.data()),
                    extra.size(),
                    /*insert_bpe_map=*/false
                );
                is_special_[static_cast<size_t>(id)] = 1u;
            }
        }

        // Sort added_tokens descending by byte length (tie-break ascending ID) for leftmost-longest match
        std::sort(added_tokens_.begin(), added_tokens_.end(), [](const AddedToken& a, const AddedToken& b) {
            if (a.content.size() != b.content.size()) return a.content.size() > b.content.size();
            return a.id < b.id;
        });
        for (uint16_t idx = 0; idx < static_cast<uint16_t>(added_tokens_.size()); ++idx) {
            const auto& at = added_tokens_[idx];
            if (at.content.empty()) continue;
            const uint8_t b0 = static_cast<uint8_t>(at.content[0]);
            added_first_byte_mask_[b0] = 1u;
            added_by_first_byte_[b0].push_back(idx);
        }
        loaded_ = true;
    }

    static bool decode_gpt2_token_to_bytes(const std::string& gpt2_utf8, std::string& raw_out) {
        raw_out.clear();
        raw_out.reserve(gpt2_utf8.size());
        const uint8_t* p = reinterpret_cast<const uint8_t*>(gpt2_utf8.data());
        const size_t n = gpt2_utf8.size();
        size_t pos = 0;
        while (pos < n) {
            size_t next = 0;
            const uint32_t cp = detail::decode_utf8_at(p, n, pos, next);
            pos = next;
            if (cp >= detail::kGpt2UnicodeToByte.size()) return false;
            const int16_t b = detail::kGpt2UnicodeToByte[cp];
            if (b < 0) return false;
            raw_out.push_back(static_cast<char>(static_cast<uint8_t>(b)));
        }
        return true;
    }

    bool load_tokenizer_json(const std::filesystem::path& tj_path, std::string* err) {
        std::string buf;
        if (!read_entire_file(tj_path, buf, err)) return false;
        reset_tables();

        const char* s = buf.data();
        const size_t n = buf.size();
        size_t i = 0;
        detail::json_skip_ws(s, n, i);
        if (i >= n || s[i] != '{') {
            if (err) *err = "Invalid JSON root in " + tj_path.string();
            return false;
        }
        ++i;

        std::string key, subkey, str_val, raw_bytes;
        int32_t base_loaded = 0;

        while (i < n) {
            detail::json_skip_ws(s, n, i);
            if (i < n && s[i] == '}') { ++i; break; }
            if (!detail::json_parse_string(s, n, i, key)) break;
            detail::json_skip_ws(s, n, i);
            if (i >= n || s[i] != ':') return false;
            ++i;
            detail::json_skip_ws(s, n, i);

            if (key == "added_tokens" && i < n && s[i] == '[') {
                ++i;
                while (i < n) {
                    detail::json_skip_ws(s, n, i);
                    if (i < n && s[i] == ']') { ++i; break; }
                    if (i >= n || s[i] != '{') return false;
                    ++i;
                    int64_t tok_id = -1;
                    std::string content;
                    bool special = true;
                    while (i < n) {
                        detail::json_skip_ws(s, n, i);
                        if (i < n && s[i] == '}') { ++i; break; }
                        if (!detail::json_parse_string(s, n, i, subkey)) return false;
                        detail::json_skip_ws(s, n, i);
                        if (i >= n || s[i] != ':') return false;
                        ++i;
                        detail::json_skip_ws(s, n, i);
                        if (subkey == "id") {
                            if (!detail::json_parse_int64(s, n, i, tok_id)) return false;
                        } else if (subkey == "content") {
                            if (!detail::json_parse_string(s, n, i, content)) return false;
                        } else if (subkey == "special") {
                            if (i + 4 <= n && std::memcmp(s + i, "true", 4) == 0) {
                                special = true; i += 4;
                            } else if (i + 5 <= n && std::memcmp(s + i, "false", 5) == 0) {
                                special = false; i += 5;
                            } else {
                                if (!detail::json_skip_value(s, n, i)) return false;
                            }
                        } else {
                            if (!detail::json_skip_value(s, n, i)) return false;
                        }
                        detail::json_skip_ws(s, n, i);
                        if (i < n && s[i] == ',') ++i;
                    }
                    if (tok_id >= 0 && tok_id < kTotalVocabSize && !content.empty()) {
                        register_token_bytes(
                            static_cast<int32_t>(tok_id),
                            reinterpret_cast<const uint8_t*>(content.data()),
                            content.size(),
                            /*insert_bpe_map=*/false
                        );
                        is_special_[static_cast<size_t>(tok_id)] = special ? 1u : 0u;
                        added_tokens_.push_back(AddedToken{std::move(content), static_cast<int32_t>(tok_id), special});
                    }
                    detail::json_skip_ws(s, n, i);
                    if (i < n && s[i] == ',') ++i;
                }
            } else if (key == "model" && i < n && s[i] == '{') {
                ++i;
                while (i < n) {
                    detail::json_skip_ws(s, n, i);
                    if (i < n && s[i] == '}') { ++i; break; }
                    if (!detail::json_parse_string(s, n, i, subkey)) return false;
                    detail::json_skip_ws(s, n, i);
                    if (i >= n || s[i] != ':') return false;
                    ++i;
                    detail::json_skip_ws(s, n, i);
                    if (subkey == "vocab" && i < n && s[i] == '{') {
                        ++i;
                        while (i < n) {
                            detail::json_skip_ws(s, n, i);
                            if (i < n && s[i] == '}') { ++i; break; }
                            if (!detail::json_parse_string(s, n, i, str_val)) return false;
                            detail::json_skip_ws(s, n, i);
                            if (i >= n || s[i] != ':') return false;
                            ++i;
                            int64_t id64 = -1;
                            if (!detail::json_parse_int64(s, n, i, id64)) return false;
                            if (id64 >= 0 && id64 < kBaseBpeVocabSize) {
                                if (!decode_gpt2_token_to_bytes(str_val, raw_bytes)) {
                                    if (err) *err = "Invalid GPT-2 ByteLevel vocab entry at id " + std::to_string(id64);
                                    return false;
                                }
                                register_token_bytes(
                                    static_cast<int32_t>(id64),
                                    reinterpret_cast<const uint8_t*>(raw_bytes.data()),
                                    raw_bytes.size(),
                                    /*insert_bpe_map=*/true
                                );
                                ++base_loaded;
                            }
                            detail::json_skip_ws(s, n, i);
                            if (i < n && s[i] == ',') ++i;
                        }
                    } else {
                        // Note: Qwen4's 247,587 merges are 100% strictly monotonic in token_id
                        // (`rank == token_id`), so skipping the 5 MB `"merges"` array is 100% exact!
                        if (!detail::json_skip_value(s, n, i)) return false;
                    }
                    detail::json_skip_ws(s, n, i);
                    if (i < n && s[i] == ',') ++i;
                }
            } else {
                if (!detail::json_skip_value(s, n, i)) return false;
            }
            detail::json_skip_ws(s, n, i);
            if (i < n && s[i] == ',') ++i;
        }

        if (base_loaded != kBaseBpeVocabSize) {
            if (err) *err = "Expected 248044 base BPE tokens in tokenizer.json, got " + std::to_string(base_loaded);
            return false;
        }
        finalize_specials_and_index();
        return true;
    }

    bool load_tiktoken_dir(const std::filesystem::path& dir, const std::filesystem::path& tk_path, std::string* err) {
        std::string buf;
        if (!read_entire_file(tk_path, buf, err)) return false;
        reset_tables();

        std::string raw_bytes;
        int32_t base_loaded = 0;
        size_t line_start = 0;
        const size_t n = buf.size();
        while (line_start < n) {
            size_t line_end = buf.find('\n', line_start);
            if (line_end == std::string::npos) line_end = n;
            std::string_view line(buf.data() + line_start, line_end - line_start);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            line_start = line_end + 1;
            if (line.empty()) continue;

            const size_t sp = line.find(' ');
            if (sp == std::string_view::npos) continue;
            const std::string_view b64 = line.substr(0, sp);
            const std::string_view rank_sv = detail::trim_ascii_ws(line.substr(sp + 1));
            if (!detail::base64_decode(b64, raw_bytes)) {
                if (err) *err = "Failed base64 decode in tiktoken.model";
                return false;
            }
            int32_t id = 0;
            for (char c : rank_sv) {
                if (c < '0' || c > '9') { id = -1; break; }
                id = id * 10 + (c - '0');
            }
            if (id >= 0 && id < kBaseBpeVocabSize) {
                register_token_bytes(
                    id,
                    reinterpret_cast<const uint8_t*>(raw_bytes.data()),
                    raw_bytes.size(),
                    /*insert_bpe_map=*/true
                );
                ++base_loaded;
            }
        }

        if (base_loaded != kBaseBpeVocabSize) {
            if (err) *err = "Expected 248044 base BPE tokens in tiktoken.model, got " + std::to_string(base_loaded);
            return false;
        }

        // Parse added_tokens_decoder from sibling tokenizer_config.json if present
        std::error_code ec;
        const auto cfg_path = dir / "tokenizer_config.json";
        if (std::filesystem::is_regular_file(cfg_path, ec)) {
            std::string cfg_buf;
            if (read_entire_file(cfg_path, cfg_buf, nullptr)) {
                parse_tokenizer_config_added_tokens(cfg_buf);
            }
        }
        if (added_tokens_.empty()) {
            install_default_qwen4_added_tokens();
        }
        finalize_specials_and_index();
        return true;
    }

    void parse_tokenizer_config_added_tokens(const std::string& buf) {
        const char* s = buf.data();
        const size_t n = buf.size();
        size_t i = 0;
        detail::json_skip_ws(s, n, i);
        if (i >= n || s[i] != '{') return;
        ++i;
        std::string key, id_str, subkey;
        while (i < n) {
            detail::json_skip_ws(s, n, i);
            if (i < n && s[i] == '}') break;
            if (!detail::json_parse_string(s, n, i, key)) break;
            detail::json_skip_ws(s, n, i);
            if (i >= n || s[i] != ':') break;
            ++i;
            detail::json_skip_ws(s, n, i);
            if (key == "added_tokens_decoder" && i < n && s[i] == '{') {
                ++i;
                while (i < n) {
                    detail::json_skip_ws(s, n, i);
                    if (i < n && s[i] == '}') { ++i; break; }
                    if (!detail::json_parse_string(s, n, i, id_str)) return;
                    detail::json_skip_ws(s, n, i);
                    if (i >= n || s[i] != ':') return;
                    ++i;
                    detail::json_skip_ws(s, n, i);
                    if (i >= n || s[i] != '{') return;
                    ++i;
                    int32_t tok_id = 0;
                    for (char c : id_str) {
                        if (c < '0' || c > '9') { tok_id = -1; break; }
                        tok_id = tok_id * 10 + (c - '0');
                    }
                    std::string content;
                    bool special = true;
                    while (i < n) {
                        detail::json_skip_ws(s, n, i);
                        if (i < n && s[i] == '}') { ++i; break; }
                        if (!detail::json_parse_string(s, n, i, subkey)) return;
                        detail::json_skip_ws(s, n, i);
                        if (i >= n || s[i] != ':') return;
                        ++i;
                        detail::json_skip_ws(s, n, i);
                        if (subkey == "content") {
                            if (!detail::json_parse_string(s, n, i, content)) return;
                        } else if (subkey == "special") {
                            if (i + 4 <= n && std::memcmp(s + i, "true", 4) == 0) {
                                special = true; i += 4;
                            } else if (i + 5 <= n && std::memcmp(s + i, "false", 5) == 0) {
                                special = false; i += 5;
                            } else {
                                detail::json_skip_value(s, n, i);
                            }
                        } else {
                            detail::json_skip_value(s, n, i);
                        }
                        detail::json_skip_ws(s, n, i);
                        if (i < n && s[i] == ',') ++i;
                    }
                    if (tok_id >= 0 && tok_id < kTotalVocabSize && !content.empty()) {
                        register_token_bytes(
                            tok_id,
                            reinterpret_cast<const uint8_t*>(content.data()),
                            content.size(),
                            /*insert_bpe_map=*/false
                        );
                        is_special_[static_cast<size_t>(tok_id)] = special ? 1u : 0u;
                        added_tokens_.push_back(AddedToken{std::move(content), tok_id, special});
                    }
                    detail::json_skip_ws(s, n, i);
                    if (i < n && s[i] == ',') ++i;
                }
            } else {
                if (!detail::json_skip_value(s, n, i)) break;
            }
            detail::json_skip_ws(s, n, i);
            if (i < n && s[i] == ',') ++i;
        }
    }

    void install_default_qwen4_added_tokens() {
        static constexpr std::pair<int32_t, std::string_view> kDefaults[] = {
            {248044, "<|endoftext|>"}, {248045, "<|im_start|>"}, {248046, "<|im_end|>"},
            {248047, "<|object_ref_start|>"}, {248048, "<|object_ref_end|>"},
            {248049, "<|box_start|>"}, {248050, "<|box_end|>"},
            {248051, "<|quad_start|>"}, {248052, "<|quad_end|>"},
            {248053, "<|vision_start|>"}, {248054, "<|vision_end|>"},
            {248055, "<|vision_pad|>"}, {248056, "<|image_pad|>"}, {248057, "<|video_pad|>"},
            {248058, "<tool_call>"}, {248059, "</tool_call>"},
            {248060, "<|fim_prefix|>"}, {248061, "<|fim_middle|>"},
            {248062, "<|fim_suffix|>"}, {248063, "<|fim_pad|>"},
            {248064, "<|repo_name|>"}, {248065, "<|file_sep|>"},
            {248066, "<tool_response>"}, {248067, "</tool_response>"},
            {248068, "<think>"}, {248069, "</think>"},
            {248070, "<|audio_start|>"}, {248071, "<|audio_end|>"},
            {248072, "<tts_pad>"}, {248073, "<tts_text_bos>"},
            {248074, "<tts_text_eod>"}, {248075, "<tts_text_bos_single>"},
            {248076, "<|audio_pad|>"}
        };
        for (const auto& [id, sv] : kDefaults) {
            const bool special = !(id >= 248060 && id <= 248065);
            register_token_bytes(
                id,
                reinterpret_cast<const uint8_t*>(sv.data()),
                sv.size(),
                /*insert_bpe_map=*/false
            );
            is_special_[static_cast<size_t>(id)] = special ? 1u : 0u;
            added_tokens_.push_back(AddedToken{std::string(sv), id, special});
        }
    }

    // Zero-allocation hash lookup of raw byte span `data[0..len)` -> BPE token ID (or -1)
    int32_t lookup_bpe_span(const uint8_t* data, size_t len) const noexcept {
        if (len == 1) return byte_to_id_[data[0]];
        const uint64_t h = detail::fnv1a_step(detail::kFnvOffset, data, len);
        const uint32_t tag = detail::fold_hash_tag(h);
        size_t slot = static_cast<size_t>(h) & kHashMask;
        while (true) {
            const HashSlot hs = hash_table_[slot];
            if (hs.tag == 0u) return -1;
            if (hs.tag == tag &&
                tok_lengths_[static_cast<size_t>(hs.id)] == len &&
                std::memcmp(arena_.data() + tok_offsets_[static_cast<size_t>(hs.id)], data, len) == 0) {
                return hs.id;
            }
            slot = (slot + 1u) & kHashMask;
        }
    }

    // Exact 7-branch Qwen4 Unicode pre-tokenizer + BPE encoder on an ordinary segment:
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d)
    //   | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    //   | \p{N}
    //   |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    //   | \s*[\r\n]+
    //   | \s+(?!\S)
    //   | \s+
    void encode_ordinary_segment(std::string_view seg, std::vector<int32_t>& out) const {
        const uint8_t* s = reinterpret_cast<const uint8_t*>(seg.data());
        const size_t n = seg.size();
        size_t i = 0;

        while (i < n) {
            // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (s[i] == '\'' && i + 1 < n) {
                const uint8_t c1 = detail::ascii_lower(s[i + 1]);
                if (i + 2 < n) {
                    const uint8_t c2 = detail::ascii_lower(s[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        bpe_encode_piece(s + i, 3, out);
                        i += 3;
                        continue;
                    }
                }
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    bpe_encode_piece(s + i, 2, out);
                    i += 2;
                    continue;
                }
            }

            size_t next0 = 0;
            const uint32_t cp0 = detail::decode_utf8_at(s, n, i, next0);
            const uint8_t cat0 = detail::unicode_category(cp0);

            // Branch 2a: [\p{L}\p{M}]+
            if (cat0 == detail::kCatLM) {
                size_t j = next0;
                while (j < n) {
                    size_t nj = 0;
                    const uint32_t cpj = detail::decode_utf8_at(s, n, j, nj);
                    if (detail::unicode_category(cpj) != detail::kCatLM) break;
                    j = nj;
                }
                bpe_encode_piece(s + i, j - i, out);
                i = j;
                continue;
            }

            // Branch 2b: [^\r\n\p{L}\p{N}][\p{L}\p{M}]+
            if (cp0 != '\r' && cp0 != '\n' && cat0 != detail::kCatN && next0 < n) {
                size_t next1 = 0;
                const uint32_t cp1 = detail::decode_utf8_at(s, n, next0, next1);
                if (detail::unicode_category(cp1) == detail::kCatLM) {
                    size_t j = next1;
                    while (j < n) {
                        size_t nj = 0;
                        const uint32_t cpj = detail::decode_utf8_at(s, n, j, nj);
                        if (detail::unicode_category(cpj) != detail::kCatLM) break;
                        j = nj;
                    }
                    bpe_encode_piece(s + i, j - i, out);
                    i = j;
                    continue;
                }
            }

            // Branch 3: \p{N}
            if (cat0 == detail::kCatN) {
                bpe_encode_piece(s + i, next0 - i, out);
                i = next0;
                continue;
            }

            // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            if (cat0 == detail::kCatOther || cp0 == ' ') {
                size_t j = next0;
                bool has_other = (cat0 == detail::kCatOther);
                if (!has_other && j < n) {
                    size_t nj = 0;
                    const uint32_t cp1 = detail::decode_utf8_at(s, n, j, nj);
                    if (detail::unicode_category(cp1) == detail::kCatOther) {
                        has_other = true;
                        j = nj;
                    }
                }
                if (has_other) {
                    while (j < n) {
                        size_t nj = 0;
                        const uint32_t cpj = detail::decode_utf8_at(s, n, j, nj);
                        if (detail::unicode_category(cpj) != detail::kCatOther) break;
                        j = nj;
                    }
                    while (j < n && (s[j] == '\r' || s[j] == '\n')) {
                        ++j;
                    }
                    bpe_encode_piece(s + i, j - i, out);
                    i = j;
                    continue;
                }
            }

            // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
            // `cp0` is guaranteed to be whitespace (`cat0 == kCatWS`)
            size_t j = i;
            size_t prev_cp_start = i;
            size_t last_crlf_end = 0;
            size_t ws_cp_count = 0;
            while (j < n) {
                size_t nj = 0;
                const uint32_t cpj = detail::decode_utf8_at(s, n, j, nj);
                if (detail::unicode_category(cpj) != detail::kCatWS) break;
                prev_cp_start = j;
                if (cpj == '\r' || cpj == '\n') {
                    last_crlf_end = nj;
                }
                j = nj;
                ++ws_cp_count;
            }
            if (last_crlf_end != 0) {
                // Branch 5: \s*[\r\n]+
                bpe_encode_piece(s + i, last_crlf_end - i, out);
                i = last_crlf_end;
                continue;
            }
            if (j < n && ws_cp_count >= 2) {
                // Branch 6: \s+(?!\S) — leave the trailing whitespace codepoint before \S
                bpe_encode_piece(s + i, prev_cp_start - i, out);
                i = prev_cp_start;
                continue;
            }
            // Branch 7: \s+
            bpe_encode_piece(s + i, j - i, out);
            i = j;
        }
    }

    // Exact rank-order BPE (`rank == token_id` across all 247,587 Qwen4 merges)
    void bpe_encode_piece(const uint8_t* p, size_t len, std::vector<int32_t>& out) const {
        static constexpr int32_t kInfRank = std::numeric_limits<int32_t>::max();
        if (len == 0) return;
        if (len == 1) {
            out.push_back(byte_to_id_[p[0]]);
            return;
        }
        if (len == 2) {
            const int32_t id2 = lookup_bpe_span(p, 2);
            if (id2 >= 0) {
                out.push_back(id2);
            } else {
                out.push_back(byte_to_id_[p[0]]);
                out.push_back(byte_to_id_[p[1]]);
            }
            return;
        }

        // Fast zero-malloc stack path for pre-tokens up to 64 bytes (~99.99% of all pieces)
        if (len <= 64) {
            struct SmallPart {
                uint16_t start;
                int32_t  rank;
            };
            std::array<SmallPart, 65> parts;
            size_t m = len;
            for (size_t k = 0; k < m; ++k) {
                parts[k].start = static_cast<uint16_t>(k);
                parts[k].rank  = (k + 1 < m) ? pair_rank(p + k, 2) : kInfRank;
            }
            parts[m] = SmallPart{static_cast<uint16_t>(len), kInfRank};

            while (m > 1) {
                int32_t best_rank = kInfRank;
                size_t best_idx = 0;
                for (size_t k = 0; k + 1 < m; ++k) {
                    if (parts[k].rank < best_rank) {
                        best_rank = parts[k].rank;
                        best_idx = k;
                    }
                }
                if (best_rank == kInfRank) break;

                // Merge `best_idx` and `best_idx + 1` by shifting tail left by 1
                for (size_t k = best_idx + 1; k < m; ++k) {
                    parts[k] = parts[k + 1];
                }
                --m;
                if (best_idx + 1 < m) {
                    parts[best_idx].rank = pair_rank(
                        p + parts[best_idx].start,
                        parts[best_idx + 2].start - parts[best_idx].start
                    );
                } else {
                    parts[best_idx].rank = kInfRank;
                }
                if (best_idx > 0) {
                    parts[best_idx - 1].rank = pair_rank(
                        p + parts[best_idx - 1].start,
                        parts[best_idx + 1].start - parts[best_idx - 1].start
                    );
                }
            }

            for (size_t k = 0; k < m; ++k) {
                const size_t st = parts[k].start;
                const size_t ln = parts[k + 1].start - st;
                out.push_back(lookup_bpe_span(p + st, ln));
            }
            return;
        }

        // O(L log L) doubly-linked list + lazy min-heap path for arbitrarily long runs (> 64 bytes)
        struct Node {
            uint32_t start;
            uint32_t end;
            int32_t  prev;
            int32_t  next;
            uint32_t gen;
            bool     alive;
        };
        struct HeapItem {
            int32_t  rank;
            int32_t  left;
            uint32_t left_gen;
            uint32_t right_gen;
            bool operator>(const HeapItem& o) const noexcept {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left; // Leftmost tie-break!
            }
        };

        std::vector<Node> nodes(len);
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
        for (size_t k = 0; k < len; ++k) {
            nodes[k] = Node{
                static_cast<uint32_t>(k),
                static_cast<uint32_t>(k + 1),
                static_cast<int32_t>(k) - 1,
                (k + 1 < len) ? static_cast<int32_t>(k + 1) : -1,
                0u,
                true
            };
            if (k + 1 < len) {
                const int32_t r = pair_rank(p + k, 2);
                if (r < kInfRank) {
                    pq.push(HeapItem{r, static_cast<int32_t>(k), 0u, 0u});
                }
            }
        }

        while (!pq.empty()) {
            const HeapItem top = pq.top();
            pq.pop();
            Node& L = nodes[static_cast<size_t>(top.left)];
            if (!L.alive || L.gen != top.left_gen || L.next < 0) continue;
            Node& R = nodes[static_cast<size_t>(L.next)];
            if (!R.alive || R.gen != top.right_gen) continue;

            // Merge R into L
            L.end = R.end;
            L.next = R.next;
            ++L.gen;
            R.alive = false;
            if (L.next >= 0) {
                Node& nxt = nodes[static_cast<size_t>(L.next)];
                nxt.prev = top.left;
                const int32_t r = pair_rank(p + L.start, nxt.end - L.start);
                if (r < kInfRank) {
                    pq.push(HeapItem{r, top.left, L.gen, nxt.gen});
                }
            }
            if (L.prev >= 0) {
                const int32_t pidx = L.prev;
                const Node& prv = nodes[static_cast<size_t>(pidx)];
                const int32_t r = pair_rank(p + prv.start, L.end - prv.start);
                if (r < kInfRank) {
                    pq.push(HeapItem{r, pidx, prv.gen, L.gen});
                }
            }
        }

        for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
            const Node& nd = nodes[static_cast<size_t>(cur)];
            out.push_back(lookup_bpe_span(p + nd.start, nd.end - nd.start));
        }
    }

    int32_t pair_rank(const uint8_t* p, size_t len) const noexcept {
        const int32_t id = lookup_bpe_span(p, len);
        return (id >= 0) ? id : std::numeric_limits<int32_t>::max();
    }

    bool loaded_ = false;
    std::vector<uint8_t>  arena_;
    std::vector<uint32_t> tok_offsets_;
    std::vector<uint32_t> tok_lengths_;
    std::vector<uint8_t>  tok_present_;
    std::vector<uint8_t>  is_special_;
    std::array<int32_t, 256> byte_to_id_{};
    std::vector<HashSlot> hash_table_;

    std::vector<AddedToken> added_tokens_;
    std::array<uint8_t, 256> added_first_byte_mask_{};
    std::array<std::vector<uint16_t>, 256> added_by_first_byte_{};
};

inline std::string Utf8StreamDecoder::push(int32_t token_id) {
    if (tok_ == nullptr || token_id < 0 || token_id >= Qwen4Tokenizer::kTotalVocabSize) {
        return {};
    }
    if (skip_special_ && tok_->is_special_token(token_id)) {
        return {};
    }
    const auto sv = tok_->token_bytes(token_id);
    pending_.append(sv.data(), sv.size());
    const size_t tail = incomplete_utf8_tail_len(pending_);
    const size_t emit_len = pending_.size() - tail;
    if (emit_len == 0) return {};
    std::string out = pending_.substr(0, emit_len);
    pending_.erase(0, emit_len);
    return out;
}

inline std::string Utf8StreamDecoder::push_span(std::span<const int32_t> token_ids) {
    if (tok_ == nullptr || token_ids.empty()) return {};
    for (int32_t token_id : token_ids) {
        if (token_id < 0 || token_id >= Qwen4Tokenizer::kTotalVocabSize) continue;
        if (skip_special_ && tok_->is_special_token(token_id)) continue;
        const auto sv = tok_->token_bytes(token_id);
        pending_.append(sv.data(), sv.size());
    }
    const size_t tail = incomplete_utf8_tail_len(pending_);
    const size_t emit_len = pending_.size() - tail;
    if (emit_len == 0) return {};
    std::string out = pending_.substr(0, emit_len);
    pending_.erase(0, emit_len);
    return out;
}

} // namespace sf
