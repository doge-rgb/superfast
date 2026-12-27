#include "src/sf_device_layout.h"
int main() { @autoreleasepool {
    std::string err;
    if (!sf::check_device_layout(MTLCreateSystemDefaultDevice(), &err, true)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    return 0;
}}
