#include "strata/prefill/stage_policy.hpp"
#include <cstdio>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (0)
int main() {
    using namespace strata::prefill::stage_policy;
    CHECK(enabled("1", true, true, nullptr, nullptr, nullptr, nullptr));
    CHECK(!enabled(nullptr, true, true, nullptr, nullptr, nullptr, nullptr));
    CHECK(!enabled("10", true, true, nullptr, nullptr, nullptr, nullptr));
    CHECK(!enabled("1", false, true, nullptr, nullptr, nullptr, nullptr));
    CHECK(!enabled("1", true, false, nullptr, nullptr, nullptr, nullptr));
    for (int i=0;i<4;++i) {
        const char* v[4]{};
        v[i]="0";
        CHECK(!enabled("1", true, true, v[0], v[1], v[2], v[3]));
    }
    CHECK(!medium(false,250,250,128,32));
    CHECK(!medium(true,127,127,128,32));
    CHECK(medium(true,128,128,32,8));
    CHECK(medium(true,246,246,128,32));
    CHECK(medium(true,512,512,128,32));
    CHECK(!medium(true,513,513,128,32));
    CHECK(!medium(true,6285,246,128,32));
    CHECK(!medium(true,246,246,31,32));
    CHECK(!medium(true,246,246,128,7));
    return 0;
}
