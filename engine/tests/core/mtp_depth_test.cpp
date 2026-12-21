#include "strata/core/mtp_depth.hpp"
#include <cassert>
int main() {
    using strata::core::mtp_depth;
    assert(mtp_depth(nullptr, nullptr, true) == 1);
    assert(mtp_depth(nullptr, nullptr, false) == 0);
    assert(mtp_depth(nullptr, "2", true) == 2);
    assert(mtp_depth(nullptr, "4", true) == 4);
    assert(mtp_depth(nullptr, "48", true) == 1);
    assert(mtp_depth("1", "4", true) == 1);
    assert(mtp_depth("0", "4", true) == 0);
}
