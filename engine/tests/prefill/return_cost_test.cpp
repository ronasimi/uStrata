#include "strata/prefill/return_cost.hpp"
#include <cassert>
int main() {
    using namespace strata::prefill;
    std::vector<std::pair<int32_t,int32_t>> c{{1,0},{1,1},{8,2},{9,3}};
    assert(return_cost_cap(c, 0, 10, 8, 1, 1, 1) == 0);
    assert(return_cost_cap(c, 4, 10, 8, 1, 1, 0) == 4);
    assert(return_cost_cap(c, 4, 10, 8, .1, 1, .01) == 4);
    assert(return_cost_cap(c, 4, 10, 8, .1, 1, .2) == 2);
    assert(return_cost_cap(c, 4, 10, 8, .1, 1, 5) == 1);
    assert(share_work(2, 9, 8) == 3.125);
}
