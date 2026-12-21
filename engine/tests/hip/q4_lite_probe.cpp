// Single-device q4_lite diagnostic. Run twice with STRATA_Q4_COMPACT=0/1,
// STRATA_ATTN_LANECELL=1 STRATA_AUDIT_LOGITS=1; compare the printed fingerprints.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/fewrows.hpp"
#include "strata/prefill/kernels.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t s) {
    if (s != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(s)); std::exit(2); }
}
template<class T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    check(cudaMalloc((void**)&d, v.size()*sizeof(T)));
    check(cudaMemcpy(d, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
// Exercise the exact singleton and batched plan ABIs, including a nonzero
// destination base, uneven group sizes and the full 8 x 24 scratch bound.
static void check_few(int type) {
    using namespace strata::kernels;
    using namespace strata::prefill;
    constexpr int n = 2048, ff = 512, base = 7, cap = 192;
    const auto layout = native_expert_layout(type, type, n, ff);
    std::vector<uint8_t> w(layout.bytes*8);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t(i*43+i/17);
    for (size_t i = 0; i < w.size(); i += type == 16 ? 66 : 82) { w[i] = 0; w[i+1] = 0x10; }
    auto* weights = upload(w);
    std::vector<float> x(24*n);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i*17%109)-54)/53;
    auto* dx = upload(x);
    auto* xq = upload(std::vector<uint8_t>(24*n/32*36));
    quantize_q8_1_rows(dx, 24, n, xq, nullptr);
    auto* scratch = upload(std::vector<uint8_t>(native_expert_scratch_bytes(cap,ff)));
    auto* plan = upload(std::vector<FewPlan>(1));
    auto* rec = reinterpret_cast<uint8_t*>(plan);
    std::vector<int32_t> tokens(cap);
    for (int i = 0; i < cap; ++i) tokens[i] = i%24;
    auto* tok = upload(tokens);
    std::vector<float> y((cap+base)*n), ref;
    auto* out = upload(y);
    for (int rows : {1, 0, 24}) {
        auto launch = [&](int width) {
            int pos = 0;
            for (int j = 0; j < 8; j += width) {
                FewBatch b{};
                for (int k = j; k < j+width; ++k)
                    if (!b.add(weights+k*layout.bytes, rows ? rows : k+1, base+pos+b.start[b.count], base+pos)) std::exit(10);
                int total = b.start[width];
                if (width == 1) {
                    fewrows_record(rec,weights+j*layout.bytes,total,base+pos,nullptr);
                    native_expert_grouped(layout,(const unsigned long long*)rec,(const int32_t*)(rec+8),
                        (const int32_t*)(rec+16),(const int32_t*)(rec+24),tok+pos,1,total,xq,scratch,out,nullptr,1);
                } else {
                    fewrows_plan(plan,b,base+pos,nullptr);
                    native_expert_grouped(layout,plan->batch.ptr,plan->batch.start,&plan->batch.count,
                        plan->dst,tok+pos,width,total,xq,scratch,out,nullptr,width);
                }
                pos += total;
            }
        };
        for (int width : {1,4,8}) {
            check(cudaMemset(out,0,y.size()*4));
            launch(width);
            check(cudaMemcpy(y.data(),out,y.size()*4,cudaMemcpyDeviceToHost));
            for (float v : y) if (!std::isfinite(v)) std::exit(11);
            if (width == 1) ref = y;
            else if (std::memcmp(y.data(),ref.data(),y.size()*4)) std::exit(12);
            if (rows == 1 && std::getenv("STRATA_PROBE_TIME")) {
                cudaEvent_t first{}, last{};
                check(cudaEventCreate(&first)); check(cudaEventCreate(&last));
                float ms[7];
                for (auto& t : ms) {
                    check(cudaEventRecord(first,nullptr));
                    launch(width);
                    check(cudaEventRecord(last,nullptr)); check(cudaEventSynchronize(last));
                    check(cudaEventElapsedTime(&t,first,last));
                }
                std::sort(ms,ms+7);
                std::fprintf(stderr,"GU/down type %d width %d %.2f us/blob\n",type,width,ms[3]*125);
                check(cudaEventDestroy(first)); check(cudaEventDestroy(last));
            }
        }
    }
    for (void* dev : std::vector<void*>{weights,dx,xq,scratch,plan,tok,out}) check(cudaFree(dev));
}

static void time_gdn() {
    using namespace strata::kernels;
    constexpr int S = 128, hv = 32, hk = strata::core::kCompiledGeometry.ssm_k_heads;
    constexpr int width = S * hv, conv = 2 * S * hk + width;
    auto buffer = [](int count, float v) { return upload(std::vector<float>(count, v)); };
    auto* state = buffer(width*S, .01f);
    auto* h = buffer(conv*4, .02f);
    auto* z = buffer(width*4, .1f);
    auto* y = buffer(width*4, 0);
    auto* gate = buffer(hv*4, -.02f);
    auto* beta = buffer(hv*4, .2f);
    auto* gamma = buffer(S, 1);
    cudaEvent_t begin{}, end{};
    check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
    for (int t : {1,2,3,4}) {
        float ms[11];
        for (float& v : ms) {
            check(cudaEventRecord(begin, nullptr));
            for (int i = 0; i < 32; ++i)
                gdn_step_norm_multi(state, h, conv, gate, beta, z, gamma, 1e-6f, y, hk, hv, t, nullptr, nullptr);
            check(cudaEventRecord(end, nullptr)); check(cudaEventSynchronize(end));
            check(cudaEventElapsedTime(&v, begin, end));
        }
        std::sort(ms,ms+11);
        std::fprintf(stderr,"GDN T=%d %.2f us/call\n",t,ms[5]*1000/32);
    }
    check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
}

int main() {
    using namespace strata::kernels;
    using namespace strata::prefill;
    const auto s = qsa_real_shapes();
    if (s.n_head != 16 || s.n_head_kv != 2 || s.head_dim != 256) return 77;
    if (std::getenv("STRATA_PROBE_GDN")) time_gdn();
    check_few(16);
    check_few(22);
    std::vector<float> raw{1,2,3,4,5,NAN,-INFINITY,8};
    auto* d = upload(raw);
    audit_head(d, 2, 4, false, nullptr);
    audit_head(d, 1, 4, true, nullptr);
    HeadAudit counts{};
    if (!audit_read(counts) || counts.target != 2 || counts.draft != 1 || counts.bad != 2) return 3;
    FewBatch b{};
    for (int i = 0; i < 8; ++i)
        if (!b.add(d, 24, 7 + i * 24, 7)) return 4;
    FewPlan h{};
    auto* plan = upload(std::vector<FewPlan>(1));
    fewrows_plan(plan, b, 7, nullptr);
    check(cudaMemcpy(&h, plan, sizeof(h), cudaMemcpyDeviceToHost));
    if (h.batch.count != 8) return 5;
    for (int i = 0; i < 8; ++i)
        if (h.batch.ptr[i] != b.ptr[i] || h.batch.start[i+1] != (i+1)*24) return 6;
    for (int i = 0; i < 192; ++i) if (h.dst[i] != 7+i) return 7;
    constexpr int cap = 256;
    std::vector<float> q(16*256), y(q.size());
    std::vector<int32_t> pages(cap/4), ids(cap), step(kStepCount);
    std::vector<uint8_t> kv(cap*2*144);
    for (size_t i = 0; i < q.size(); ++i) q[i] = float(int(i*17%109)-54)/53;
    for (int i = 0; i < cap; ++i) ids[i] = i*37%cap;
    for (int i = 0; i < cap/4; ++i) pages[i] = i%7 == 4 ? -1 : i;
    for (size_t i = 0; i < kv.size(); ++i)
        kv[i] = i%18 == 0 ? 0 : i%18 == 1 ? 0x30 : uint8_t(i*13+i/51);
    QsaAttnPools p{};
    p.k_q4 = p.v_q4 = upload(kv);
    p.page_table = upload(pages);
    auto* dq = upload(q);
    auto* dy = upload(y);
    auto* di = upload(ids);
    auto* ds = upload(step);
    auto* scratch = upload(std::vector<float>(qsa_decode_attn_scratch_floats(cap, s)));
    for (int n : {1,31,32,63,64,65,127,255,256}) {
        step[kStepWidth] = n;
        check(cudaMemcpy(ds,step.data(),step.size()*4,cudaMemcpyHostToDevice));
        qsa_decode_attn_batch(dq,p,di,ds,cap,s,scratch,dy,1,nullptr);
        check(cudaMemcpy(y.data(),dy,y.size()*4,cudaMemcpyDeviceToHost));
        uint64_t hash = 14695981039346656037ull;
        for (float v : y) {
            if (!std::isfinite(v)) return 8;
            uint32_t bits;
            std::memcpy(&bits,&v,4);
            hash = (hash ^ bits) * 1099511628211ull;
        }
        std::printf("%d %016llx\n", n, (unsigned long long) hash);
        if (n == 256 && std::getenv("STRATA_PROBE_TIME")) {
            cudaEvent_t start{}, end{};
            check(cudaEventCreate(&start)); check(cudaEventCreate(&end));
            float ms[11];
            for (float& x : ms) {
                check(cudaEventRecord(start, nullptr));
                for (int i = 0; i < 64; ++i)
                    qsa_decode_attn_batch(dq,p,di,ds,cap,s,scratch,dy,1,nullptr);
                check(cudaEventRecord(end, nullptr)); check(cudaEventSynchronize(end));
                check(cudaEventElapsedTime(&x,start,end));
            }
            std::sort(ms,ms+11);
            std::fprintf(stderr,"256 cells %.2f us/call\n", ms[5]*1000/64);
            check(cudaEventDestroy(start)); check(cudaEventDestroy(end));
        }
    }
}
