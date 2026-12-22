// src/poly/mamba2_test.cu - GPU parity test for Mamba-2 SSM kernels & ReLU^2 against FP64 CPU reference.
#include "strata/poly/kernels.hpp"
#include "runtime.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::poly;

namespace {

float frand(uint32_t& rng) {
    rng = rng * 1664525u + 1013904223u;
    return ((float) (rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

}  // namespace

int main() {
    constexpr int d_conv = 4;
    constexpr int d_state = 128;
    constexpr int n_head = 8;
    constexpr int head_dim = 16;
    constexpr int d_inner = n_head * head_dim;  // 128
    constexpr int n_group = 2;
    constexpr int bc_dim = n_group * d_state;   // 256
    constexpr int conv_dim = d_inner + 2 * bc_dim;  // 640
    constexpr int d_in_proj = d_inner + conv_dim + n_head;  // 776
    constexpr int rows = 7;
    constexpr float eps = 1e-5f;

    uint32_t rng = 0x9e3779b9u;
    std::vector<float> zx((size_t) rows * d_in_proj);
    std::vector<float> conv_w((size_t) conv_dim * d_conv);
    std::vector<float> conv_b(conv_dim);
    std::vector<float> dt_b(n_head), ssm_a(n_head), ssm_d(n_head), ssm_norm(d_inner);
    std::vector<float> conv_st0((size_t) conv_dim * (d_conv - 1));
    std::vector<float> ssm_st0((size_t) d_inner * d_state);

    for (auto& v : zx) v = frand(rng) * 0.5f;
    for (auto& v : conv_w) v = frand(rng) * 0.3f;
    for (auto& v : conv_b) v = frand(rng) * 0.2f;
    for (auto& v : dt_b) v = frand(rng) * 0.5f;
    for (auto& v : ssm_a) v = -std::fabs(frand(rng)) - 0.1f;
    for (auto& v : ssm_d) v = frand(rng) * 0.5f;
    for (auto& v : ssm_norm) v = 1.0f + frand(rng) * 0.2f;
    for (auto& v : conv_st0) v = frand(rng) * 0.2f;
    for (auto& v : ssm_st0) v = frand(rng) * 0.1f;

    // FP64 CPU reference
    std::vector<double> conv_st_ref(conv_st0.begin(), conv_st0.end());
    std::vector<double> ssm_st_ref(ssm_st0.begin(), ssm_st0.end());
    std::vector<double> xbc_ref((size_t) rows * conv_dim, 0.0);
    std::vector<double> y_ref((size_t) rows * d_inner, 0.0);
    const int past = d_conv - 1;
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < conv_dim; ++c) {
            double acc = conv_b[c];
            for (int k = 0; k < past; ++k) acc += conv_w[c * d_conv + k] * conv_st_ref[c * past + k];
            double cur = zx[t * d_in_proj + d_inner + c];
            acc += conv_w[c * d_conv + past] * cur;
            for (int k = 0; k + 1 < past; ++k) conv_st_ref[c * past + k] = conv_st_ref[c * past + k + 1];
            conv_st_ref[c * past + past - 1] = cur;
            xbc_ref[t * conv_dim + c] = acc / (1.0 + std::exp(-acc));
        }
        for (int h = 0; h < n_head; ++h) {
            const int g = h / (n_head / n_group);
            double dt_raw = zx[t * d_in_proj + d_inner + conv_dim + h] + dt_b[h];
            double dt_sp = (dt_raw <= 20.0) ? std::log1p(std::exp(dt_raw)) : dt_raw;
            double dA = std::exp(dt_sp * ssm_a[h]);
            for (int p = 0; p < head_dim; ++p) {
                double x_val = xbc_ref[t * conv_dim + h * head_dim + p];
                double sum = 0.0;
                for (int j = 0; j < d_state; ++j) {
                    size_t si = ((size_t) h * head_dim + p) * d_state + j;
                    double b_val = xbc_ref[t * conv_dim + d_inner + g * d_state + j];
                    double c_val = xbc_ref[t * conv_dim + d_inner + bc_dim + g * d_state + j];
                    ssm_st_ref[si] = ssm_st_ref[si] * dA + b_val * (x_val * dt_sp);
                    sum += ssm_st_ref[si] * c_val;
                }
                double z_val = zx[t * d_in_proj + h * head_dim + p];
                double y = sum + x_val * ssm_d[h];
                y_ref[t * d_inner + h * head_dim + p] = (z_val / (1.0 + std::exp(-z_val))) * y;
            }
        }
        const int gs = d_inner / n_group;
        for (int g = 0; g < n_group; ++g) {
            double sq = 0.0;
            for (int k = 0; k < gs; ++k) {
                double v = y_ref[t * d_inner + g * gs + k];
                sq += v * v;
            }
            double inv = 1.0 / std::sqrt(sq / gs + eps);
            for (int k = 0; k < gs; ++k)
                y_ref[t * d_inner + g * gs + k] *= inv * ssm_norm[g * gs + k];
        }
    }

    // GPU run
    auto alloc_up = [](const std::vector<float>& h) {
        float* d = nullptr;
        ck(cudaMalloc(&d, h.size() * sizeof(float)), "malloc");
        ck(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        return d;
    };
    float *d_zx = alloc_up(zx), *d_cw = alloc_up(conv_w), *d_cb = alloc_up(conv_b);
    float *d_dtb = alloc_up(dt_b), *d_a = alloc_up(ssm_a), *d_d = alloc_up(ssm_d), *d_nm = alloc_up(ssm_norm);
    float *d_cst = alloc_up(conv_st0), *d_sst = alloc_up(ssm_st0);
    float *d_xbc = nullptr, *d_y = nullptr;
    ck(cudaMalloc(&d_xbc, xbc_ref.size() * sizeof(float)), "malloc xbc");
    ck(cudaMalloc(&d_y, y_ref.size() * sizeof(float)), "malloc y");

    mamba2_conv_silu(d_zx, d_cst, d_cw, d_cb, d_xbc, d_inner, conv_dim, d_conv, n_head, rows, nullptr);
    mamba2_scan_gate_norm(d_zx, d_xbc, d_dtb, d_a, d_d, d_nm, d_sst, d_y,
                          d_inner, conv_dim, d_state, n_head, n_group, rows, eps, nullptr);
    ck(cudaDeviceSynchronize(), "sync");

    std::vector<float> y_gpu(y_ref.size()), sst_gpu(ssm_st_ref.size());
    ck(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y");
    ck(cudaMemcpy(sst_gpu.data(), d_sst, sst_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h sst");

    double max_y = 0.0, max_s = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) max_y = std::max(max_y, std::fabs(y_gpu[i] - y_ref[i]));
    for (size_t i = 0; i < ssm_st_ref.size(); ++i) max_s = std::max(max_s, std::fabs(sst_gpu[i] - ssm_st_ref[i]));

    // Also test relu2_rows
    std::vector<float> r_in(1024);
    for (auto& v : r_in) v = frand(rng) * 3.0f;
    float *d_rin = alloc_up(r_in), *d_rout = nullptr;
    ck(cudaMalloc(&d_rout, r_in.size() * sizeof(float)), "malloc rout");
    relu2_rows(d_rin, d_rout, 256, 4, nullptr);
    ck(cudaDeviceSynchronize(), "sync relu2");
    std::vector<float> r_out(1024);
    ck(cudaMemcpy(r_out.data(), d_rout, r_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h rout");
    double max_r = 0.0;
    for (size_t i = 0; i < r_in.size(); ++i) {
        double v = std::max(0.0, (double) r_in[i]);
        max_r = std::max(max_r, std::fabs(r_out[i] - v * v));
    }

    std::printf("mamba2_test: max_y_err=%.3e max_state_err=%.3e max_relu2_err=%.3e\n", max_y, max_s, max_r);
    if (max_y > 1e-4 || max_s > 1e-4 || max_r > 1e-5) {
        std::fprintf(stderr, "FAIL\n");
        return 1;
    }
    std::printf("mamba2_test: PASS\n");
    return 0;
}
