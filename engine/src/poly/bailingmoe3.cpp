// src/poly/bailingmoe3.cpp - Alibaba Ling 3.0 / BailingMoE v3 (llama.cpp src/models/bailingmoe3.cpp).
#include "bailingmoe3.hpp"

#include "mmq.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace strata::poly {
namespace {

constexpr int kConv = 4;
constexpr int kAttnChunk = 8;
constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr size_t kScoreCap = size_t(64) << 20;   // 64 MiB attention score scratch ceiling

}  // namespace

void BailingMoe3::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_mla_ = n_kda_ = 0;
}

void BailingMoe3::load_geometry() {
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported bailingmoe3 model: ") + what);
    };

    n_ff_ = shape_i("feed_forward_length");
    n_head_ = shape_i("attention.head_count");
    kda_dim_ = shape_i("kda.head_dim");
    kda_lb_ = shape_f("kda.gate_lower_bound");
    if (const MetaValue* qr = find("attention.q_lora_rank")) q_rank_ = (int) qr->u;
    kv_rank_ = shape_i("attention.kv_lora_rank");
    mla_k_ = shape_i("attention.key_length_mla");
    mla_v_ = shape_i("attention.value_length_mla");
    n_rot_ = shape_i("rope.dimension_count");
    nope_dim_ = mla_k_ - n_rot_;
    kv_dim_ = kv_rank_ + n_rot_;
    d_inner_ = n_head_ * kda_dim_;

    if (const MetaValue* ws = find("expert_weights_scale")) w_scale_ = (float) ws->f;
    if (const MetaValue* wn = find("expert_weights_norm")) w_norm_ = wn->u != 0;

    const float rope_base = find("rope.freq_base") ? (float) find("rope.freq_base")->f : 10000.f;
    rope_ = Rope{};
    rope_.theta_scale = std::pow(rope_base, -2.f / (float) n_rot_);

    need(shape_i("ssm.conv_kernel") == kConv, "ssm.conv_kernel is not 4");
    const MetaValue* gating = find("expert_gating_func");
    need(!gating || gating->u == 2, "the expert gate is not a sigmoid");
    need(shape_i("expert_shared_count") == 1, "expert_shared_count is not 1");
    need(kda_dim_ > 0 && kda_dim_ % 32 == 0 && kda_dim_ <= 256, "kda.head_dim is not a multiple of 32 up to 256");
    need(nope_dim_ > 0 && n_rot_ > 0 && n_rot_ % 2 == 0, "invalid MLA nope/rope head dimensions");
    need(kv_dim_ % 4 == 0, "kv_lora_rank + rope.dimension_count must be a multiple of 4");

    clamp_exp_ = clamp_limits(find("swiglu_clamp_exp"), n_layer_);
    clamp_shexp_ = find("swiglu_clamp_shexp") ? clamp_limits(find("swiglu_clamp_shexp"), n_layer_) : clamp_exp_;
}

void BailingMoe3::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b, Want w = kAnyMat) {
        return upload(tensor(il, n), blk(il, n), a, b, w);
    };
    auto has = [&](const char* n) { return tensor(il, n) != nullptr; };

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    L.ffn_norm = f32("ffn_norm.weight", n_embd_);

    B.mla = has("attn_kv_a_mqa.weight");
    L.fixed = !B.mla;
    if (B.mla) {
        if (q_rank_ > 0) {
            B.q_a = mat("attn_q_a.weight", n_embd_, q_rank_);
            B.q_a_norm = f32("attn_q_a_norm.weight", q_rank_);
            B.q_b = mat("attn_q_b.weight", q_rank_, (int64_t) n_head_ * mla_k_);
        } else {
            B.wq_mla = mat("attn_q.weight", n_embd_, (int64_t) n_head_ * mla_k_);
        }
        B.kv_a = mat("attn_kv_a_mqa.weight", n_embd_, kv_dim_);
        B.kv_a_norm = f32("attn_kv_a_norm.weight", kv_rank_);
        B.k_b = mat("attn_k_b.weight", nope_dim_, (int64_t) kv_rank_ * n_head_, kFloatMat);
        B.v_b = mat("attn_v_b.weight", kv_rank_, (int64_t) mla_v_ * n_head_, kFloatMat);
        if (has("attn_gate.weight")) B.attn_gate = mat("attn_gate.weight", n_embd_, n_head_);
        B.wo = mat("attn_output.weight", (int64_t) n_head_ * mla_v_, n_embd_);
        ++n_mla_;
    } else {
        B.wq = mat("attn_q.weight", n_embd_, d_inner_);
        B.wk = mat("attn_k.weight", n_embd_, d_inner_);
        B.wv = mat("attn_v.weight", n_embd_, d_inner_);
        B.wo = mat("attn_output.weight", d_inner_, n_embd_);
        B.conv_q = f32("ssm_conv1d_q.weight", kConv, d_inner_);
        B.conv_k = f32("ssm_conv1d_k.weight", kConv, d_inner_);
        B.conv_v = f32("ssm_conv1d_v.weight", kConv, d_inner_);
        B.f_a = mat("ssm_f_a.weight", n_embd_, d_inner_);
        B.dt_b = f32("ssm_dt.bias", d_inner_);
        B.beta = mat("ssm_beta.weight", n_embd_, n_head_);
        const TensorInfo* a = tensor(il, "ssm_a");
        float first = 1.f;
        if (a && a->type == kTypeF32 && home(*a).payload(*a) >= sizeof(first))
            std::memcpy(&first, home(*a).data(*a), sizeof(first));
        float (*fix)(float) = nullptr;
        if (first > 0.f) fix = [](float v) { return -v; };
        const int64_t a0 = (a && a->shape.size() >= 2 && a->shape[0] == 1) ? 1 : n_head_;
        const int64_t a1 = (a0 == 1) ? n_head_ : 1;
        B.a = upload(a, blk(il, "ssm_a"), a0, a1, kF32, fix);
        B.g_a = mat("ssm_g_a.weight", n_embd_, d_inner_);
        B.o_norm = f32("ssm_norm.weight", kda_dim_);
        ++n_kda_;
    }

    if (!has("ffn_gate_inp.weight")) {
        B.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
        B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
        B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
        return;
    }
    load_moe(il);
    B.probs_b.assign((size_t) n_expert_, 0.f);
    if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
        if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
            throw std::runtime_error(b->name + " is " + shape_of(*b) + ", expected F32 [" +
                                     std::to_string(n_expert_) + "]");
        B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
        home(*b).payload(*b);
        std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
    }
}

int BailingMoe3::widest() const {
    return std::max({n_embd_, n_ff_, d_inner_, q_rank_, n_head_ * mla_k_, n_head_ * mla_v_, kv_dim_,
                     n_head_ * kv_rank_});
}

size_t BailingMoe3::recurrent_floats() const {
    return size_t(n_kda_) * (size_t(3) * d_inner_ * (kConv - 1) + size_t(n_head_) * kda_dim_ * kda_dim_);
}

void BailingMoe3::alloc_caches() {
    float* st = state_;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.mla) {
            B.lat = (uint16_t*) kv_alloc((size_t) kv_dim_ * sizeof(uint16_t), 1);
        } else {
            B.conv = st;
            st += size_t(3) * d_inner_ * (kConv - 1);
            B.s = st;
            st += size_t(n_head_) * kda_dim_ * kda_dim_;
        }
    }
}

void BailingMoe3::assign_scratch() {
    const size_t n = (size_t) rows_, d = n * d_inner_;
    proj_ = fbuf(4 * d);
    qkv_ = fbuf(3 * d);
    g1_ = fbuf(d);
    g2_ = fbuf(d);
    beta_ = fbuf(n * n_head_);
    gated_ = fbuf(d);

    t1_ = fbuf(n * std::max(1, q_rank_));
    qr_ = fbuf(n * std::max(1, q_rank_));
    q_all_ = fbuf(n * n_head_ * mla_k_);
    q_nope_ = fbuf(n * n_head_ * nope_dim_);
    q_abs_ = fbuf(n * n_head_ * kv_rank_);
    q_full_ = fbuf(n * n_head_ * kv_dim_);
    kv_all_ = fbuf(n * kv_dim_);
    kv_tmp_ = fbuf(n * kv_rank_);
    att_full_ = fbuf(n * n_head_ * kv_dim_);
    kqv_ = fbuf(n * n_head_ * kv_rank_);
    vout_ = fbuf(n * n_head_ * mla_v_);
    gate_ = fbuf(n * n_head_);

    const size_t min_decode = size_t(kAttnChunk) * n_head_ * (size_t) opt_.max_context;
    const size_t min_batch = size_t(rows_) * n_head_ * 64;
    score_floats_ = std::max(min_decode, std::min(kScoreCap / sizeof(float), std::max(min_decode, min_batch)));
    ascore_ = fbuf(score_floats_);
    awork_ = fbuf(n * n_head_ * (size_t(kv_dim_) + size_t(kv_dim_) / 2 + 3) + 1);
}

void BailingMoe3::save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.mla) return;
    const size_t n = size_t(3) * d_inner_ * (kConv - 1) + size_t(n_head_) * kda_dim_ * kda_dim_;
    ck(cudaMemcpyAsync(dst + (size_t) (B.conv - state_) * sizeof(float), B.conv, n * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "save bailingmoe3 state");
}

size_t BailingMoe3::card_row_bytes() const { return (size_t) n_mla_ * (size_t) kv_dim_ * sizeof(uint16_t); }

void BailingMoe3::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const size_t row = (size_t) kv_dim_ * sizeof(uint16_t);
    for (const Block& B : blocks_) {
        if (!B.mla || n == 0) continue;
        ck(cudaMemcpy(dst, (const uint8_t*) B.lat + (size_t) first * row, (size_t) n * row, cudaMemcpyDeviceToHost),
           "save rows");
        dst += (size_t) n * row;
    }
}

void BailingMoe3::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const size_t row = (size_t) kv_dim_ * sizeof(uint16_t);
    const size_t skip = (size_t) (first - from), all = (size_t) count;
    for (const Block& B : blocks_) {
        if (!B.mla || n == 0) continue;
        ck(cudaMemcpy((uint8_t*) B.lat + (size_t) first * row, src + skip * row, (size_t) n * row,
                      cudaMemcpyHostToDevice),
           "load rows");
        src += all * row;
    }
}

void BailingMoe3::kda(Block& B, int n) {
    const size_t d = (size_t) n * d_inner_;
    if (n == 1 && kernels::native_mmvq_supported((int) B.wq.type)) {
        // Fuse all KDA input projections that share xq_, shape (n_embd -> d_inner), and quant type into one slots launch.
        const Dev* devs[5] = {&B.wq, &B.wk, &B.wv, &B.f_a, &B.g_a};
        float* outs[5] = {proj_, proj_ + d, proj_ + 2 * d, g1_, g2_};
        kernels::MmvqSlots slots{};
        int count = 0;
        bool batched_mask[5] = {};
        const int t0 = (int) B.wq.type;
        for (int i = 0; i < 5; ++i) {
            if ((int) devs[i]->type == t0 && devs[i]->n_in == n_embd_ && devs[i]->n_out == d_inner_) {
                slots.w[count] = devs[i]->p;
                slots.x[count] = xq_;
                slots.y[count] = outs[i];
                batched_mask[i] = true;
                ++count;
            }
        }
        bool ok = count > 1 && kernels::native_mmvq_slots(t0, slots, count, n_embd_, d_inner_, st_);
        for (int i = 0; i < 5; ++i) {
            if (!ok || !batched_mask[i]) lin(*devs[i], xn_, outs[i], 1, xq_);
        }
    } else {
        lin(B.wq, xn_, proj_, n, xq_);
        lin(B.wk, xn_, proj_ + d, n, xq_);
        lin(B.wv, xn_, proj_ + 2 * d, n, xq_);
        lin(B.f_a, xn_, g1_, n, xq_);
        lin(B.g_a, xn_, g2_, n, xq_);
    }
    add_bias(fp(B.dt_b), g1_, d_inner_, n, st_);
    lin(B.beta, xn_, beta_, n, xq_);

    if (rows_of_) {
        float* one = proj_ + 3 * d;
        const size_t row = (size_t) d_inner_;
        for (int i = 0; i < n; ++i) {
            const int s = rows_of_[i].seq;
            for (int p = 0; p < 3; ++p)
                ck(cudaMemcpyAsync(one + p * row, proj_ + p * d + i * row, row * sizeof(float),
                                   cudaMemcpyDeviceToDevice, cs(st_)),
                   "kda rows");
            float* out = qkv_ + 3 * i * row;
            kda_conv(one, seq_state(s, B.conv), fp(B.conv_q), fp(B.conv_k), fp(B.conv_v), out, d_inner_, 1, st_);
            kda_step(out, g1_ + i * row, fp(B.a), beta_ + (size_t) i * n_head_, seq_state(s, B.s), g2_ + i * row,
                     fp(B.o_norm), gated_ + i * row, kda_dim_, n_head_, 1, kda_lb_, rms_eps_, st_);
        }
        lin(B.wo, gated_, ao_, n);
        return;
    }

    kda_conv(proj_, B.conv, fp(B.conv_q), fp(B.conv_k), fp(B.conv_v), qkv_, d_inner_, n, st_,
             snap_bits_ ? snap_at_ + (B.conv - state_) : nullptr, rec_n_, std::popcount(snap_bits_));
    kda_step(qkv_, g1_, fp(B.a), beta_, B.s, g2_, fp(B.o_norm), gated_, kda_dim_, n_head_, n, kda_lb_, rms_eps_, st_,
             snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_, std::popcount(snap_bits_));
    lin(B.wo, gated_, ao_, n);
}

void BailingMoe3::mla(Block& B, int64_t pos, int n) {
    if (rows_of_) {
        const Row* rows = std::exchange(rows_of_, nullptr);
        float *const xn = xn_, *const ao = ao_;
        void* const xq = xq_;
        const size_t q8 = kernels::native_q8_1_bytes(n_embd_);
        for (int i = 0; i < n; ++i) {
            const int s = rows[i].seq;
            Block one = B;
            one.lat = (uint16_t*) seq_buf(s, B.lat);
            xn_ = xn + (size_t) i * n_embd_;
            xq_ = (uint8_t*) xq + (size_t) i * q8;
            ao_ = ao + (size_t) i * n_embd_;
            mla(one, rows[i].pos, 1);
        }
        xn_ = xn;
        xq_ = xq;
        ao_ = ao;
        rows_of_ = rows;
        return;
    }

    // 1. Queries: q_a -> norm -> q_b -> [q_nope (128), rope(q_pe (64))] -> [k_b(q_nope) (512), q_pe (64)]
    if (q_rank_ > 0) {
        lin(B.q_a, xn_, t1_, n, xq_);
        rms_norm(t1_, fp(B.q_a_norm), qr_, q_rank_, n, rms_eps_, st_);
        lin(B.q_b, qr_, q_all_, n);
    } else {
        lin(B.wq_mla, xn_, q_all_, n, xq_);
    }
    dsv4_rope(q_all_, q_all_, mla_k_, n_head_, nope_dim_, n_rot_, rope_, pos, 1, n, false, rms_eps_, false, st_);

    const size_t nh = (size_t) n * n_head_;
    ck(cudaMemcpy2DAsync(q_nope_, (size_t) nope_dim_ * sizeof(float), q_all_, (size_t) mla_k_ * sizeof(float),
                         (size_t) nope_dim_ * sizeof(float), nh, cudaMemcpyDeviceToDevice, cs(st_)),
       "mla q_nope");
    lin(B.k_b, q_nope_, q_abs_, n, nullptr, kv_rank_);
    ck(cudaMemcpy2DAsync(q_full_, (size_t) kv_dim_ * sizeof(float), q_abs_, (size_t) kv_rank_ * sizeof(float),
                         (size_t) kv_rank_ * sizeof(float), nh, cudaMemcpyDeviceToDevice, cs(st_)),
       "mla q_abs pack");
    ck(cudaMemcpy2DAsync(q_full_ + kv_rank_, (size_t) kv_dim_ * sizeof(float), q_all_ + nope_dim_,
                         (size_t) mla_k_ * sizeof(float), (size_t) n_rot_ * sizeof(float), nh,
                         cudaMemcpyDeviceToDevice, cs(st_)),
       "mla q_pe pack");

    // 2. Latent KV: kv_a -> [rms_norm(kv_c (512)), rope(k_pe (64))] -> fp16 cache
    lin(B.kv_a, xn_, kv_all_, n, xq_);
    dsv4_rope(kv_all_, kv_all_, kv_dim_, 1, kv_rank_, n_rot_, rope_, pos, 1, n, false, rms_eps_, false, st_);
    if (n == 1) {
        rms_norm(kv_all_, fp(B.kv_a_norm), kv_all_, kv_rank_, 1, rms_eps_, st_);
    } else {
        ck(cudaMemcpy2DAsync(kv_tmp_, (size_t) kv_rank_ * sizeof(float), kv_all_, (size_t) kv_dim_ * sizeof(float),
                             (size_t) kv_rank_ * sizeof(float), (size_t) n, cudaMemcpyDeviceToDevice, cs(st_)),
           "mla kv_c extract");
        rms_norm(kv_tmp_, fp(B.kv_a_norm), kv_all_, kv_rank_, n, rms_eps_, st_, kv_dim_);
    }
    store_f16(kv_all_, B.lat, kv_dim_, pos, n, st_);

    // 3. Causal MQA attention over cached latents (dim = 576; first 512 dims of output are the weighted V latents)
    const float scale = 1.f / std::sqrt((float) mla_k_);
    if (n >= kStageRows)
        attend_batch(blas_, q_full_, B.lat, B.lat, pos, n, ascore_, score_floats_, awork_, att_full_, kv_dim_, n_head_,
                     1, scale, st_);
    else
        attend(q_full_, B.lat, B.lat, pos, n, ascore_, std::min(n, kAttnChunk), att_full_, kv_dim_, n_head_, 1, scale,
               st_);

    ck(cudaMemcpy2DAsync(kqv_, (size_t) kv_rank_ * sizeof(float), att_full_, (size_t) kv_dim_ * sizeof(float),
                         (size_t) kv_rank_ * sizeof(float), nh, cudaMemcpyDeviceToDevice, cs(st_)),
       "mla kqv slice");
    lin(B.v_b, kqv_, vout_, n, nullptr, mla_v_);

    if (B.attn_gate.p) {
        lin(B.attn_gate, xn_, gate_, n, xq_);
        mul_sigmoid(vout_, gate_, mla_v_, (int) nh, 1, true, st_);
    }
    lin(B.wo, vout_, ao_, n);
}

void BailingMoe3::dense_ffn(Block& B, int il, int n) {
    lin(B.ffn_gate, xn_, g_, n, xq_);
    lin(B.ffn_up, xn_, u_, n, xq_);
    swiglu_clamp(g_, u_, h_, n * n_ff_, clamp_shexp_[(size_t) il], st_);
    lin(B.ffn_down, h_, fo_, n);
}

int BailingMoe3::streams() const { return 1; }

void BailingMoe3::layer_tail(Layer&, int, int n) { axpy(fo_, 1.f, r_, n * n_embd_, true, st_); }

void BailingMoe3::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void BailingMoe3::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    rms_norm(r_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    if (B.mla) mla(B, pos_, n);
    else kda(B, n);
    axpy(ao_, 1.f, r_, n * n_embd_, true, st_);

    rms_norm(r_, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    if (!L.moe) {
        dense_ffn(B, il, n);
        axpy(fo_, 1.f, r_, n * n_embd_, true, st_);
    } else if (!batched(L, n)) {
        moe_router(L, n);
    }
}

void BailingMoe3::route(int il, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    const std::vector<float>& bias = blocks_[(size_t) il].probs_b;
    float* pick = probs + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        probs[e] = 1.f / (1.f + std::exp(-logits[e]));
        pick[e] = probs[e] + bias[(size_t) e];
    }
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.f;
    for (int k = 0; k < n_used_; ++k) w[k] = w[k] / denom * w_scale_;
}

bool BailingMoe3::route_card(int il, int n, int32_t* ids, float* w) {
    const Dev& b = blocks_[(size_t) il].probs_b_dev;
    route_rows(rl_, n_expert_, n_used_, n, 1, 1.f, b.p ? fp(b) : nullptr, nullptr, w_norm_, w_scale_, ids, w, st_);
    return true;
}

void BailingMoe3::moe_shared(const Layer& L, int il, int n) {
    bool fused = false;
    if (n == 1 && L.sh_gate.type == L.sh_up.type && L.sh_gate.n_out == L.sh_up.n_out &&
        kernels::native_mmvq_supported((int) L.sh_gate.type)) {
        kernels::MmvqSlots slots{};
        slots.w[0] = L.sh_gate.p;
        slots.w[1] = L.sh_up.p;
        slots.x[0] = slots.x[1] = xq_;
        slots.y[0] = g_;
        slots.y[1] = u_;
        fused = kernels::native_mmvq_slots((int) L.sh_gate.type, slots, 2, n_embd_, (int) L.sh_gate.n_out, st_);
    }
    if (!fused) {
        lin(L.sh_gate, xn_, g_, n, xq_);
        lin(L.sh_up, xn_, u_, n, xq_);
    }
    swiglu_clamp(g_, u_, h_, n * L.sh_gate.n_out, clamp_shexp_[(size_t) il], st_);
    lin(L.sh_down, h_, fo_, n);
}

}  // namespace strata::poly
