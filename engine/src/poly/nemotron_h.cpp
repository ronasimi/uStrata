// src/poly/nemotron_h.cpp - NVIDIA Nemotron-H MoE hybrid (llama.cpp architecture "nemotron_h_moe").
// Reference: llama.cpp src/models/nemotron-h.cpp and src/models/mamba-base.cpp.
#include "nemotron_h.hpp"

#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr size_t kScoreFloats = size_t(16) << 20;
constexpr size_t kQ8WorkRows = 2048;

}  // namespace

void NemotronH::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_mamba_ = n_attn_ = 0;
}

void NemotronH::load_geometry() {
    load_shape();
    relu2_ = true;
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported nemotron_h_moe model: ") + what);
    };

    n_head_ = shape_i("attention.head_count");
    const MetaValue* kl = find("attention.key_length");
    head_dim_ = kl ? (int) kl->u : (n_embd_ / n_head_);
    need(n_head_ > 0 && n_head_ <= 256 && head_dim_ > 0 && head_dim_ <= 256, "bad attention head geometry");

    const MetaValue* kv = find("attention.head_count_kv");
    need(kv && kv->type == MetaType::ARRAY && (int) kv->items.size() >= n_layer_,
         "attention.head_count_kv array missing");
    kv_heads_.assign((size_t) n_layer_, 0);
    for (int il = 0; il < n_layer_; ++il) {
        const int h = (int) kv->items[(size_t) il].u;
        need(h == 0 || (n_head_ % h == 0), "kv heads do not divide query heads");
        need(h == 0 || n_kv_ == 0 || h == n_kv_, "attention layers have differing kv head counts");
        if (h) n_kv_ = h;
        kv_heads_[(size_t) il] = h;
    }
    need(n_kv_ > 0, "no attention layer");
    need(!q8() || (n_kv_ * head_dim_) % 32 == 0, "--kv q8_0 needs n_kv * head_dim multiple of 32");

    const MetaValue* ffl = find("feed_forward_length");
    need(ffl && ffl->type == MetaType::ARRAY && (int) ffl->items.size() >= n_layer_,
         "feed_forward_length array missing");
    ff_lens_.assign((size_t) n_layer_, 0);
    for (int il = 0; il < n_layer_; ++il) ff_lens_[(size_t) il] = (int) ffl->items[(size_t) il].u;

    d_conv_ = shape_i("ssm.conv_kernel");
    d_state_ = shape_i("ssm.state_size");
    d_inner_ = shape_i("ssm.inner_size");
    n_ssm_head_ = shape_i("ssm.time_step_rank");
    n_group_ = shape_i("ssm.group_count");
    need(d_conv_ >= 2 && d_conv_ <= 4, "ssm.conv_kernel must be 2..4");
    need(d_state_ > 0 && d_state_ <= 256, "ssm.state_size must be 1..256");
    need(n_ssm_head_ > 0 && d_inner_ % n_ssm_head_ == 0, "ssm.inner_size not divisible by time_step_rank");
    need(n_group_ > 0 && n_ssm_head_ % n_group_ == 0 && d_inner_ % n_group_ == 0, "bad ssm.group_count");
    conv_dim_ = d_inner_ + 2 * n_group_ * d_state_;
    d_in_proj_ = d_inner_ + conv_dim_ + n_ssm_head_;

    const MetaValue* norm = find("expert_weights_norm");
    w_norm_ = norm ? norm->u != 0 : true;
    const MetaValue* scale = find("expert_weights_scale");
    w_scale_ = scale ? (float) scale->num() : 1.f;

    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
}

void NemotronH::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    L.fixed = true;

    if (kv_heads_[(size_t) il] > 0) {
        B.kind = Kind::kAttn;
        B.wq = mat("attn_q.weight", n_embd_, (int64_t) n_head_ * head_dim_);
        B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wo = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
        ++n_attn_;
        return;
    }

    if (ff_lens_[(size_t) il] == 0) {
        B.kind = Kind::kMamba;
        B.ssm_in = mat("ssm_in.weight", n_embd_, d_in_proj_);
        B.ssm_out = mat("ssm_out.weight", d_inner_, n_embd_);
        B.ssm_conv_w = f32("ssm_conv1d.weight", d_conv_, conv_dim_);
        if (tensor(il, "ssm_conv1d.bias")) B.ssm_conv_b = f32("ssm_conv1d.bias", conv_dim_);
        B.ssm_dt_b = f32("ssm_dt.bias", n_ssm_head_);
        B.ssm_a = f32("ssm_a", 1, n_ssm_head_);
        B.ssm_d = f32("ssm_d", 1, n_ssm_head_);
        if (tensor(il, "ssm_norm.weight")) B.ssm_norm = f32("ssm_norm.weight", d_inner_ / n_group_, n_group_);
        ++n_mamba_;
        return;
    }

    B.kind = Kind::kMoe;
    load_moe(il, true);
    B.probs_b.assign((size_t) n_expert_, 0.f);
    const TensorInfo* b = tensor(il, "exp_probs_b.bias");
    if (!b) b = tensor(il, "exp_probs_b");
    if (b) {
        if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
            throw std::runtime_error(b->name + " is " + shape_of(*b) + ", expected F32 [" + std::to_string(n_expert_) + "]");
        home(*b).payload(*b);
        std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
        B.probs_b_dev = upload(b, b->name, n_expert_, 1, kF32);
    }
}

size_t NemotronH::recurrent_floats() const { return size_t(n_mamba_) * mamba_state_floats(); }

int NemotronH::widest() const { return std::max({n_head_ * head_dim_, d_in_proj_, d_inner_}); }

void NemotronH::alloc_caches() {
    const size_t row = (size_t) n_kv_ * head_dim_;
    const size_t scales = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    if (q8()) std::fprintf(stderr, "strata-poly: q8_0 KV cache: %zu bytes a row\n", row + scales);
    float* st = state_;
    const size_t conv_floats = size_t(d_conv_ - 1) * conv_dim_;
    const size_t ssm_floats = size_t(d_inner_) * d_state_;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.kind == Kind::kAttn) {
            if (q8()) {
                B.k_codes = (int8_t*) kv_alloc(row, 1);
                B.k_scales = (uint16_t*) kv_alloc(scales, 1);
                B.v_codes = (int8_t*) kv_alloc(row, 1);
                B.v_scales = (uint16_t*) kv_alloc(scales, 1);
            } else {
                B.keys = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
                B.vals = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
            }
        } else if (B.kind == Kind::kMamba) {
            B.conv_state = st;
            st += conv_floats;
            B.ssm_state = st;
            st += ssm_floats;
        }
    }
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1, (size_t) rows_);
}

void NemotronH::assign_scratch() {
    const size_t n = (size_t) rows_;
    const size_t heads = n * n_head_ * head_dim_;
    const size_t kv = n * n_kv_ * head_dim_;
    proj_ = fbuf(n * d_in_proj_);
    xbc_ = fbuf(n * conv_dim_);
    ssm_y_ = fbuf(n * d_inner_);
    q_ = fbuf(heads);
    k_ = fbuf(kv);
    v_ = fbuf(kv);
    att_ = fbuf(heads);
    score_n_ = std::max((size_t) chunk_ * n_head_ * opt_.max_context,
                        attend_split_floats(chunk_, n_head_, opt_.max_context, head_dim_));
    score_ = fbuf(score_n_);
    if (rows_ >= kStageRows) awork_ = fbuf(heads + heads / 2 + 1 + 3 * n * n_head_);
    if (rows_ >= kStageRows && q8()) {
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
}

void NemotronH::save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.kind != Kind::kMamba || !B.conv_state) return;
    ck(cudaMemcpyAsync(dst + (size_t) (B.conv_state - state_) * sizeof(float), B.conv_state,
                       mamba_state_floats() * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "save mamba state");
}

size_t NemotronH::card_row_bytes() const {
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (q8() ? 1 : sizeof(uint16_t));
    const size_t scale_row = q8() ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    return (size_t) n_attn_ * 2 * (code_row + scale_row);
}

void NemotronH::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: outside context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (q8() ? 1 : sizeof(uint16_t));
    const size_t scale_row = q8() ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    const size_t at_c = (size_t) first * code_row, at_s = (size_t) first * scale_row;
    const size_t n_c = (size_t) n * code_row, n_s = (size_t) n * scale_row;
    for (const Block& B : blocks_) {
        if (B.kind != Kind::kAttn || n == 0 || !(q8() ? B.k_codes != nullptr : B.keys != nullptr)) continue;
        if (q8()) {
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_codes + at_c, n_c, cudaMemcpyDeviceToHost), "save rows");
            dst += n_c;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_codes + at_c, n_c, cudaMemcpyDeviceToHost), "save rows");
            dst += n_c;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
            continue;
        }
        for (const uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy(dst, (const uint8_t*) cache + at_c, n_c, cudaMemcpyDeviceToHost), "save rows");
            dst += n_c;
        }
    }
}

void NemotronH::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: outside saved range");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (q8() ? 1 : sizeof(uint16_t));
    const size_t scale_row = q8() ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    const size_t at_c = (size_t) first * code_row, at_s = (size_t) first * scale_row;
    const size_t n_c = (size_t) n * code_row, n_s = (size_t) n * scale_row;
    const size_t sk_c = (size_t) (first - from) * code_row, sk_s = (size_t) (first - from) * scale_row;
    const size_t all_c = (size_t) count * code_row, all_s = (size_t) count * scale_row;
    for (const Block& B : blocks_) {
        if (B.kind != Kind::kAttn || n == 0 || !(q8() ? B.k_codes != nullptr : B.keys != nullptr)) continue;
        if (q8()) {
            ck(cudaMemcpy((uint8_t*) B.k_codes + at_c, src + sk_c, n_c, cudaMemcpyHostToDevice), "load rows");
            src += all_c;
            ck(cudaMemcpy((uint8_t*) B.k_scales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
            ck(cudaMemcpy((uint8_t*) B.v_codes + at_c, src + sk_c, n_c, cudaMemcpyHostToDevice), "load rows");
            src += all_c;
            ck(cudaMemcpy((uint8_t*) B.v_scales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
            continue;
        }
        for (uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy((uint8_t*) cache + at_c, src + sk_c, n_c, cudaMemcpyHostToDevice), "load rows");
            src += all_c;
        }
    }
}

void NemotronH::mamba(Block& B, int n) {
    lin(B.ssm_in, xn_, proj_, n, xq_);
    const int n_snap = snap_bits_ ? __builtin_popcount(snap_bits_) : 0;
    float* snap_conv = n_snap > 0 ? snap_at_ + (B.conv_state - state_) : nullptr;
    float* snap_ssm = n_snap > 0 ? snap_at_ + (B.ssm_state - state_) : nullptr;
    mamba2_conv_silu(proj_, B.conv_state, fp(B.ssm_conv_w), B.ssm_conv_b.p ? fp(B.ssm_conv_b) : nullptr, xbc_,
                     d_inner_, conv_dim_, d_conv_, n_ssm_head_, n, st_, snap_conv, rec_n_, n_snap);
    mamba2_scan_gate_norm(proj_, xbc_, fp(B.ssm_dt_b), fp(B.ssm_a), fp(B.ssm_d),
                          B.ssm_norm.p ? fp(B.ssm_norm) : nullptr, B.ssm_state, ssm_y_,
                          d_inner_, conv_dim_, d_state_, n_ssm_head_, n_group_, n, rms_eps_, st_,
                          snap_ssm, rec_n_, n_snap);
    lin(B.ssm_out, ssm_y_, ao_, n);
}

void NemotronH::attn(Block& B, int64_t pos, int n) {
    const long long* at = recording_ ? at_ : nullptr;
    lin(B.wq, xn_, q_, n, xq_);
    lin(B.wk, xn_, k_, n, xq_);
    lin(B.wv, xn_, v_, n, xq_);
    const bool is_q8 = q8();
    if (is_q8) {
        const int width = n_kv_ * head_dim_;
        if (at) {
            store_q8_at(k_, B.k_codes, B.k_scales, width, at, n, 0, st_);
            store_q8_at(v_, B.v_codes, B.v_scales, width, at, n, 0, st_);
        } else {
            store_q8(k_, B.k_codes, B.k_scales, width, pos, n, st_);
            store_q8(v_, B.v_codes, B.v_scales, width, pos, n, st_);
        }
    } else if (at) {
        store_f16_at(k_, B.keys, n_kv_ * head_dim_, at, n, 0, st_);
        store_f16_at(v_, B.vals, n_kv_ * head_dim_, at, n, 0, st_);
    } else {
        store_f16(k_, B.keys, n_kv_ * head_dim_, pos, n, st_);
        store_f16(v_, B.vals, n_kv_ * head_dim_, pos, n, st_);
    }
    const float scale = 1.f / std::sqrt((float) head_dim_);
    const Kvq8 kq = is_q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{},
                vq = is_q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{};
    if (n >= kStageRows) {
        uint16_t* kw = is_q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = is_q8 ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q_, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_,
                     (size_t) chunk_ * n_head_ * opt_.max_context, awork_, att_, head_dim_, n_head_, n_kv_, scale, st_,
                     0, 0, false, kq, vq, kw, vw, is_q8 ? work_halves_ : 0);
    } else {
        attend(q_, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_,
               n_kv_, scale, st_, 0, 0, false, at, at ? room(n) : 0, score_n_, kq, vq);
    }
    lin(B.wo, att_, ao_, n);
}

int NemotronH::head_key(int il, int n) const { return blocks_[(size_t) il].kind == Kind::kAttn ? room_key(n) : 0; }

void NemotronH::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    const int threads = sum_threads(n_embd_);
    kernels::native_add_rms_norm_q8_1(r_, nullptr, fp(L.attn_norm), xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
    if (B.kind == Kind::kMamba) {
        mamba(B, n);
        axpy(ao_, 1.f, r_, n * n_embd_, true, st_);
    } else if (B.kind == Kind::kAttn) {
        attn(B, pos_, n);
        axpy(ao_, 1.f, r_, n * n_embd_, true, st_);
    } else if (!batched(L, n)) {
        moe_router(L, n);
    }
}

void NemotronH::layer_tail(Layer&, int, int n) { axpy(fo_, 1.f, r_, n * n_embd_, true, st_); }

void NemotronH::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void NemotronH::route(int il, const float* logits, int32_t, int* ids, float* w, float* probs) const {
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
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.f) w[k] *= w_scale_;
    }
}

bool NemotronH::route_card(int il, int n, int32_t* ids, float* w) {
    const Block& B = blocks_[(size_t) il];
    route_rows(rl_, n_expert_, n_used_, n, 1, 1.f, B.probs_b_dev.p ? fp(B.probs_b_dev) : nullptr, nullptr,
               w_norm_, w_scale_, ids, w, st_);
    return true;
}

void NemotronH::moe_shared(const Layer& L, int, int n) {
    lin(L.sh_up, xn_, u_, n, xq_);
    relu2_rows(u_, h_, n_ff_shexp_, n, st_);
    lin(L.sh_down, h_, fo_, n);
}

}  // namespace strata::poly
