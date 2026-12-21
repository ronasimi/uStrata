// src/poly/bailingmoe3.hpp - Alibaba Ling 3.0 / BailingMoE v3 (llama.cpp architecture "bailingmoe3").
//
// Hybrid KDA (Kimi Delta Attention with safe_gate) + MLA (Multi-Head Latent Attention with per-head output gate
// and normal-paired RoPE) + sigmoid MoE with bias and a shared expert, over a single residual stream.
#pragma once

#include "engine.hpp"
#include "strata/poly/kernels.hpp"

namespace strata::poly {

class BailingMoe3 final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override;
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;

private:
    struct Block {
        bool mla = false;
        Dev wo;
        // KDA (linear attention)
        Dev wq, wk, wv, conv_q, conv_k, conv_v, f_a, dt_b, beta, a, g_a, o_norm;
        float* conv = nullptr;   ///< 3 * d_inner * (kConv - 1)
        float* s = nullptr;      ///< n_head * kda_dim * kda_dim
        // MLA (full latent attention)
        Dev q_a, q_a_norm, q_b, wq_mla, kv_a, kv_a_norm, k_b, v_b, attn_gate;
        uint16_t* lat = nullptr; ///< max_context * kv_dim (kv_rank + n_rot), fp16
        // dense FFN (leading_dense_block_count)
        Dev ffn_gate, ffn_up, ffn_down;
        std::vector<float> probs_b;
        Dev probs_b_dev;
    };

    bool batch_heads() const override { return true; }
    void kda(Block& B, int n);
    void mla(Block& B, int64_t pos, int n);
    void dense_ffn(Block& B, int il, int n);

    std::vector<Block> blocks_;

    int n_head_ = 0, kda_dim_ = 0, d_inner_ = 0, n_kda_ = 0, n_mla_ = 0;
    int q_rank_ = 0, kv_rank_ = 0, mla_k_ = 0, mla_v_ = 0, n_rot_ = 0, nope_dim_ = 0, kv_dim_ = 0;
    float kda_lb_ = -5.f, w_scale_ = 1.f;
    bool w_norm_ = false;
    Rope rope_{};

    // device scratch
    float *proj_ = nullptr, *qkv_ = nullptr, *g1_ = nullptr, *g2_ = nullptr, *beta_ = nullptr, *gated_ = nullptr;
    float *t1_ = nullptr, *qr_ = nullptr, *q_all_ = nullptr, *q_nope_ = nullptr, *q_abs_ = nullptr, *q_full_ = nullptr;
    float *kv_all_ = nullptr, *kv_tmp_ = nullptr, *att_full_ = nullptr, *kqv_ = nullptr, *vout_ = nullptr, *gate_ = nullptr;
    float *ascore_ = nullptr, *awork_ = nullptr;
    size_t score_floats_ = 0;
};

}  // namespace strata::poly
