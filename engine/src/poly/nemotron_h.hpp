// src/poly/nemotron_h.hpp - NVIDIA Nemotron-H MoE hybrid (llama.cpp architecture "nemotron_h_moe"):
// Nemotron-Labs-Cascade-3-30B-A3B / Nemotron-3-Nano-30B-A3B.
//
// One residual stream, 52 single-subblock layers of three kinds:
//   - Mamba-2 SSM layers (23): causal 1D conv + selective scan + skip D + SiLU(z) gate + grouped RMSNorm
//   - MoE layers (23): 128 routed ReLU^2 2-matrix experts (top-6, sigmoid + bias, norm + scale) + 1 shared ReLU^2 expert
//   - Attention layers (6): GQA (32 Q / 2 KV, head_dim 128, no RoPE, no Q/K norm)
#pragma once

#include "engine.hpp"

namespace strata::poly {

class NemotronH final : public Engine {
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
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    int head_key(int il, int n) const override;

private:
    enum class Kind { kMamba, kAttn, kMoe };

    struct Block {
        Kind kind = Kind::kMamba;
        // Mamba-2 SSM
        Dev ssm_in, ssm_out;
        Dev ssm_conv_w, ssm_conv_b, ssm_dt_b, ssm_a, ssm_d, ssm_norm;
        float* conv_state = nullptr;   ///< (d_conv - 1) * conv_dim floats in state_
        float* ssm_state = nullptr;    ///< d_inner * d_state floats in state_
        // Attention (no RoPE, no Q/K norm)
        Dev wq, wk, wv, wo;
        uint16_t* keys = nullptr;
        uint16_t* vals = nullptr;
        int8_t* k_codes = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t* v_codes = nullptr;
        uint16_t* v_scales = nullptr;
        // MoE router bias
        std::vector<float> probs_b;
        Dev probs_b_dev;
    };

    void mamba(Block& B, int n);
    void attn(Block& B, int64_t pos, int n);
    bool q8() const { return opt_.kv_format == KvFmt::kQ8_0; }
    size_t mamba_state_floats() const {
        return size_t(d_conv_ - 1) * conv_dim_ + size_t(d_inner_) * d_state_;
    }

    std::vector<Block> blocks_;
    std::vector<int> kv_heads_;
    std::vector<int> ff_lens_;
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0;
    int d_conv_ = 0, d_state_ = 0, d_inner_ = 0, n_ssm_head_ = 0, n_group_ = 0;
    int conv_dim_ = 0, d_in_proj_ = 0;
    bool w_norm_ = true;
    float w_scale_ = 1.f;
    int n_mamba_ = 0, n_attn_ = 0;
    int chunk_ = 1;

    // device scratch
    float *proj_ = nullptr, *xbc_ = nullptr, *ssm_y_ = nullptr;
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr, *score_ = nullptr;
    float* awork_ = nullptr;
    size_t score_n_ = 0;
    float* q8w_ = nullptr;
    size_t work_halves_ = 0;
};

}  // namespace strata::poly
