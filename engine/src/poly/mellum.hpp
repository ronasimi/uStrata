// src/poly/mellum.hpp - JetBrains' Mellum 2 / 2.1 (llama.cpp architecture "mellum"): 12B-A2.5B.
// The 2.1 MTP files add one NextN draft block after the trunk (nextn_predict_layers); it is a regular
// block here, run by the engine's draft path through block_attend()/block_rows().
//
// One residual stream and attention in every layer, with normed queries and keys (Qwen3-MoE's attention).  Three
// layers in four attend only the last 1024 tokens (a sliding window, keys and values in a ring); every fourth layer,
// from the fourth on, attends every token so far.  A window layer turns its queries and keys with plain RoPE, a full
// layer with YaRN.  Every layer's FFN is routed experts (64, 8 used) with softmax gates and weights made to sum to
// one; no shared expert, no dense layer, no attention gate.  The output matrix is a tensor of its own.
#pragma once

#include "engine.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>

namespace strata::poly {

class Mellum final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override;
    bool scratch_layouts() const override { return true; }
    void assign_scratch() override;
    int widest() const override { return std::max(max_head_ * head_dim_, 2 * n_embd_); }
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    size_t extra_bytes() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;

private:
    /// A layer's weights beside the ones every architecture has (Layer), and its caches.
    struct Block {
        bool swa = false;      ///< attends a sliding window; its caches are rings
        int n_head = 0;        ///< its query heads
        int n_rot = 0;         ///< the values of a head it turns
        float theta = 0;       ///< a rotary pair turns by position * theta^pair
        bool yarn = false;     ///< and by YaRN (yarn_), a full layer of a file that scales its positions
        Dev wq, wk, wv, wo, q_norm, k_norm;
        uint16_t* keys = nullptr;   ///< rows of n_kv * head_dim, fp16: max_context of them, or ring_ in a window layer
        uint16_t* vals = nullptr;
        int8_t* k_codes = nullptr;  ///< --kv q8_0: a row is n_kv * head_dim codes and n_kv * head_dim / 32 scales
        uint16_t* k_scales = nullptr;
        int8_t* v_codes = nullptr;
        uint16_t* v_scales = nullptr;
    };

    void attn(Block& B, int64_t pos, int n);
    void attn_rows(Block& B, int n);
    void attn_store(Block& B, int64_t pos, int n);
    void rope_heads(const Block& B, const float* x, const Dev& norm, float* y, int heads, int64_t pos, int rows,
              const long long* at);
    void store(const float* x, const Block& B, int64_t pos, int n, bool value);
    template <class F>
    void window_runs(int64_t pos, F&& f) const;

    std::vector<Block> blocks_;   ///< one a layer of layers_
    std::vector<uint8_t> swa_;    ///< per layer: a window layer
    std::vector<int> heads_;      ///< per layer: its query heads
    int max_head_ = 0, n_kv_ = 0, head_dim_ = 0;
    int rot_full_ = 0, rot_swa_ = 0;          ///< the values of a head each kind of layer turns
    float theta_full_ = 0, theta_swa_ = 0;    ///< and its rotary base, as theta_scale
    bool yarn_on_ = false;                    ///< the full layers turn by YaRN
    RopeYarn yarn_;
    bool w_norm_ = true;      ///< the file's expert_weights_norm: the picked weights are made to sum to one
    float w_scale_ = 0;       ///< and then scaled by this, when it is not 0
    int window_ = 0;          ///< the tokens a window layer attends, the token itself among them; 0: no window layers
    int ring_ = 0;            ///< rows of a window layer's caches: the window and a call's tokens
    int keep_ = 0;            ///< rows of a window layer a sequence's state keeps
    int chunk_ = 1;           ///< tokens the attention takes at a time

    // device scratch
    float *qraw_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr,
          *score_ = nullptr;
    size_t score_n_ = 0;       ///< the floats of score_
    float* awork_ = nullptr;   ///< a prompt batch's attention (attend_batch)
    float* q8w_ = nullptr;     ///< a --kv q8_0 prompt batch's K and V, dequantized to fp16 (kwork | vwork)
    size_t work_halves_ = 0;   ///< the halves of each of q8w_'s two halves
};

}  // namespace strata::poly
