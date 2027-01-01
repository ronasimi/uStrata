// include/strata/spec/suffix_drafter.hpp - plan v0.3 P6 + Tempest/Caldera uplift: the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Index: every trigram of the history (prompt + accepted output) maps to its WAYS most recent end positions in an
// open-addressing table, and so does every LONG_ORDER-gram in a second one: a common trigram's few slots fill with
// recent repeats, while the longer key still finds an old source of the text being quoted.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

namespace strata::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = 8;
    static constexpr int LONG_ORDER = 8;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    void reset();
    /// Synchronize the history to `tokens[0..n)`: extends incrementally if the current history is a prefix, else resets.
    void sync(const int32_t* tokens, size_t n);
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Append pre-tokenized auxiliary view segments (-1 separates disjoint segments) into the auxiliary index.
    void append_aux(const int32_t* tokens, size_t n);
    void reset_aux();

    /// Index auxiliary views (line-number-stripped and JSON-escaped) of the current prompt history so
    /// unnumbered or JSON-escaped outputs match numbered/raw prompt code. Idempotent for the current history size.
    void index_prompt_views(const std::function<std::string_view(int32_t)>& bytes,
                            const std::function<bool(std::string_view, std::vector<int32_t>&)>& encode);

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// --lookup-chain: as propose(), for the history followed by `extra` (the draft head's proposal for the next
    /// tokens), so the lookup continues where those drafts end. The history itself is unchanged.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out, int* match_out = nullptr) const;

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }
    const std::vector<int32_t>& history() const { return hist_; }

private:
    struct Slot {
        uint64_t key = 0;             // hash + 1 (0 = empty)
        uint32_t pos[WAYS] = {};      // end positions, most recent first
        uint8_t n = 0;
    };
    Slot* find_slot(std::vector<Slot>& table, uint64_t key, bool insert);
    const Slot* find_slot_ro(const std::vector<Slot>& table, uint64_t key) const;
    static void push(Slot* s, size_t end);
    uint64_t key_at(size_t end) const;
    uint64_t long_key_at(size_t end) const;
    void grow();
    bool is_prefix_of(const int32_t* tokens, size_t n) const;

    int min_match_, max_match_;
    std::vector<int32_t> hist_;
    static constexpr uint32_t kLongBit = 1u << 31;
    std::vector<Slot> table_, long_;
    std::vector<uint32_t> dirty_;
    size_t mask_ = 0;
    static constexpr size_t kFirstCap = 1u << 13;
    size_t max_cap_ = 1;
    size_t used_[2] = {0, 0};
    mutable int last_match_ = 0;

    // Auxiliary index for line-number-stripped and JSON-escaped prompt views.
    void grow_aux();
    Slot* find_aux_slot(std::vector<Slot>& table, uint64_t key, bool insert);
    const Slot* find_aux_slot_ro(const std::vector<Slot>& table, uint64_t key) const;
    uint64_t aux_key_at(size_t end) const;
    uint64_t aux_long_key_at(size_t end) const;

    std::vector<int32_t> aux_hist_;
    std::vector<Slot> aux_table_, aux_long_;
    std::vector<uint32_t> aux_dirty_;
    size_t aux_mask_ = 0;
    size_t aux_used_[2] = {0, 0};
    size_t aux_indexed_n_ = 0;
};

}  // namespace strata::spec
