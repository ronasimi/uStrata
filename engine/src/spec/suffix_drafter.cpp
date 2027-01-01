// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstring>
#include <string>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

// Returns the byte offset where the line body starts if `line` begins with a line-number prefix
// (`^[ \t]*[0-9]{1,7}(?: \| ?|[|:\t])`), or std::string_view::npos otherwise.
size_t line_number_prefix_len(std::string_view line) {
    size_t p = 0;
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    const size_t d0 = p;
    while (p < line.size() && line[p] >= '0' && line[p] <= '9') ++p;
    const size_t d_len = p - d0;
    if (d_len == 0 || d_len > 7 || p >= line.size()) return std::string_view::npos;
    if (line[p] == ' ') {
        if (p + 1 < line.size() && line[p + 1] == '|') {
            p += 2;
            if (p < line.size() && line[p] == ' ') ++p;
            return p;
        }
        return std::string_view::npos;
    }
    if (line[p] == '|' || line[p] == ':' || line[p] == '\t') return p + 1;
    return std::string_view::npos;
}

bool has_json_escapable(std::string_view s) {
    for (char c : s) {
        if (c == '\n' || c == '\r' || c == '\t' || c == '"' || c == '\\') return true;
    }
    return false;
}

void json_escape_into(std::string_view s, std::string& out) {
    out.clear();
    out.reserve(s.size() + s.size() / 8);
    for (char c : s) {
        switch (c) {
            case '\\': out.append("\\\\"); break;
            case '"':  out.append("\\\""); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:   out.push_back(c); break;
        }
    }
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)) {
    while (max_cap_ < capacity_tokens * 2) max_cap_ <<= 1;   // load factor <= 0.5 at the nominal capacity
    const size_t cap = std::min(max_cap_, kFirstCap);
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
}

void SuffixDrafter::reset() {
    hist_.clear();
    for (const uint32_t d : dirty_) (d & kLongBit ? long_ : table_)[d & ~kLongBit] = Slot{};
    dirty_.clear();
    used_[0] = used_[1] = 0;
    last_match_ = 0;
    reset_aux();
}

void SuffixDrafter::reset_aux() {
    aux_hist_.clear();
    if (!aux_table_.empty()) {
        for (const uint32_t d : aux_dirty_) (d & kLongBit ? aux_long_ : aux_table_)[d & ~kLongBit] = Slot{};
    }
    aux_dirty_.clear();
    aux_used_[0] = aux_used_[1] = 0;
    aux_indexed_n_ = 0;
}

void SuffixDrafter::grow() {
    const size_t cap = std::min(max_cap_, (mask_ + 1) * 2);
    if (cap == mask_ + 1) return;
    std::vector<Slot> old[2] = {std::move(table_), std::move(long_)};
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
    std::vector<uint32_t> was = std::move(dirty_);
    dirty_.clear();
    used_[0] = used_[1] = 0;
    for (const uint32_t d : was) {
        const Slot& s = old[d & kLongBit ? 1 : 0][d & ~kLongBit];
        *find_slot(d & kLongBit ? long_ : table_, s.key, true) = s;
    }
}

bool SuffixDrafter::is_prefix_of(const int32_t* tokens, size_t n) const {
    const size_t h = hist_.size();
    return h <= n && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0);
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    if (!is_prefix_of(tokens, n)) reset();
    last_match_ = 0;
    const size_t h = hist_.size();
    if (n > h) append(tokens + h, n - h);
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
}

uint64_t SuffixDrafter::long_key_at(size_t end) const {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) hist_[end - (size_t) i]) + (uint64_t) i;
    return h | 1ull;
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& table, uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            dirty_.push_back((uint32_t) i | (&table == &long_ ? kLongBit : 0u));
            ++used_[&table == &long_ ? 1 : 0];
            return &s;
        }
    }
    return nullptr;
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_ro(const std::vector<Slot>& table, uint64_t key) const {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

void SuffixDrafter::push(Slot* s, size_t end) {
    if (s == nullptr) return;
    for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
    s->pos[0] = (uint32_t) end;
    if (s->n < WAYS) ++s->n;
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        if (std::max(used_[0], used_[1]) * 2 >= mask_ + 1) grow();
        push(find_slot(table_, key_at(end), true), end);
        if (end >= (size_t) LONG_ORDER - 1) push(find_slot(long_, long_key_at(end), true), end);
    }
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* slots[2] = {n >= (size_t) LONG_ORDER ? find_slot(long_, long_key_at(cur), false) : nullptr,
                            find_slot(table_, key_at(cur), false)};
    size_t best_end = 0;
    int best_len = 0;
    for (const Slot* s : slots) {
        if (s == nullptr) continue;
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p >= cur) continue;
            int len = 0;
            while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
            if (len > best_len) { best_len = len; best_end = p; }
        }
    }
    bool from_aux = false;
    if (!aux_hist_.empty()) {
        const Slot* aux_slots[2] = {
            n >= (size_t) LONG_ORDER ? find_aux_slot_ro(aux_long_, long_key_at(cur)) : nullptr,
            find_aux_slot_ro(aux_table_, key_at(cur))
        };
        for (const Slot* s : aux_slots) {
            if (s == nullptr) continue;
            for (int w = 0; w < s->n; ++w) {
                const size_t p = s->pos[w];
                if (p >= aux_hist_.size()) continue;
                int len = 0;
                while (len < max_match_ && len <= (int) p && len <= (int) cur &&
                       aux_hist_[p - len] >= 0 && aux_hist_[p - len] == hist_[cur - len]) {
                    ++len;
                }
                if (len >= best_len) { best_len = len; best_end = p; from_aux = true; }
            }
        }
    }
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    int k = 0;
    if (from_aux) {
        for (size_t q = best_end + 1; q < aux_hist_.size() && aux_hist_[q] >= 0 && k < max_k; ++q)
            out[k++] = aux_hist_[q];
    } else {
        for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    }
    return k;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out, int* match_out) const {
    last_match_ = 0;
    if (match_out) *match_out = 0;
    const size_t extra_n = n_extra > 0 ? (size_t) n_extra : 0;
    const size_t base_n = hist_.size(), tot = base_n + extra_n;
    if (tot < 4 || max_k <= 0) return 0;
    const size_t cur = tot - 1;
    const auto at = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };
    const uint64_t tri_key = [&] {
        const uint64_t a = (uint32_t) at(cur - 2), b = (uint32_t) at(cur - 1), c = (uint32_t) at(cur);
        return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    }();
    uint64_t lkey = 0;
    if (tot >= (size_t) LONG_ORDER) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) at(cur - (size_t) i)) + (uint64_t) i;
        lkey = h | 1ull;
    }
    const Slot* slots[2] = {tot >= (size_t) LONG_ORDER ? find_slot_ro(long_, lkey) : nullptr,
                            find_slot_ro(table_, tri_key)};
    size_t best_end = 0;
    int best_len = 0;
    for (size_t p = cur > 0 ? cur - 1 : 0; p >= base_n && p < cur; --p) {
        int len = 0;
        while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
        if (len > best_len) { best_len = len; best_end = p; }
        if (p == 0) break;
    }
    for (const Slot* s : slots) {
        if (s == nullptr) continue;
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p >= cur) continue;
            int len = 0;
            while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
            if (len > best_len) { best_len = len; best_end = p; }
        }
    }
    bool from_aux = false;
    if (!aux_hist_.empty()) {
        const Slot* aux_slots[2] = {
            tot >= (size_t) LONG_ORDER ? find_aux_slot_ro(aux_long_, lkey) : nullptr,
            find_aux_slot_ro(aux_table_, tri_key)
        };
        for (const Slot* s : aux_slots) {
            if (s == nullptr) continue;
            for (int w = 0; w < s->n; ++w) {
                const size_t p = s->pos[w];
                if (p >= aux_hist_.size()) continue;
                int len = 0;
                while (len < max_match_ && len <= (int) p && len <= (int) cur &&
                       aux_hist_[p - (size_t) len] >= 0 && aux_hist_[p - (size_t) len] == at(cur - (size_t) len)) {
                    ++len;
                }
                if (len >= best_len) { best_len = len; best_end = p; from_aux = true; }
            }
        }
    }
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    if (match_out) *match_out = best_len;
    int k = 0;
    if (from_aux) {
        for (size_t q = best_end + 1; q < aux_hist_.size() && aux_hist_[q] >= 0 && k < max_k; ++q)
            out[k++] = aux_hist_[q];
    } else {
        for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = at(q);
    }
    return k;
}

uint64_t SuffixDrafter::aux_key_at(size_t end) const {
    const uint64_t a = (uint32_t) aux_hist_[end - 2], b = (uint32_t) aux_hist_[end - 1], c = (uint32_t) aux_hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
}

uint64_t SuffixDrafter::aux_long_key_at(size_t end) const {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) aux_hist_[end - (size_t) i]) + (uint64_t) i;
    return h | 1ull;
}

SuffixDrafter::Slot* SuffixDrafter::find_aux_slot(std::vector<Slot>& table, uint64_t key, bool insert) {
    for (size_t i = key & aux_mask_, probes = 0; probes <= aux_mask_; i = (i + 1) & aux_mask_, ++probes) {
        Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            aux_dirty_.push_back((uint32_t) i | (&table == &aux_long_ ? kLongBit : 0u));
            ++aux_used_[&table == &aux_long_ ? 1 : 0];
            return &s;
        }
    }
    return nullptr;
}

const SuffixDrafter::Slot* SuffixDrafter::find_aux_slot_ro(const std::vector<Slot>& table, uint64_t key) const {
    if (table.empty()) return nullptr;
    for (size_t i = key & aux_mask_, probes = 0; probes <= aux_mask_; i = (i + 1) & aux_mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

void SuffixDrafter::grow_aux() {
    const size_t cap = std::min(max_cap_, (aux_mask_ + 1) * 2);
    if (cap == aux_mask_ + 1) return;
    std::vector<Slot> old[2] = {std::move(aux_table_), std::move(aux_long_)};
    aux_table_.assign(cap, Slot{});
    aux_long_.assign(cap, Slot{});
    aux_mask_ = cap - 1;
    std::vector<uint32_t> was = std::move(aux_dirty_);
    aux_dirty_.clear();
    aux_used_[0] = aux_used_[1] = 0;
    for (const uint32_t d : was) {
        const Slot& s = old[d & kLongBit ? 1 : 0][d & ~kLongBit];
        *find_aux_slot(d & kLongBit ? aux_long_ : aux_table_, s.key, true) = s;
    }
}

void SuffixDrafter::append_aux(const int32_t* tokens, size_t n) {
    if (n == 0) return;
    if (aux_table_.empty()) {
        const size_t cap = std::min(max_cap_, kFirstCap);
        aux_table_.assign(cap, Slot{});
        aux_long_.assign(cap, Slot{});
        aux_mask_ = cap - 1;
    }
    const size_t aux_cap = max_cap_ / 2;
    if (aux_hist_.size() >= aux_cap) return;
    if (!aux_hist_.empty() && aux_hist_.back() != -1) aux_hist_.push_back(-1);
    for (size_t i = 0; i < n && aux_hist_.size() < aux_cap; ++i) {
        if (tokens[i] < 0) {
            if (!aux_hist_.empty() && aux_hist_.back() != -1) aux_hist_.push_back(-1);
            continue;
        }
        aux_hist_.push_back(tokens[i]);
        const size_t end = aux_hist_.size() - 1;
        if (end < 2 || aux_hist_[end - 1] < 0 || aux_hist_[end - 2] < 0) continue;
        if (std::max(aux_used_[0], aux_used_[1]) * 2 >= aux_mask_ + 1) grow_aux();
        push(find_aux_slot(aux_table_, aux_key_at(end), true), end);
        if (end >= (size_t) LONG_ORDER - 1) {
            bool contiguous = true;
            for (int j = 3; j < LONG_ORDER; ++j) {
                if (aux_hist_[end - (size_t) j] < 0) { contiguous = false; break; }
            }
            if (contiguous) push(find_aux_slot(aux_long_, aux_long_key_at(end), true), end);
        }
    }
}

void SuffixDrafter::index_prompt_views(const std::function<std::string_view(int32_t)>& bytes,
                                       const std::function<bool(std::string_view, std::vector<int32_t>&)>& encode) {
    if (hist_.size() < 4 || aux_indexed_n_ == hist_.size()) return;
    if (hist_.size() < aux_indexed_n_) reset_aux();

    const size_t start = aux_indexed_n_;
    aux_indexed_n_ = hist_.size();

    std::string seg;
    std::string stripped;
    std::string escaped;
    std::vector<int32_t> enc;

    auto flush_segment = [&]() {
        if (seg.size() < 8) { seg.clear(); return; }
        bool any_numbered = false;
        size_t pos = 0;
        while (pos < seg.size()) {
            int numbered_lines = 0;
            stripped.clear();
            size_t cur = pos;
            while (cur < seg.size()) {
                const size_t nl = seg.find('\n', cur);
                const size_t line_end = (nl == std::string::npos) ? seg.size() : nl + 1;
                const std::string_view line(seg.data() + cur, line_end - cur);
                const size_t pfx = line_number_prefix_len(line);
                if (pfx != std::string_view::npos) {
                    ++numbered_lines;
                    stripped.append(line.substr(pfx));
                    cur = line_end;
                } else {
                    break;
                }
            }
            if (numbered_lines >= 2) {
                any_numbered = true;
                if (encode(stripped, enc) && enc.size() >= (size_t) min_match_) {
                    append_aux(enc.data(), enc.size());
                }
                if (has_json_escapable(stripped)) {
                    json_escape_into(stripped, escaped);
                    if (encode(escaped, enc) && enc.size() >= (size_t) min_match_) {
                        append_aux(enc.data(), enc.size());
                    }
                }
                pos = cur;
            } else {
                const size_t nl = seg.find('\n', pos);
                pos = (nl == std::string::npos) ? seg.size() : nl + 1;
            }
        }
        if (!any_numbered && seg.size() >= 16 && seg.find('\n') != std::string::npos && has_json_escapable(seg)) {
            json_escape_into(seg, escaped);
            if (encode(escaped, enc) && enc.size() >= (size_t) min_match_) {
                append_aux(enc.data(), enc.size());
            }
        }
        seg.clear();
    };

    for (size_t i = start; i < hist_.size(); ++i) {
        const std::string_view tok = bytes(hist_[i]);
        if (tok.empty()) {
            flush_segment();
        } else {
            seg.append(tok);
        }
    }
    flush_segment();
}

}  // namespace strata::spec
