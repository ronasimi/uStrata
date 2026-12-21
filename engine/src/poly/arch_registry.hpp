// Declarative MoE architecture registry for strata-poly.
// Adding a new MoE architecture requires only:
//   1. An Engine subclass (e.g. my_moe.hpp/.cpp)
//   2. One row in poly_arch_specs() below declaring its GGUF architecture name,
//      supported KV cache formats, feature capabilities, and factory.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace strata::poly {

class Engine;

// Bitmask of KV cache formats supported by an architecture adapter.
enum ArchKvMask : uint32_t {
    kArchKvNone = 0,
    kArchKvQ8_0 = 1u << 0,
    kArchKvQ4_0 = 1u << 1,
    kArchKvFp8  = 1u << 2,
    kArchKvInt8 = 1u << 3,   // int8 and int8k
};

// Bitmask of optional architecture-specific runtime features.
enum ArchFeatMask : uint32_t {
    kArchFeatNone       = 0,
    kArchFeatKvResident = 1u << 0,   // --kv-resident host-RAM KV streaming
    kArchFeatCacheBias  = 1u << 1,   // --cache-bias softmax router cache bias
    kArchFeatLoop       = 1u << 2,   // --attn-requant / --loop-bf16
    kArchFeatExpertGpu  = 1u << 3,   // --expert-gpu secondary card
};

struct PolyArchSpec {
    const char* name;
    uint32_t kv_mask;
    uint32_t feat_mask;
    std::unique_ptr<Engine> (*make)();
};

template <typename T>
inline std::unique_ptr<Engine> make_poly_engine() {
    return std::make_unique<T>();
}

inline const PolyArchSpec* find_poly_arch(const PolyArchSpec* specs, size_t count, std::string_view name) {
    for (size_t i = 0; i < count; ++i) {
        if (name == specs[i].name) return &specs[i];
    }
    return nullptr;
}

}  // namespace strata::poly
