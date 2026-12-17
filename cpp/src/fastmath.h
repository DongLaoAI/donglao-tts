// Vectorisable sin(x) for float (|error| ~1e-7 absolute for |x| up to ~1e5): Cody-Waite reduction by pi + a degree-9 odd polynomial.
// Plain arithmetic only, so the compiler vectorises loops that call it (AVX2/AVX-512/NEON) without intrinsics.
#pragma once
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
#define DTTS_MULTIVERSION __attribute__((target_clones("arch=skylake-avx512", "arch=haswell", "default")))
#else
#define DTTS_MULTIVERSION
#endif

namespace dtts {

static inline float fast_sin(float x) {
    const float inv_pi = 0.31830988618379067f;
    const float magic = 12582912.0f;  // 1.5 * 2^23: round-to-nearest without a libm call (valid for |x/pi| < 2^22)
    float q = (x * inv_pi + magic) - magic;
    float r = x - q * 3.140625f;
    r = r - q * 9.67502593994140625e-4f;
    r = r - q * 1.509957990978376432e-7f;
    const float r2 = r * r;
    float p = 2.604204610179295e-06f;
    p = p * r2 + -0.00019808541401289403f;
    p = p * r2 + 0.00833304412662983f;
    p = p * r2 + -0.16666658222675323f;
    float s = r + r * r2 * p;
    int32_t qi = (int32_t)q;
    uint32_t bits;
    std::memcpy(&bits, &s, 4);
    bits ^= (uint32_t)qi << 31;  // sin(r + q*pi) = (-1)^q sin(r)
    std::memcpy(&s, &bits, 4);
    return s;
}

// 16-lane version with GCC/Clang vector extensions: maps to 1 zmm / 2 ymm / 4 NEON registers, no intrinsics, same arithmetic as fast_sin.
typedef float v16f __attribute__((vector_size(64), aligned(4)));
typedef int32_t v16i __attribute__((vector_size(64), aligned(4)));
typedef uint32_t v16u __attribute__((vector_size(64), aligned(4)));
static inline v16f ld16(const float* p) { v16f v; std::memcpy(&v, p, 64); return v; }
static inline void st16(float* p, v16f v) { std::memcpy(p, &v, 64); }
static inline v16f splat16(float x) { return v16f{x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x}; }
static inline v16f fast_sin16(v16f x) {
    const v16f magic = splat16(12582912.0f);
    v16f q = (x * splat16(0.31830988618379067f) + magic) - magic;
    v16f r = x - q * splat16(3.140625f);
    r = r - q * splat16(9.67502593994140625e-4f);
    r = r - q * splat16(1.509957990978376432e-7f);
    const v16f r2 = r * r;
    v16f p = splat16(2.604204610179295e-06f);
    p = p * r2 + splat16(-0.00019808541401289403f);
    p = p * r2 + splat16(0.00833304412662983f);
    p = p * r2 + splat16(-0.16666658222675323f);
    v16f s = r + r * r2 * p;
    v16u flip = (v16u)__builtin_convertvector(q, v16i) << 31;
    return (v16f)((v16u)s ^ flip);
}
static inline v16f snake16(v16f x, v16f a, v16f inv) { v16f s = fast_sin16(a * x); return x + inv * s * s; }

}  // namespace dtts
