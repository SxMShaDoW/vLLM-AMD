#pragma once
#include <cmath>
#include <cstdint>
#if defined(__HIPCC__)
#define STRIX_INT_HD __host__ __device__
#else
#define STRIX_INT_HD
#endif
namespace strix::core::integer_math {
// Explicit RN32 boundaries; compile with contraction off.
STRIX_INT_HD inline float product(int dot, float sw, float sa) {
    return float(dot) * (sw * sa);
}
STRIX_INT_HD inline float affine(int dot, int minimum, float d, float dm, float sa) {
    const float scaled = d * float(dot);
    const float offset = dm * float(minimum);
    return (scaled - offset) * sa;
}
// FAST_I4 grid approximation: GGUF {8,25,43} -> {1,4,7}.
STRIX_INT_HD inline int iq4(int value) {
    const int mag = value < 0 ? -value : value;
    const int q = mag == 8 ? 1 : (mag == 25 ? 4 : 7);
    return value < 0 ? -q : q;
}
STRIX_INT_HD inline unsigned nibble(int q) { return unsigned(q) & 15U; }
STRIX_INT_HD inline int signed_nibble(unsigned q) { return int(q & 7U) - int(q & 8U); }
STRIX_INT_HD inline float a4_step(int amax) { return amax == 0 ? 1.0f : float(amax) / 7.0f; }
STRIX_INT_HD inline int a4_code(int value, float step) {
    const int q = int(::rintf(float(value) / step));
    return q < -7 ? -7 : (q > 7 ? 7 : q);
}
// The same A4 rule on FP32 values (a group quantised directly, no A8 step): step = amax / 7 (1 for a zero or an
// underflowing group), code = rint(v / step) clamped to +-7 (a NaN quotient gives code 0).
STRIX_INT_HD inline float a4_step_f(float amax) {
    const float s = amax / 7.0f;
    return s > 0.0f ? s : 1.0f;
}
STRIX_INT_HD inline int a4_code_f(float value, float step) {
    const float q = ::rintf(value / step);
    return q < -7.0f ? -7 : (q > 7.0f ? 7 : (q == q ? int(q) : 0));
}
// The same code with the low clamp at `lo` (-7: a4_code_f; -8: the 16-level weight codes of the iu4a4_rot mse_s16 rule,
// whose block step carries the sign that puts the extra level on either tail). The signed IU4 nibble holds [-8, 7].
STRIX_INT_HD inline int a4_code_f(float value, float step, int lo) {
    const float q = ::rintf(value / step);
    return q < static_cast<float>(lo) ? lo : (q > 7.0f ? 7 : (q == q ? int(q) : 0));
}
// a4_code_f of N values at one step, bit for bit, with one division per call instead of N (filtered division). The
// quotient is y = RN(v * RN(1 / step)) and the code is rint(y), clamped as a4_code_f. Exactness: for a step with
// 2^-126 <= |step| <= 2^126 the reciprocal and every product are normal or harmless (a subnormal y is far below 1/2), so
// |y - v / step| <= |v / step| (2^-23 + 2^-48) and |RN(v / step) - v / step| <= |v / step| 2^-24. Below |y| = 7 that
// puts y within 2^-19 of the quotient a4_code_f rounds: a y more than kA4NearHalf from a half-integer lies in the same
// unit interval as that quotient, so both round to the same integer. At |y| >= 7 both quotients exceed 6.5 in
// magnitude and clamp to the same +-7. Any other value (within 2^-18 of a half-integer, non-finite or NaN) or a step
// outside that range sends the whole call to a4_code_f, the unfiltered rule (about 2^-17 of finite values). A fused
// v * r - rint(y) moves the filter test by at most 2^-21 below |y| = 8, inside the margin.
// Lo = -8 (the 16-level weight codes): below |y| = 8 the same bound puts y within 2^-20 of the quotient, and at y <= -8
// both quotients are below -7.5 and clamp to the same -8; the positive side is unchanged.
inline constexpr float kA4NearHalf = 0.5f - 0x1p-18f;
STRIX_INT_HD inline bool a4_reciprocal_safe(float step) {
    const float a = step < 0.0f ? -step : step;
    return a >= 0x1p-126f && a <= 0x1p126f;  // false for 0, subnormals, huge, Inf and NaN
}
template <int Lo = -7, unsigned N, class V>
STRIX_INT_HD inline void a4_codes_f(const V& v, float step, int (&code)[N]) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(Lo == -7 || Lo == -8, "A4 codes clamp at -7 (symmetric) or -8 (16-level weight codes)");
    bool exact = a4_reciprocal_safe(step);
    const float r = 1.0f / (exact ? step : 1.0f);
    for (unsigned j = 0; j < N; ++j) {
        const float y = v[j] * r;
        const float q = ::rintf(y);
        const float f = y - q;
        if (!(f < kA4NearHalf && f > -kA4NearHalf)) exact = false;  // NaN fails both tests
        // a4_code_f's clamp without branches: equal for every q but NaN, and a NaN q has failed the filter above.
        code[j] = static_cast<int>(::fminf(::fmaxf(q, static_cast<float>(Lo)), 7.0f));
    }
    if (!exact) {
        for (unsigned j = 0; j < N; ++j) {
            if constexpr (Lo == -7) code[j] = a4_code_f(v[j], step);
            else code[j] = a4_code_f(v[j], step, Lo);
        }
    }
}
// Clip candidates of a load-time MSE step search (the schedule of the host low-bit packers, weight/host_lowbit.hpp):
// ratio 1.00, 0.98, ..., 0.60 of the unclipped maximum.
inline constexpr unsigned kA4ClipSteps = 21;
// The ratio is one product then one difference, each rounded (a fused multiply-add gives other ratios, steps and
// codes): the device compiler contracts by default, so contraction is off here as in its callers.
STRIX_INT_HD inline float a4_clip_ratio(unsigned i) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    return 1.0f - 0.02f * static_cast<float>(i);
}
// High-class-bit-first butterfly. Low-bit-first changes the output bits.
STRIX_INT_HD inline float tree32(float (&v)[32]) {
    for (unsigned s = 16; s; s /= 2)
        for (unsigned i = 0; i < s; ++i) v[i] = v[i] + v[i + s];
    return v[0];
}
}
#undef STRIX_INT_HD
