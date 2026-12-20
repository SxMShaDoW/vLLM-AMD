// SPDX-License-Identifier: Apache-2.0
// MXFP4 (OCP microscaling FP4) MoE decode kernels for gfx1151 (RDNA 3.5, wave32): DeepSeek-V4.1 routed
// experts used exactly as released, no requantisation.
//
// Weight layout (the checkpoint's, stacked per expert the way vLLM's fused MoE stores it):
//   w13 uint8 [E][2I][H/2]   rows [0, I) = w1 (gate), [I, 2I) = w3 (up); byte j of a row holds
//                            k=2j (low nibble) and k=2j+1 (high nibble), each an E2M1 code
//   s13 uint8 [E][2I][H/32]  E8M0 exponent per 32 consecutive k (value 2^(e-127))
//   w2  uint8 [E][H][I/2], s2 uint8 [E][H][I/32]
//
// E2M1 -> f16 without a table: placing the code's sign at bit 15 and its three magnitude bits at
// bits 11..9 of an f16 gives exactly value * 2^-14 for all 16 codes (code 1, 0.5, lands on the f16
// subnormal 2^-15, so FP16 denormals must be on, which is the gfx11 HIP default; the unit test checks
// every code). Only the high byte is non-zero, so eight nibbles become four f16 pairs with two
// byte-parallel mask/shift steps and four v_perm_b32. The 2^14 goes into the per-32 scale, applied to
// each lane's partial sum in f32 (one lane's 32 k are always one scale block).
//
// Activations are staged once per block into LDS as f16 (from bf16 or f16), so v_dot2_f32_f16 does all
// the arithmetic with f32 accumulation. gate_up applies DeepSeek's SwiGLU (up clamped to +-limit, gate
// clamped from above, projections rounded to the model dtype first, as the reference does) and the
// routing weight, and stores the slot's intermediate in f16; down sums the slots in ascending order.
// Deterministic: fixed lane-reduction order, no atomics.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels.hpp"

namespace strix_kernels {
namespace {

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

constexpr int kThreads = 256;
constexpr int kKPerLane = 32;  // one 16-byte load = 32 codes = one E8M0 block

__device__ inline uint4 load_stream(const std::uint8_t* p) {
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return uint4{v.x, v.y, v.z, v.w};
}

// Eight E2M1 codes (one 32-bit word, low nibble first) -> four f16 pairs, each = value * 2^-14.
__device__ inline void e2m1x8(std::uint32_t w, std::uint32_t out[4]) {
  const std::uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
  const std::uint32_t xl = ((lo & 0x07070707u) << 1) | ((lo & 0x08080808u) << 4);
  const std::uint32_t xh = ((hi & 0x07070707u) << 1) | ((hi & 0x08080808u) << 4);
  // byte 0x0C selects zero; 0..3 pick xl bytes (src1), 4..7 xh bytes (src0)
  out[0] = __builtin_amdgcn_perm(xh, xl, 0x040C000Cu);
  out[1] = __builtin_amdgcn_perm(xh, xl, 0x050C010Cu);
  out[2] = __builtin_amdgcn_perm(xh, xl, 0x060C020Cu);
  out[3] = __builtin_amdgcn_perm(xh, xl, 0x070C030Cu);
}

// E8M0 exponent -> f32 2^(e-127), times the 2^14 the f16 decode left out.
__device__ inline float e8m0_scale(std::uint8_t e) { return __uint_as_float(static_cast<std::uint32_t>(e + 14) << 23); }

__device__ inline void decode32(uint4 wv, std::uint32_t p[16]) {
  e2m1x8(wv.x, p);
  e2m1x8(wv.y, p + 4);
  e2m1x8(wv.z, p + 8);
  e2m1x8(wv.w, p + 12);
}

__device__ inline float dot32_decoded(const std::uint32_t p[16], const std::uint32_t* x32) {
  float part = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    part = __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, p[i]), __builtin_bit_cast(h2, x32[i]), part, false);
  return part;
}

__device__ inline float dot32(uint4 wv, const std::uint32_t* x32) {
  std::uint32_t p[16];
  decode32(wv, p);
  return dot32_decoded(p, x32);
}

template <int LPR>
__device__ inline float reduce_lanes(float v) {
#pragma unroll
  for (int o = 1; o < LPR; o <<= 1) v += __shfl_xor(v, o, LPR);
  return v;
}

__device__ inline float bf16_to_f(std::uint16_t v) { return __uint_as_float(static_cast<std::uint32_t>(v) << 16); }
__device__ inline std::uint16_t f_to_bf16(float v) {
  std::uint32_t u = __float_as_uint(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}
__device__ inline float round_model(float v, bool bf) {
  return bf ? bf16_to_f(f_to_bf16(v)) : static_cast<float>(static_cast<_Float16>(v));
}

// NR weight rows against one f16 activation row x (LDS or global, 16-byte aligned); acc[r].
template <int NR, int LPR, int INF>
__device__ inline void rows_dot(const std::uint8_t* const* w_row, const std::uint8_t* const* s_row, int K,
                                const _Float16* x, int lane, float* acc) {
  constexpr int kstep = LPR * kKPerLane;
  for (int kb = lane * kKPerLane; kb < K; kb += kstep * INF) {
    uint4 wv[NR][INF];
#pragma unroll
    for (int u = 0; u < INF; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < K) {
#pragma unroll
        for (int r = 0; r < NR; ++r) wv[r][u] = load_stream(w_row[r] + (k0 >> 1));
      }
    }
#pragma unroll
    for (int u = 0; u < INF; ++u) {
      const int k0 = kb + u * kstep;
      if (k0 < K) {
        const std::uint32_t* x32 = reinterpret_cast<const std::uint32_t*>(x + k0);
#pragma unroll
        for (int r = 0; r < NR; ++r) acc[r] += dot32(wv[r][u], x32) * e8m0_scale(s_row[r][k0 >> 5]);
      }
    }
  }
}

__device__ inline float apply_mx_act(float g, float u, float limit, float situ_beta, float situ_linear_beta) {
  if (situ_beta > 0.f) {
    const float gf = situ_beta * tanhf(g / situ_beta) / (1.f + __expf(-g));
    const float uf = situ_linear_beta > 0.f ? (situ_linear_beta * tanhf(u / situ_linear_beta)) : u;
    return gf * uf;
  }
  if (limit < 0.f) {
    // SwigluStepAndMul (BailingMoeV3 / Step3.5): clamp AFTER SiLU
    const float L = -limit;
    const float gs = fminf(g / (1.f + __expf(-g)), L);
    return gs * fminf(fmaxf(u, -L), L);
  }
  if (limit > 0.f) {
    u = fminf(fmaxf(u, -limit), limit);
    g = fminf(g, limit);
  }
  return g / (1.f + __expf(-g)) * u;
}

__device__ inline float apply_clamped_relu2(float x, float limit, bool model_bf16) {
  if (x <= 0.f) return 0.f;
  const float c = limit > 0.f ? round_model(limit * tanhf(x / limit), model_bf16) : x;
  return c > 0.f ? c * c : 0.f;
}

// Non-gated up + clamped squared-ReLU + routing weight (Mistral 5 NemoChonk): w1 [E][I][H/2].
template <int LPR, int INF>
__global__ __launch_bounds__(kThreads) void moe_mx_up_relu2_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, bool x_bf16, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const std::int32_t* __restrict__ expert_map, int top_k,
    const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ s1, _Float16* __restrict__ inter, int I,
    int H, float limit, bool model_bf16) {
  extern __shared__ uint4 xs_dyn[];
  const int pair = blockIdx.y;
  int e = topk_ids[pair];
  if (expert_map) e = e < 0 ? -1 : expert_map[e];
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  _Float16* dst = inter + static_cast<std::int64_t>(pair) * I;
  if (e < 0) {
    if (i < I && lane == 0) dst[i] = static_cast<_Float16>(0.f);
    return;
  }
  _Float16* xs = reinterpret_cast<_Float16*>(xs_dyn);
  const std::uint16_t* xr = x + static_cast<std::int64_t>(pair / top_k) * x_stride;
  for (int k = threadIdx.x; k < H; k += kThreads)
    xs[k] = x_bf16 ? static_cast<_Float16>(bf16_to_f(xr[k])) : __builtin_bit_cast(_Float16, xr[k]);
  __syncthreads();
  if (i >= I) return;
  const std::int64_t rb = H / 2, sb = H / 32;
  const std::uint8_t* we = w1 + static_cast<std::int64_t>(e) * I * rb;
  const std::uint8_t* se = s1 + static_cast<std::int64_t>(e) * I * sb;
  const std::uint8_t* wr[1] = {we + static_cast<std::int64_t>(i) * rb};
  const std::uint8_t* sr[1] = {se + static_cast<std::int64_t>(i) * sb};
  float acc[1] = {0.f};
  rows_dot<1, LPR, INF>(wr, sr, H, xs, lane, acc);
  const float v0 = reduce_lanes<LPR>(acc[0]);
  if (lane == 0) {
    const float v = round_model(v0, model_bf16);
    const float a = apply_clamped_relu2(v, limit, model_bf16) * (topk_w ? topk_w[pair] : 1.f);
    dst[i] = static_cast<_Float16>(round_model(a, model_bf16));
  }
}

// Deduplicated non-gated up + clamped squared-ReLU for 2 <= T <= 8 (e.g. MTP k=3 verify: T=4, pairs=40).
template <int LPR, int INF, int W64 = 1>
__global__ __launch_bounds__(kThreads) void moe_mx_up_relu2_dedup_kernel(
    const _Float16* __restrict__ xf16, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const std::int32_t* __restrict__ expert_map, int top_k, int pairs,
    const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ s1, _Float16* __restrict__ inter, int I,
    int H, float limit, bool model_bf16) {
  const int pair = blockIdx.y;
  const int lane32 = threadIdx.x & 31;
  int e0 = -2, e1 = -2, e2 = -2, e3 = -2;
  if (lane32 < pairs) {
    int t = topk_ids[lane32];
    e0 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if (pairs > 32 && lane32 + 32 < pairs) {
    int t = topk_ids[lane32 + 32];
    e1 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if constexpr (W64 == 2) {
    if (pairs > 64 && lane32 + 64 < pairs) {
      int t = topk_ids[lane32 + 64];
      e2 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
    if (pairs > 96 && lane32 + 96 < pairs) {
      int t = topk_ids[lane32 + 96];
      e3 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
  }
  int e;
  if constexpr (W64 == 2) {
    e = (pair < 32)   ? __shfl(e0, pair, 32)
        : (pair < 64) ? __shfl(e1, pair - 32, 32)
        : (pair < 96) ? __shfl(e2, pair - 64, 32)
                      : __shfl(e3, pair - 96, 32);
  } else {
    e = (pair < 32) ? __shfl(e0, pair, 32) : __shfl(e1, pair - 32, 32);
  }
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  if (e < 0) {
    if (i < I && lane == 0) inter[static_cast<std::int64_t>(pair) * I + i] = static_cast<_Float16>(0.f);
    return;
  }
  std::uint64_t mask = static_cast<std::uint64_t>(__ballot(e0 == e)) & 0xFFFFFFFFull;
  if (pairs > 32) mask |= (static_cast<std::uint64_t>(__ballot(e1 == e)) & 0xFFFFFFFFull) << 32;
  std::uint64_t mask1 = 0ull;
  if constexpr (W64 == 2) {
    if (pairs > 64) mask1 = static_cast<std::uint64_t>(__ballot(e2 == e)) & 0xFFFFFFFFull;
    if (pairs > 96) mask1 |= (static_cast<std::uint64_t>(__ballot(e3 == e)) & 0xFFFFFFFFull) << 32;
    const bool earlier =
        (pair < 64) ? ((mask & ((1ull << pair) - 1ull)) != 0ull)
                    : (mask != 0ull || (mask1 & ((1ull << (pair - 64)) - 1ull)) != 0ull);
    if (earlier || i >= I) return;
  } else {
    if ((mask & ((1ull << pair) - 1ull)) != 0ull || i >= I) return;
  }

  const std::int64_t rb = H / 2, sb = H / 32;
  const std::uint8_t* wr = w1 + (static_cast<std::int64_t>(e) * I + i) * rb;
  const std::uint8_t* sr = s1 + (static_cast<std::int64_t>(e) * I + i) * sb;
  constexpr int kstep = LPR * kKPerLane;

  constexpr int kDedupChunk = 8;
  while (mask || (W64 == 2 && mask1)) {
    int occ[kDedupChunk];
    int chunk = 0;
    while (mask && chunk < kDedupChunk) {
      const int p = __ffsll(static_cast<long long>(mask)) - 1;
      occ[chunk++] = p;
      mask &= mask - 1ull;
    }
    if constexpr (W64 == 2) {
      while (mask1 && chunk < kDedupChunk) {
        const int p = 64 + (__ffsll(static_cast<long long>(mask1)) - 1);
        occ[chunk++] = p;
        mask1 &= mask1 - 1ull;
      }
    }
    const _Float16* xp[kDedupChunk];
    for (int c = 0; c < chunk; ++c) xp[c] = xf16 + static_cast<std::int64_t>(occ[c] / top_k) * H;
    float av[kDedupChunk] = {0.f};
    for (int kb = lane * kKPerLane; kb < H; kb += kstep * INF) {
      uint4 wv[INF];
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) wv[u] = load_stream(wr + (k0 >> 1));
      }
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          const float sc = e8m0_scale(sr[k0 >> 5]);
          std::uint32_t pw[16];
          decode32(wv[u], pw);
          for (int c = 0; c < chunk; ++c) {
            const std::uint32_t* x32 = reinterpret_cast<const std::uint32_t*>(xp[c] + k0);
            av[c] += dot32_decoded(pw, x32) * sc;
          }
        }
      }
    }
    for (int c = 0; c < chunk; ++c) {
      const float v0 = reduce_lanes<LPR>(av[c]);
      if (lane == 0) {
        const int p = occ[c];
        const float v = round_model(v0, model_bf16);
        const float a = apply_clamped_relu2(v, limit, model_bf16) * (topk_w ? topk_w[p] : 1.f);
        inter[static_cast<std::int64_t>(p) * I + i] = static_cast<_Float16>(round_model(a, model_bf16));
      }
    }
  }
}

// gate_up + SwiGLU/SiTU-GLU + routing weight. One block = rows_per_block intermediate rows of one (token, slot).
template <int LPR, int INF>
__global__ __launch_bounds__(kThreads) void moe_mx_gate_up_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, bool x_bf16, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const std::int32_t* __restrict__ expert_map, int top_k,
    const std::uint8_t* __restrict__ w13, const std::uint8_t* __restrict__ s13, _Float16* __restrict__ inter, int I,
    int H, float limit, float situ_beta, float situ_linear_beta, bool model_bf16) {
  extern __shared__ uint4 xs_dyn[];
  const int pair = blockIdx.y;
  int e = topk_ids[pair];
  if (expert_map) e = e < 0 ? -1 : expert_map[e];
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  _Float16* dst = inter + static_cast<std::int64_t>(pair) * I;
  if (e < 0) {  // expert owned by another rank: contributes nothing
    if (i < I && lane == 0) dst[i] = static_cast<_Float16>(0.f);
    return;
  }
  // stage the token's activation row as f16
  _Float16* xs = reinterpret_cast<_Float16*>(xs_dyn);
  const std::uint16_t* xr = x + static_cast<std::int64_t>(pair / top_k) * x_stride;
  for (int k = threadIdx.x; k < H; k += kThreads)
    xs[k] = x_bf16 ? static_cast<_Float16>(bf16_to_f(xr[k])) : __builtin_bit_cast(_Float16, xr[k]);
  __syncthreads();
  if (i >= I) return;
  const std::int64_t rb = H / 2, sb = H / 32;
  const std::uint8_t* we = w13 + static_cast<std::int64_t>(e) * 2 * I * rb;
  const std::uint8_t* se = s13 + static_cast<std::int64_t>(e) * 2 * I * sb;
  const std::uint8_t* wr[2] = {we + i * rb, we + (i + I) * rb};
  const std::uint8_t* sr[2] = {se + i * sb, se + (i + I) * sb};
  float acc[2] = {0.f, 0.f};
  rows_dot<2, LPR, INF>(wr, sr, H, xs, lane, acc);
  const float g0 = reduce_lanes<LPR>(acc[0]);
  const float u0 = reduce_lanes<LPR>(acc[1]);
  if (lane == 0) {
    const float g = round_model(g0, model_bf16), u = round_model(u0, model_bf16);
    const float a = apply_mx_act(g, u, limit, situ_beta, situ_linear_beta) * (topk_w ? topk_w[pair] : 1.f);
    dst[i] = static_cast<_Float16>(round_model(a, model_bf16));
  }
}

// down + combine, slot-parallel: wave w takes slots w, w+8, ... of the same rows; ascending-slot LDS sum.
template <int LPR, int INF>
__global__ __launch_bounds__(kThreads) void moe_mx_down_kernel(
    const _Float16* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int top_k, const std::uint8_t* __restrict__ w2,
    const std::uint8_t* __restrict__ s2, void* __restrict__ out, std::int64_t out_stride, int out_fmt, int I, int H) {
  constexpr int rpw = 32 / LPR;
  __shared__ float part[kThreads / 32][rpw];
  const int kW = blockDim.x / 32;
  const int t = blockIdx.y;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x % LPR;
  const int r = (threadIdx.x & 31) / LPR;
  const int h = blockIdx.x * rpw + r;
  const int hh = h < H ? h : 0;
  const std::int64_t rb = I / 2, sb = I / 32;
  float total = 0.f;
  for (int s = wave; s < top_k; s += kW) {
    const int pair = t * top_k + s;
    int e = topk_ids[pair];
    if (expert_map) e = e < 0 ? -1 : expert_map[e];
    if (e < 0) continue;
    const std::uint8_t* wr[1] = {w2 + (static_cast<std::int64_t>(e) * H + hh) * rb};
    const std::uint8_t* sr[1] = {s2 + (static_cast<std::int64_t>(e) * H + hh) * sb};
    float acc[1] = {0.f};
    rows_dot<1, LPR, INF>(wr, sr, I, inter + static_cast<std::int64_t>(pair) * I, lane, acc);
    total += reduce_lanes<LPR>(acc[0]);
  }
  if (lane == 0) part[wave][r] = total;
  __syncthreads();
  if (threadIdx.x < rpw) {
    const int hr = blockIdx.x * rpw + threadIdx.x;
    float v = 0.f;
    for (int w = 0; w < kW; ++w) v += part[w][threadIdx.x];
    if (hr < H) {
      const std::int64_t o = static_cast<std::int64_t>(t) * out_stride + hr;
      if (out_fmt == 2) static_cast<float*>(out)[o] = v;
      else if (out_fmt == 1) static_cast<std::uint16_t*>(out)[o] = f_to_bf16(v);
      else static_cast<_Float16*>(out)[o] = static_cast<_Float16>(v);
    }
  }
}

__global__ __launch_bounds__(kThreads) void x_to_f16_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride, bool x_bf16, _Float16* __restrict__ xf16, int T,
    int H) {
  const int idx = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  if (idx >= T * H) return;
  const int t = idx / H, k = idx % H;
  const std::uint16_t v = x[static_cast<std::int64_t>(t) * x_stride + k];
  xf16[idx] = x_bf16 ? static_cast<_Float16>(bf16_to_f(v)) : __builtin_bit_cast(_Float16, v);
}

// Deduplicated gate_up + SwiGLU/SiTU-GLU for small batches (2 <= T <= 8, e.g. DSpark verify).
// Uses 0 LDS and 0 block-wide barriers: every wave finds duplicates in ~6 cycles via wave32
// __ballot, x_f16 [T][H] (~60 KiB) stays hot in L1/L2 cache, and each unique expert's E2M1
// weights are decoded once and reused across all matching (token, slot) pairs.
// W64=1 keeps the exact 2-word (<=64 pairs) register footprint untouched for DS4.1/k<=5;
// W64=2 uses 4 ballot words (65..128 pairs, e.g. ERNIE-5.5 8x10=80 and Kimi-K3.1 8x16=128).
template <int LPR, int INF, int W64 = 1>
__global__ __launch_bounds__(kThreads) void moe_mx_gate_up_dedup_kernel(
    const _Float16* __restrict__ xf16, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const std::int32_t* __restrict__ expert_map, int top_k, int pairs,
    const std::uint8_t* __restrict__ w13, const std::uint8_t* __restrict__ s13, _Float16* __restrict__ inter, int I,
    int H, float limit, float situ_beta, float situ_linear_beta, bool model_bf16) {
  const int pair = blockIdx.y;
  const int lane32 = threadIdx.x & 31;
  int e0 = -2, e1 = -2, e2 = -2, e3 = -2;
  if (lane32 < pairs) {
    int t = topk_ids[lane32];
    e0 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if (pairs > 32 && lane32 + 32 < pairs) {
    int t = topk_ids[lane32 + 32];
    e1 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if constexpr (W64 == 2) {
    if (pairs > 64 && lane32 + 64 < pairs) {
      int t = topk_ids[lane32 + 64];
      e2 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
    if (pairs > 96 && lane32 + 96 < pairs) {
      int t = topk_ids[lane32 + 96];
      e3 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
  }
  int e;
  if constexpr (W64 == 2) {
    e = (pair < 32)   ? __shfl(e0, pair, 32)
        : (pair < 64) ? __shfl(e1, pair - 32, 32)
        : (pair < 96) ? __shfl(e2, pair - 64, 32)
                      : __shfl(e3, pair - 96, 32);
  } else {
    e = (pair < 32) ? __shfl(e0, pair, 32) : __shfl(e1, pair - 32, 32);
  }
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int i = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  if (e < 0) {
    if (i < I && lane == 0) inter[static_cast<std::int64_t>(pair) * I + i] = static_cast<_Float16>(0.f);
    return;
  }
  std::uint64_t mask = static_cast<std::uint64_t>(__ballot(e0 == e)) & 0xFFFFFFFFull;
  if (pairs > 32) mask |= (static_cast<std::uint64_t>(__ballot(e1 == e)) & 0xFFFFFFFFull) << 32;
  std::uint64_t mask1 = 0ull;
  if constexpr (W64 == 2) {
    if (pairs > 64) mask1 = static_cast<std::uint64_t>(__ballot(e2 == e)) & 0xFFFFFFFFull;
    if (pairs > 96) mask1 |= (static_cast<std::uint64_t>(__ballot(e3 == e)) & 0xFFFFFFFFull) << 32;
    const bool earlier =
        (pair < 64) ? ((mask & ((1ull << pair) - 1ull)) != 0ull)
                    : (mask != 0ull || (mask1 & ((1ull << (pair - 64)) - 1ull)) != 0ull);
    if (earlier || i >= I) return;
  } else {
    if ((mask & ((1ull << pair) - 1ull)) != 0ull || i >= I) return;
  }

  const std::int64_t rb = H / 2, sb = H / 32;
  const std::uint8_t* we = w13 + static_cast<std::int64_t>(e) * 2 * I * rb;
  const std::uint8_t* se = s13 + static_cast<std::int64_t>(e) * 2 * I * sb;
  const std::uint8_t* wg = we + static_cast<std::int64_t>(i) * rb;
  const std::uint8_t* wu = we + static_cast<std::int64_t>(i + I) * rb;
  const std::uint8_t* sg = se + static_cast<std::int64_t>(i) * sb;
  const std::uint8_t* su = se + static_cast<std::int64_t>(i + I) * sb;
  constexpr int kstep = LPR * kKPerLane;

  constexpr int kDedupChunk = 8;
  while (mask || (W64 == 2 && mask1)) {
    int occ[kDedupChunk];
    int chunk = 0;
    while (mask && chunk < kDedupChunk) {
      const int p = __ffsll(static_cast<long long>(mask)) - 1;
      occ[chunk++] = p;
      mask &= mask - 1ull;
    }
    if constexpr (W64 == 2) {
      while (mask1 && chunk < kDedupChunk) {
        const int p = 64 + (__ffsll(static_cast<long long>(mask1)) - 1);
        occ[chunk++] = p;
        mask1 &= mask1 - 1ull;
      }
    }
    const _Float16* xp[kDedupChunk];
    for (int c = 0; c < chunk; ++c) xp[c] = xf16 + static_cast<std::int64_t>(occ[c] / top_k) * H;
    float ag[kDedupChunk] = {0.f};
    float au[kDedupChunk] = {0.f};
    for (int kb = lane * kKPerLane; kb < H; kb += kstep * INF) {
      uint4 wvg[INF], wvu[INF];
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          wvg[u] = load_stream(wg + (k0 >> 1));
          wvu[u] = load_stream(wu + (k0 >> 1));
        }
      }
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < H) {
          const float scg = e8m0_scale(sg[k0 >> 5]);
          const float scu = e8m0_scale(su[k0 >> 5]);
          std::uint32_t pw[16];
          decode32(wvg[u], pw);
          for (int c = 0; c < chunk; ++c) {
            const std::uint32_t* x32 = reinterpret_cast<const std::uint32_t*>(xp[c] + k0);
            ag[c] += dot32_decoded(pw, x32) * scg;
          }
          decode32(wvu[u], pw);
          for (int c = 0; c < chunk; ++c) {
            const std::uint32_t* x32 = reinterpret_cast<const std::uint32_t*>(xp[c] + k0);
            au[c] += dot32_decoded(pw, x32) * scu;
          }
        }
      }
    }
    for (int c = 0; c < chunk; ++c) {
      const float g0 = reduce_lanes<LPR>(ag[c]);
      const float u0 = reduce_lanes<LPR>(au[c]);
      if (lane == 0) {
        const int p = occ[c];
        const float g = round_model(g0, model_bf16), u = round_model(u0, model_bf16);
        const float a = apply_mx_act(g, u, limit, situ_beta, situ_linear_beta) * (topk_w ? topk_w[p] : 1.f);
        inter[static_cast<std::int64_t>(p) * I + i] = static_cast<_Float16>(round_model(a, model_bf16));
      }
    }
  }
}

// Deduplicated down projection for small batches (2 <= T <= 8): 0 LDS, 0 block barriers, reads
// inter [pairs][I] hot from L1/L2 cache, decodes each unique expert's w2 once; combine_kernel sums slots.
template <int LPR, int INF, int W64 = 1>
__global__ __launch_bounds__(kThreads) void moe_mx_down_dedup_kernel(
    const _Float16* __restrict__ inter, const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ expert_map, int pairs, const std::uint8_t* __restrict__ w2,
    const std::uint8_t* __restrict__ s2, float* __restrict__ down_part, int I, int H) {
  const int pair = blockIdx.y;
  const int lane32 = threadIdx.x & 31;
  int e0 = -2, e1 = -2, e2 = -2, e3 = -2;
  if (lane32 < pairs) {
    int t = topk_ids[lane32];
    e0 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if (pairs > 32 && lane32 + 32 < pairs) {
    int t = topk_ids[lane32 + 32];
    e1 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
  }
  if constexpr (W64 == 2) {
    if (pairs > 64 && lane32 + 64 < pairs) {
      int t = topk_ids[lane32 + 64];
      e2 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
    if (pairs > 96 && lane32 + 96 < pairs) {
      int t = topk_ids[lane32 + 96];
      e3 = expert_map ? (t < 0 ? -1 : expert_map[t]) : t;
    }
  }
  int e;
  if constexpr (W64 == 2) {
    e = (pair < 32)   ? __shfl(e0, pair, 32)
        : (pair < 64) ? __shfl(e1, pair - 32, 32)
        : (pair < 96) ? __shfl(e2, pair - 64, 32)
                      : __shfl(e3, pair - 96, 32);
  } else {
    e = (pair < 32) ? __shfl(e0, pair, 32) : __shfl(e1, pair - 32, 32);
  }
  constexpr int rows_per_block = (kThreads / 32) * (32 / LPR);
  const int lane = threadIdx.x % LPR;
  const int h = blockIdx.x * rows_per_block + threadIdx.x / LPR;
  if (e < 0) {
    if (h < H && lane == 0) down_part[static_cast<std::int64_t>(pair) * H + h] = 0.f;
    return;
  }
  std::uint64_t mask = static_cast<std::uint64_t>(__ballot(e0 == e)) & 0xFFFFFFFFull;
  if (pairs > 32) mask |= (static_cast<std::uint64_t>(__ballot(e1 == e)) & 0xFFFFFFFFull) << 32;
  std::uint64_t mask1 = 0ull;
  if constexpr (W64 == 2) {
    if (pairs > 64) mask1 = static_cast<std::uint64_t>(__ballot(e2 == e)) & 0xFFFFFFFFull;
    if (pairs > 96) mask1 |= (static_cast<std::uint64_t>(__ballot(e3 == e)) & 0xFFFFFFFFull) << 32;
    const bool earlier =
        (pair < 64) ? ((mask & ((1ull << pair) - 1ull)) != 0ull)
                    : (mask != 0ull || (mask1 & ((1ull << (pair - 64)) - 1ull)) != 0ull);
    if (earlier || h >= H) return;
  } else {
    if ((mask & ((1ull << pair) - 1ull)) != 0ull || h >= H) return;
  }

  const std::int64_t rb = I / 2, sb = I / 32;
  const std::uint8_t* wr = w2 + (static_cast<std::int64_t>(e) * H + h) * rb;
  const std::uint8_t* sr = s2 + (static_cast<std::int64_t>(e) * H + h) * sb;
  constexpr int kstep = LPR * kKPerLane;

  constexpr int kDedupChunk = 8;
  while (mask || (W64 == 2 && mask1)) {
    int occ[kDedupChunk];
    int chunk = 0;
    while (mask && chunk < kDedupChunk) {
      const int p = __ffsll(static_cast<long long>(mask)) - 1;
      occ[chunk++] = p;
      mask &= mask - 1ull;
    }
    if constexpr (W64 == 2) {
      while (mask1 && chunk < kDedupChunk) {
        const int p = 64 + (__ffsll(static_cast<long long>(mask1)) - 1);
        occ[chunk++] = p;
        mask1 &= mask1 - 1ull;
      }
    }
    const _Float16* ip[kDedupChunk];
    for (int c = 0; c < chunk; ++c) ip[c] = inter + static_cast<std::int64_t>(occ[c]) * I;
    float acc[kDedupChunk] = {0.f};
    for (int kb = lane * kKPerLane; kb < I; kb += kstep * INF) {
      uint4 wv[INF];
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < I) wv[u] = load_stream(wr + (k0 >> 1));
      }
#pragma unroll
      for (int u = 0; u < INF; ++u) {
        const int k0 = kb + u * kstep;
        if (k0 < I) {
          const float sc = e8m0_scale(sr[k0 >> 5]);
          std::uint32_t pw[16];
          decode32(wv[u], pw);
          for (int c = 0; c < chunk; ++c) {
            const std::uint32_t* x32 = reinterpret_cast<const std::uint32_t*>(ip[c] + k0);
            acc[c] += dot32_decoded(pw, x32) * sc;
          }
        }
      }
    }
    for (int c = 0; c < chunk; ++c) {
      const float v = reduce_lanes<LPR>(acc[c]);
      if (lane == 0) down_part[static_cast<std::int64_t>(occ[c]) * H + h] = v;
    }
  }
}

__global__ __launch_bounds__(kThreads) void moe_mx_combine_kernel(
    const float* __restrict__ down_part, int top_k, void* __restrict__ out, std::int64_t out_stride, int out_fmt,
    int H) {
  const int h = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  const int t = static_cast<int>(blockIdx.y);
  if (h >= H) return;
  float v = 0.f;
  const float* base = down_part + static_cast<std::int64_t>(t) * top_k * H + h;
  for (int s = 0; s < top_k; ++s) v += base[static_cast<std::int64_t>(s) * H];
  const std::int64_t o = static_cast<std::int64_t>(t) * out_stride + h;
  if (out_fmt == 2) static_cast<float*>(out)[o] = v;
  else if (out_fmt == 1) static_cast<std::uint16_t*>(out)[o] = f_to_bf16(v);
  else static_cast<_Float16*>(out)[o] = static_cast<_Float16>(v);
}

// Dequantise rows [0, N) of an MXFP4 matrix to 16-bit floats (prefill fallback / tests).
__global__ __launch_bounds__(kThreads) void mx_dequant_kernel(const std::uint8_t* __restrict__ w,
                                                              const std::uint8_t* __restrict__ s, std::int64_t N, int K,
                                                              std::uint16_t* __restrict__ out, bool bf) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;  // one 8-code word each
  const std::int64_t words = N * (K / 8);
  if (idx >= words) return;
  const std::int64_t n = idx / (K / 8);
  const int k0 = static_cast<int>(idx % (K / 8)) * 8;
  std::uint32_t p[4];
  e2m1x8(reinterpret_cast<const std::uint32_t*>(w)[idx], p);
  const float sc = e8m0_scale(s[n * (K / 32) + (k0 >> 5)]);
  std::uint16_t* o = out + n * K + k0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const h2 v = __builtin_bit_cast(h2, p[j]);
    const float a = static_cast<float>(v.x) * sc, b = static_cast<float>(v.y) * sc;
    o[2 * j] = bf ? f_to_bf16(a) : __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(a));
    o[2 * j + 1] = bf ? f_to_bf16(b) : __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(b));
  }
}

// DeepSeek clamped SwiGLU for the prefill path: c1 [rows][2I] bf16 (gate | up) -> inter [rows][I] bf16.
// Vectorized 8 bf16s (16 bytes) per thread when I % 8 == 0.
__global__ __launch_bounds__(kThreads) void swiglu_clamp_vec8_kernel(const std::uint16_t* __restrict__ c1,
                                                                     std::uint16_t* __restrict__ inter,
                                                                     std::int64_t rows, int I, float limit) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  const int vcols = I >> 3;
  if (idx >= rows * vcols) return;
  const std::int64_t r = idx / vcols;
  const int c = static_cast<int>(idx % vcols) << 3;
  const uint4 gv = *reinterpret_cast<const uint4*>(c1 + r * 2 * I + c);
  const uint4 uv = *reinterpret_cast<const uint4*>(c1 + r * 2 * I + I + c);
  const std::uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
  const std::uint32_t uw[4] = {uv.x, uv.y, uv.z, uv.w};
  std::uint32_t ow[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float g0 = bf16_to_f(static_cast<std::uint16_t>(gw[j] & 0xFFFFu));
    float g1 = bf16_to_f(static_cast<std::uint16_t>(gw[j] >> 16));
    float u0 = bf16_to_f(static_cast<std::uint16_t>(uw[j] & 0xFFFFu));
    float u1 = bf16_to_f(static_cast<std::uint16_t>(uw[j] >> 16));
    const std::uint16_t o0 = f_to_bf16(apply_mx_act(g0, u0, limit, 0.f, 0.f));
    const std::uint16_t o1 = f_to_bf16(apply_mx_act(g1, u1, limit, 0.f, 0.f));
    ow[j] = static_cast<std::uint32_t>(o0) | (static_cast<std::uint32_t>(o1) << 16);
  }
  *reinterpret_cast<uint4*>(inter + r * I + c) = uint4{ow[0], ow[1], ow[2], ow[3]};
}

__global__ __launch_bounds__(kThreads) void swiglu_clamp_kernel(const std::uint16_t* __restrict__ c1,
                                                                std::uint16_t* __restrict__ inter, std::int64_t rows,
                                                                int I, float limit) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= rows * I) return;
  const std::int64_t r = i / I;
  const int c = static_cast<int>(i % I);
  const float g = bf16_to_f(c1[r * 2 * I + c]), u = bf16_to_f(c1[r * 2 * I + I + c]);
  inter[i] = f_to_bf16(apply_mx_act(g, u, limit, 0.f, 0.f));
}

// Clamped squared-ReLU for non-gated prefill MoE: c1 [rows][I] bf16 -> inter [rows][I] bf16 (in-place safe).
__global__ __launch_bounds__(kThreads) void clamped_relu2_vec8_kernel(const std::uint16_t* __restrict__ c1,
                                                                      std::uint16_t* __restrict__ inter,
                                                                      std::int64_t nvec, float limit) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (idx >= nvec) return;
  const uint4 v = reinterpret_cast<const uint4*>(c1)[idx];
  const std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
  std::uint32_t ow[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float x0 = bf16_to_f(static_cast<std::uint16_t>(w[j] & 0xFFFFu));
    const float x1 = bf16_to_f(static_cast<std::uint16_t>(w[j] >> 16));
    const std::uint16_t o0 = f_to_bf16(apply_clamped_relu2(x0, limit, true));
    const std::uint16_t o1 = f_to_bf16(apply_clamped_relu2(x1, limit, true));
    ow[j] = static_cast<std::uint32_t>(o0) | (static_cast<std::uint32_t>(o1) << 16);
  }
  reinterpret_cast<uint4*>(inter)[idx] = uint4{ow[0], ow[1], ow[2], ow[3]};
}

__global__ __launch_bounds__(kThreads) void clamped_relu2_kernel(const std::uint16_t* __restrict__ c1,
                                                                 std::uint16_t* __restrict__ inter, std::int64_t n,
                                                                 float limit) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= n) return;
  inter[i] = f_to_bf16(apply_clamped_relu2(bf16_to_f(c1[i]), limit, true));
}

// 1-pass deterministic BF16 top-k combine for prefill MoE: c3 [T][top_k][H] -> out [T][H] bf16.
// Sums in ascending slot order in fp32, rounded once to bf16, vectorized 8 bf16s (16 B) per thread.
__global__ __launch_bounds__(kThreads) void moe_combine_bf16_vec8_kernel(const std::uint16_t* __restrict__ c3,
                                                                         std::uint16_t* __restrict__ out, int T,
                                                                         int top_k, int H) {
  const int vcols = H >> 3;
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(T) * vcols) return;
  const int t = static_cast<int>(idx / vcols);
  const int c = static_cast<int>(idx % vcols) << 3;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const std::uint16_t* base = c3 + static_cast<std::int64_t>(t) * top_k * H + c;
  for (int s = 0; s < top_k; ++s) {
    const uint4 v = *reinterpret_cast<const uint4*>(base + static_cast<std::int64_t>(s) * H);
    acc[0] += bf16_to_f(static_cast<std::uint16_t>(v.x & 0xFFFFu));
    acc[1] += bf16_to_f(static_cast<std::uint16_t>(v.x >> 16));
    acc[2] += bf16_to_f(static_cast<std::uint16_t>(v.y & 0xFFFFu));
    acc[3] += bf16_to_f(static_cast<std::uint16_t>(v.y >> 16));
    acc[4] += bf16_to_f(static_cast<std::uint16_t>(v.z & 0xFFFFu));
    acc[5] += bf16_to_f(static_cast<std::uint16_t>(v.z >> 16));
    acc[6] += bf16_to_f(static_cast<std::uint16_t>(v.w & 0xFFFFu));
    acc[7] += bf16_to_f(static_cast<std::uint16_t>(v.w >> 16));
  }
  uint4 ov;
  ov.x = static_cast<std::uint32_t>(f_to_bf16(acc[0])) | (static_cast<std::uint32_t>(f_to_bf16(acc[1])) << 16);
  ov.y = static_cast<std::uint32_t>(f_to_bf16(acc[2])) | (static_cast<std::uint32_t>(f_to_bf16(acc[3])) << 16);
  ov.z = static_cast<std::uint32_t>(f_to_bf16(acc[4])) | (static_cast<std::uint32_t>(f_to_bf16(acc[5])) << 16);
  ov.w = static_cast<std::uint32_t>(f_to_bf16(acc[6])) | (static_cast<std::uint32_t>(f_to_bf16(acc[7])) << 16);
  *reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(t) * H + c) = ov;
}

void check(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

}  // namespace

namespace {
MxConfig g_cfg;       // decode launch shape (mx_set_config / tests); defaults tuned on gfx1151
bool g_cfg_override = false;

template <int LPR, int INF>
void launch_gu(const MoeMx& a, int pairs, hipStream_t s) {
  constexpr int rpb = (kThreads / 32) * (32 / LPR);
  hipLaunchKernelGGL((moe_mx_gate_up_kernel<LPR, INF>), dim3((a.I + rpb - 1) / rpb, pairs), dim3(kThreads),
                     a.H * sizeof(_Float16), s, a.x, a.x_stride, a.x_bf16, a.topk_ids, a.topk_w, a.expert_map,
                     a.top_k, a.w13, a.s13, reinterpret_cast<_Float16*>(a.inter), a.I, a.H, a.limit, a.situ_beta,
                     a.situ_linear_beta, a.model_bf16);
}

template <int LPR, int INF>
void launch_up_relu2(const MoeMx& a, int pairs, hipStream_t s) {
  constexpr int rpb = (kThreads / 32) * (32 / LPR);
  hipLaunchKernelGGL((moe_mx_up_relu2_kernel<LPR, INF>), dim3((a.I + rpb - 1) / rpb, pairs), dim3(kThreads),
                     a.H * sizeof(_Float16), s, a.x, a.x_stride, a.x_bf16, a.topk_ids, a.topk_w, a.expert_map,
                     a.top_k, a.w13, a.s13, reinterpret_cast<_Float16*>(a.inter), a.I, a.H, a.limit, a.model_bf16);
}

template <int LPR, int INF>
void launch_up_relu2_dedup(const MoeMx& a, int pairs, hipStream_t s) {
  constexpr int rpb = (kThreads / 32) * (32 / LPR);
  if (pairs <= 64) {
    hipLaunchKernelGGL((moe_mx_up_relu2_dedup_kernel<LPR, INF, 1>), dim3((a.I + rpb - 1) / rpb, pairs),
                       dim3(kThreads), 0, s, reinterpret_cast<const _Float16*>(a.down_part), a.topk_ids, a.topk_w,
                       a.expert_map, a.top_k, pairs, a.w13, a.s13, reinterpret_cast<_Float16*>(a.inter), a.I, a.H,
                       a.limit, a.model_bf16);
  } else {
    hipLaunchKernelGGL((moe_mx_up_relu2_dedup_kernel<LPR, INF, 2>), dim3((a.I + rpb - 1) / rpb, pairs),
                       dim3(kThreads), 0, s, reinterpret_cast<const _Float16*>(a.down_part), a.topk_ids, a.topk_w,
                       a.expert_map, a.top_k, pairs, a.w13, a.s13, reinterpret_cast<_Float16*>(a.inter), a.I, a.H,
                       a.limit, a.model_bf16);
  }
}

template <int LPR, int INF>
void launch_dn(const MoeMx& a, int waves, hipStream_t s) {
  constexpr int rpw = 32 / LPR;
  hipLaunchKernelGGL((moe_mx_down_kernel<LPR, INF>), dim3((a.H + rpw - 1) / rpw, a.T), dim3(32 * waves), 0, s,
                     reinterpret_cast<const _Float16*>(a.inter), a.topk_ids, a.expert_map, a.top_k, a.w2, a.s2, a.out,
                     a.out_stride, a.out_fmt, a.I, a.H);
}

template <int LPR, int INF>
void launch_gu_dedup(const MoeMx& a, int pairs, hipStream_t s) {
  constexpr int rpb = (kThreads / 32) * (32 / LPR);
  if (pairs <= 64) {
    hipLaunchKernelGGL((moe_mx_gate_up_dedup_kernel<LPR, INF, 1>), dim3((a.I + rpb - 1) / rpb, pairs),
                       dim3(kThreads), 0, s, reinterpret_cast<const _Float16*>(a.down_part), a.topk_ids, a.topk_w,
                       a.expert_map, a.top_k, pairs, a.w13, a.s13, reinterpret_cast<_Float16*>(a.inter), a.I, a.H,
                       a.limit, a.situ_beta, a.situ_linear_beta, a.model_bf16);
  } else {
    hipLaunchKernelGGL((moe_mx_gate_up_dedup_kernel<LPR, INF, 2>), dim3((a.I + rpb - 1) / rpb, pairs),
                       dim3(kThreads), 0, s, reinterpret_cast<const _Float16*>(a.down_part), a.topk_ids, a.topk_w,
                       a.expert_map, a.top_k, pairs, a.w13, a.s13, reinterpret_cast<_Float16*>(a.inter), a.I, a.H,
                       a.limit, a.situ_beta, a.situ_linear_beta, a.model_bf16);
  }
}

template <int LPR, int INF>
void launch_dn_dedup(const MoeMx& a, int pairs, hipStream_t s) {
  constexpr int rpb = (kThreads / 32) * (32 / LPR);
  if (pairs <= 64) {
    hipLaunchKernelGGL((moe_mx_down_dedup_kernel<LPR, INF, 1>), dim3((a.H + rpb - 1) / rpb, pairs),
                       dim3(kThreads), 0, s, reinterpret_cast<const _Float16*>(a.inter), a.topk_ids, a.expert_map,
                       pairs, a.w2, a.s2, a.down_part, a.I, a.H);
  } else {
    hipLaunchKernelGGL((moe_mx_down_dedup_kernel<LPR, INF, 2>), dim3((a.H + rpb - 1) / rpb, pairs),
                       dim3(kThreads), 0, s, reinterpret_cast<const _Float16*>(a.inter), a.topk_ids, a.expert_map,
                       pairs, a.w2, a.s2, a.down_part, a.I, a.H);
  }
}

#define MX_DISPATCH(fn, lpr, inf, ...)                                              \
  do {                                                                              \
    if (lpr == 4 && inf == 2) fn<4, 2>(__VA_ARGS__);                                \
    else if (lpr == 4 && inf == 4) fn<4, 4>(__VA_ARGS__);                           \
    else if (lpr == 8 && inf == 2) fn<8, 2>(__VA_ARGS__);                           \
    else if (lpr == 8 && inf == 4) fn<8, 4>(__VA_ARGS__);                           \
    else if (lpr == 8 && inf == 8) fn<8, 8>(__VA_ARGS__);                           \
    else if (lpr == 16 && inf == 2) fn<16, 2>(__VA_ARGS__);                         \
    else if (lpr == 16 && inf == 4) fn<16, 4>(__VA_ARGS__);                         \
    else if (lpr == 32 && inf == 2) fn<32, 2>(__VA_ARGS__);                         \
    else throw std::runtime_error("moe_mxfp4: unsupported lanes-per-row/inflight"); \
  } while (0)
}  // namespace

void mx_set_config(const MxConfig& c) {
  g_cfg = c;
  g_cfg_override = true;
}

void moe_mxfp4(const MoeMx& a, hipStream_t s) {
  if (a.H % 256 != 0 || a.I % 32 != 0) throw std::runtime_error("moe_mxfp4: H must be a multiple of 256, I of 32");
  const int pairs = a.T * a.top_k;
  if (pairs == 0) return;
  const MxConfig& c = g_cfg;
  if (a.T >= 2 && a.T <= 8 && pairs <= 128 && a.down_part != nullptr) {
    hipLaunchKernelGGL(x_to_f16_kernel, dim3((a.T * a.H + kThreads - 1) / kThreads), dim3(kThreads), 0, s, a.x,
                       a.x_stride, a.x_bf16, reinterpret_cast<_Float16*>(a.down_part), a.T, a.H);
    check("x_to_f16");
    if (a.non_gated) {
      const int gu_lpr = (!g_cfg_override && (a.H % 512 != 0) && (a.H % 256 == 0)) ? 8 : c.gu_lpr;
      const int gu_inf = (!g_cfg_override && (a.H % 512 != 0) && (a.H % 256 == 0)) ? 4 : c.gu_inf;
      MX_DISPATCH(launch_up_relu2_dedup, gu_lpr, gu_inf, a, pairs, s);
      check("moe_mx_up_relu2_dedup");
    } else {
      MX_DISPATCH(launch_gu_dedup, c.gu_lpr, c.gu_inf, a, pairs, s);
      check("moe_mx_gate_up_dedup");
    }
    // For short intermediate rows (I <= 640, e.g. LingSante-3.1-flash I=640, LingSante-3.1-air-VL I=384),
    // dn_lpr=8 doubles active rows/wave and eliminates tail-lane waste (+6-11% faster, ~205 GB/s).
    const int dn_lpr = (!g_cfg_override && a.I <= 640) ? 8 : c.dn_lpr;
    const int dn_inf = (!g_cfg_override && a.I <= 640) ? 4 : c.dn_inf;
    MX_DISPATCH(launch_dn_dedup, dn_lpr, dn_inf, a, pairs, s);
    check("moe_mx_down_dedup");
    hipLaunchKernelGGL(moe_mx_combine_kernel, dim3((a.H + kThreads - 1) / kThreads, a.T), dim3(kThreads), 0, s,
                       a.down_part, a.top_k, a.out, a.out_stride, a.out_fmt, a.H);
    check("moe_mx_combine");
    return;
  }
  if (a.non_gated) {
    const int gu_lpr = (!g_cfg_override && (a.H % 512 != 0) && (a.H % 256 == 0))
                           ? 8
                           : ((!g_cfg_override && a.T == 1 && a.H >= 2560) ? 32 : c.gu_lpr);
    const int gu_inf = (!g_cfg_override && (a.H % 512 != 0) && (a.H % 256 == 0))
                           ? 4
                           : ((!g_cfg_override && a.T == 1 && a.H >= 2560) ? 2 : c.gu_inf);
    MX_DISPATCH(launch_up_relu2, gu_lpr, gu_inf, a, pairs, s);
    check("moe_mx_up_relu2");
  } else {
    // At T=1 with H >= 2560, whole-wave gu=(32, 2) streams sequentially without 2 KiB row aliasing (+6-25%).
    const int gu_lpr = (!g_cfg_override && a.T == 1 && a.H >= 2560) ? 32 : c.gu_lpr;
    const int gu_inf = (!g_cfg_override && a.T == 1 && a.H >= 2560) ? 2 : c.gu_inf;
    MX_DISPATCH(launch_gu, gu_lpr, gu_inf, a, pairs, s);
    check("moe_mx_gate_up");
  }
  int waves = c.dn_waves > 0 ? c.dn_waves : a.top_k;
  if (!g_cfg_override && a.T == 1 && a.I <= 640) waves = 4;
  waves = waves < 1 ? 1 : (waves > kThreads / 32 ? kThreads / 32 : waves);
  MX_DISPATCH(launch_dn, c.dn_lpr, c.dn_inf, a, waves, s);
  check("moe_mx_down");
}

void swiglu_clamp(const std::uint16_t* c1, std::uint16_t* inter, std::int64_t rows, int I, float limit, hipStream_t s) {
  const std::int64_t n = rows * I;
  if (n == 0) return;
  if ((I & 7) == 0 && (((reinterpret_cast<std::uintptr_t>(c1) | reinterpret_cast<std::uintptr_t>(inter)) & 15u) == 0)) {
    const std::int64_t nv = rows * (I >> 3);
    hipLaunchKernelGGL(swiglu_clamp_vec8_kernel, dim3(static_cast<unsigned>((nv + kThreads - 1) / kThreads)),
                       dim3(kThreads), 0, s, c1, inter, rows, I, limit);
  } else {
    hipLaunchKernelGGL(swiglu_clamp_kernel, dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads)), dim3(kThreads),
                       0, s, c1, inter, rows, I, limit);
  }
  check("swiglu_clamp");
}

void clamped_relu2(const std::uint16_t* c1, std::uint16_t* inter, std::int64_t rows, int I, float limit, hipStream_t s) {
  const std::int64_t n = rows * I;
  if (n == 0) return;
  if ((n & 7) == 0 && (((reinterpret_cast<std::uintptr_t>(c1) | reinterpret_cast<std::uintptr_t>(inter)) & 15u) == 0)) {
    const std::int64_t nv = n >> 3;
    hipLaunchKernelGGL(clamped_relu2_vec8_kernel, dim3(static_cast<unsigned>((nv + kThreads - 1) / kThreads)),
                       dim3(kThreads), 0, s, c1, inter, nv, limit);
  } else {
    hipLaunchKernelGGL(clamped_relu2_kernel, dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads)), dim3(kThreads),
                       0, s, c1, inter, n, limit);
  }
  check("clamped_relu2");
}

void moe_combine_bf16(const std::uint16_t* c3, std::uint16_t* out, int T, int top_k, int H, hipStream_t s) {
  if (T <= 0 || H <= 0) return;
  if ((H & 7) != 0) throw std::runtime_error("moe_combine_bf16: H must be a multiple of 8");
  const std::int64_t nv = static_cast<std::int64_t>(T) * (H >> 3);
  hipLaunchKernelGGL(moe_combine_bf16_vec8_kernel, dim3(static_cast<unsigned>((nv + kThreads - 1) / kThreads)),
                     dim3(kThreads), 0, s, c3, out, T, top_k, H);
  check("moe_combine_bf16");
}

void mx_dequant(const std::uint8_t* w, const std::uint8_t* sc, std::int64_t N, int K, std::uint16_t* out, bool bf16,
                hipStream_t s) {
  if (K % 32 != 0) throw std::runtime_error("mx_dequant: K must be a multiple of 32");
  const std::int64_t words = N * (K / 8);
  hipLaunchKernelGGL(mx_dequant_kernel, dim3(static_cast<unsigned>((words + kThreads - 1) / kThreads)),
                     dim3(kThreads), 0, s, w, sc, N, K, out, bf16);
  check("mx_dequant");
}

}  // namespace strix_kernels
