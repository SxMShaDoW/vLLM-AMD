// SPDX-License-Identifier: Apache-2.0
// Rotated W4A4 (IU4 x IU4) grouped MoE prefill kernels for MXFP4 experts on gfx1151 (RDNA 3.5, wave32).
//
// Algorithm, rotated block-128 Hadamard quantization contract (dense-iu4a4-rot-v1), per-32 integer
// activation scales, streaming weight encoder (stream_codes_kernel), and v_wmma_i32_16x16x16_iu4
// grouped GEMM inner loop (block_dot) derived from Strix Engine / Kirei:
//   https://github.com/hyukudan/strix-halo-engine-lab (Apache License 2.0, author: hyukudan & contributors,
//   commit eb8dc7de7000019e04d2f0c24321e6b786f7c499, src/core/iu4a4_rot.hpp, src/core/iu4a4_dense.hpp,
//   and src/moe_core/grouped_iu4a4_csr.hpp).
//
// Two-stage separation (matching Strix Engine's zero-spill register budget on gfx1151):
//   1. moe_w4a4_encode_mxfp4_kernel: lightweight kernel (~40 VGPRs) that reads native MXFP4 weights
//      (E2M1 + E8M0), runs Strix Engine's 16-lane DPP fwht128 + filtered A4 quantization, and writes
//      fragment-ordered int4 codes [E][K_pad/16][N/16][16][8] + block steps [E][K_pad/128][N/16][2][8]
//      into a reusable single-layer scratch buffer.
//   2. moe_w4a4_gemm_kernel: pure Strix Engine grouped_gemm_kernel with coalesced 16-byte global loads
//      into double-buffered LDS and v_wmma_i32_16x16x16_iu4 block_dot (no VGPR spills).
//
// Opt-in via VLLM_STRIX_MOE_W4A4=gate_up (gate_up in W4A4, down in exact BF16 WMMA — matches Strix
// Engine #1548 L:down fallback) or VLLM_STRIX_MOE_W4A4=1 (both gate_up and down in W4A4).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels.hpp"
#include "third_party/strix_engine/a4_tiles.hpp"
#include "third_party/strix_engine/hip_wave32_dpp.hpp"
#include "third_party/strix_engine/integer_math.hpp"

namespace strix_kernels {
namespace {

namespace a4 = strix::core::a4_tiles;
namespace im = strix::core::integer_math;
namespace dpp = strix::hip_wave32_dpp;

using I2 = int __attribute__((ext_vector_type(2)));
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
using F4 = float __attribute__((ext_vector_type(4)));
typedef const __attribute__((address_space(1))) I4 GI4;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));

constexpr unsigned kBlock = 128U;
constexpr unsigned kGroupsPerBlock = 4U;  // 32 inputs per activation group
constexpr int kUMax = 255;
constexpr unsigned kUnitBytes = 2048U;    // 8 W tiles (1024 B) + 8 X tiles (1024 B) per K16 unit
constexpr unsigned kCodeBytes = 8U * kUnitBytes;  // 16384 B
constexpr unsigned kSideBytes = 1024U;    // 512 B W steps (128 floats) + 512 B X u-words (128 uint32)
constexpr unsigned kBlockBytes = kCodeBytes + kSideBytes;  // 17408 B

__device__ __forceinline__ float bf16_to_f32(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16U);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16(float v) {
  std::uint32_t u = __float_as_uint(v);
  if ((u & 0x7F800000u) == 0x7F800000u) return static_cast<std::uint16_t>((u >> 16U) | ((u & 0xFFFFu) ? 0x40u : 0u));
  u += 0x7FFFu + ((u >> 16U) & 1u);
  return static_cast<std::uint16_t>(u >> 16U);
}

__device__ __forceinline__ float fmax_(float a, float b) { return b > a ? b : a; }

// Pack 8 signed 4-bit codes in [-8, 7] into one 32-bit word (low nibble = element 0).
// From Strix Engine grouped_iu4a4_csr.hpp (pack_codes8, Apache-2.0).
__device__ __forceinline__ std::uint32_t pack_codes8(const int (&c)[8]) {
  std::uint32_t w = 0U;
#pragma unroll
  for (int j = 7; j >= 0; --j) w = (w << 4U) + static_cast<std::uint32_t>(c[j]);
  return (w + 0x88888888U) ^ 0x88888888U;
}

// Fragment byte offset in IU4 tile layout [K_pad/16][N/16][16][8] (Strix Engine iu4a4_rot::pack_byte).
__device__ __forceinline__ std::size_t pack_byte(unsigned k, unsigned n, unsigned N) {
  return ((static_cast<std::size_t>(k / 16U) * (N / 16U) + n / 16U) * 16U + (n & 15U)) * 8U + ((k & 15U) >> 1U);
}

// Step offset in Strix Engine iu4a4_dense::step_index layout [K_pad/128][N/16][2][8].
__device__ __forceinline__ std::size_t step_index(unsigned b, unsigned n, unsigned N) {
  return ((static_cast<std::size_t>(b) * (N / 16U) + n / 16U) * 2U + (n & 1U)) * 8U + ((n & 15U) >> 1U);
}

// Eight E2M1 nibbles -> 8 FP32 values scaled by E8M0 exponent `sc`.
__device__ __forceinline__ void decode_mxfp4_8(std::uint32_t w, std::uint8_t sc, float (&v)[8]) {
  const std::uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4U) & 0x0F0F0F0Fu;
  const std::uint32_t xl = ((lo & 0x07070707u) << 1U) | ((lo & 0x08080808u) << 4U);
  const std::uint32_t xh = ((hi & 0x07070707u) << 1U) | ((hi & 0x08080808u) << 4U);
  const std::uint32_t p[4] = {
      __builtin_amdgcn_perm(xh, xl, 0x040C000Cu),
      __builtin_amdgcn_perm(xh, xl, 0x050C010Cu),
      __builtin_amdgcn_perm(xh, xl, 0x060C020Cu),
      __builtin_amdgcn_perm(xh, xl, 0x070C030Cu),
  };
  const float s = (sc < 241U) ? __uint_as_float(static_cast<std::uint32_t>(sc + 14U) << 23U)
                              : (16384.0f * __uint_as_float(static_cast<std::uint32_t>(sc) << 23U));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const h2 pair = __builtin_bit_cast(h2, p[i]);
    v[2 * i] = static_cast<float>(pair[0]) * s;
    v[2 * i + 1] = static_cast<float>(pair[1]) * s;
  }
}

// Stage 1: Stream-encode MXFP4 expert weights [E][N][K_real/2] + E8M0 [E][N][K_real/32] into
// Strix Engine's rotated fragment-ordered u4 layout + float block steps.
// Grid: dim3(N / 16, K_pad / 128, E), blockDim: 256 (16 half-waves x 16 lanes = 16 columns x 128 inputs).
__global__ __launch_bounds__(256) void encode_mxfp4_kernel(
    const std::uint8_t* __restrict__ W, const std::uint8_t* __restrict__ S,
    std::uint8_t* __restrict__ w_codes, float* __restrict__ w_steps,
    unsigned N, unsigned K_real, unsigned K_pad) {
#pragma clang fp contract(off)
  const unsigned half = threadIdx.x >> 4U;
  const unsigned sub = threadIdx.x & 15U;
  const unsigned col = blockIdx.x * 16U + half;
  const unsigned b = blockIdx.y;
  const unsigned e = blockIdx.z;

  const unsigned k = b * kBlock + sub * 8U;
  float v[8];
  if (k < K_real) {
    const std::size_t row_idx = static_cast<std::size_t>(e) * N + col;
    const std::uint32_t w4 = *reinterpret_cast<const std::uint32_t*>(W + row_idx * (K_real / 2U) + k / 2U);
    const std::uint8_t sc = S[row_idx * (K_real / 32U) + k / 32U];
    decode_mxfp4_8(w4, sc, v);
  } else {
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) v[j] = 0.0f;
  }

  a4::Emu<32U, true>::fwht(v);
  float amax = 0.0f;
#pragma unroll
  for (unsigned j = 0; j < 8U; ++j) amax = fmax_(amax, a4::fabs_(v[j]));
  amax = fmax_(amax, dpp::xor32<1U, dpp::DppExchange>(amax));
  amax = fmax_(amax, dpp::xor32<2U, dpp::DppExchange>(amax));
  amax = fmax_(amax, dpp::xor32<4U, dpp::DppExchange>(amax));
  amax = fmax_(amax, dpp::xor32<8U, dpp::DppExchange>(amax));
  const float step = im::a4_step_f(amax);

  int code[8];
  im::a4_codes_f<-7>(v, step, code);
  const std::size_t code_stride = static_cast<std::size_t>(N) * (K_pad / 2U);
  const std::size_t step_stride = static_cast<std::size_t>(N) * (K_pad / kBlock);

  // Stage 16 cols x 128 inputs (1 KiB) in LDS so global stores emit 128B-coalesced cachelines per wave.
  __shared__ std::uint32_t s_tile[8][32];
  s_tile[sub >> 1U][half * 2U + (sub & 1U)] = pack_codes8(code);
  if (sub == 0U) {
    w_steps[static_cast<std::size_t>(e) * step_stride + step_index(b, col, N)] = step;
  }
  __syncthreads();
  const unsigned u = threadIdx.x >> 5U;    // K16 unit 0..7
  const unsigned w_idx = threadIdx.x & 31U; // 32 x u32 = 128 contiguous bytes for this 16-col tile
  const std::size_t dst_u =
      (static_cast<std::size_t>(b * 8U + u) * (N / 16U) + blockIdx.x) * 32U + w_idx;
  reinterpret_cast<std::uint32_t*>(w_codes + static_cast<std::size_t>(e) * code_stride)[dst_u] = s_tile[u][w_idx];
}

// Row-major BF16 activation quantizer (dense-iu4a4-rot-v1 contract from Strix Engine iu4a4_dense.hpp).
template <unsigned kSteps>
__global__ __launch_bounds__(256) void quantise_bf16_cta_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride,
    std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ u_out, float* __restrict__ base_out,
    unsigned rows, unsigned K_real, unsigned K_pad) {
#pragma clang fp contract(off)
  const unsigned row = blockIdx.x;
  if (row >= rows) return;
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 5U, lane = tid & 31U;
  const unsigned half = lane >> 4U, sub = lane & 15U;
  const unsigned blocks = K_pad / kBlock;
  const unsigned steps = (blocks + 1U) / 2U;
  const std::uint16_t* xr = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(x_stride);

  float v[kSteps][8];
  float amax_m = 0.0f, bad = 0.0f;
  unsigned bad_k = 0xFFFFFFFFU;

#pragma unroll
  for (unsigned q = 0; q < kSteps; ++q) {
    const unsigned step_idx = wave + 8U * q;
    const unsigned blk = 2U * step_idx + half;
    const unsigned k0 = blk * kBlock + sub * 8U;
    if (blk < blocks && k0 < K_real) {
      if (k0 + 8U <= K_real && ((reinterpret_cast<std::uintptr_t>(xr + k0) & 15U) == 0U)) {
        const uint4 raw = *reinterpret_cast<const uint4*>(xr + k0);
        const std::uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
          v[q][2U * j] = bf16_to_f32(static_cast<std::uint16_t>(w[j] & 0xFFFFu));
          v[q][2U * j + 1U] = bf16_to_f32(static_cast<std::uint16_t>(w[j] >> 16U));
        }
      } else {
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) v[q][j] = (k0 + j < K_real) ? bf16_to_f32(xr[k0 + j]) : 0.0f;
      }
    } else {
#pragma unroll
      for (unsigned j = 0; j < 8U; ++j) v[q][j] = 0.0f;
    }
    if (step_idx < steps) {
      a4::Emu<32U, true>::fwht(v[q]);
#pragma unroll
      for (unsigned j = 0; j < 8U; ++j) {
        const float m = a4::fabs_(v[q][j]);
        if (!(m <= 3.402823466e38f)) {
          const unsigned k = k0 + j;
          if (k < bad_k) { bad_k = k; bad = v[q][j]; }
        } else {
          amax_m = fmax_(amax_m, m);
        }
      }
    }
  }
#pragma unroll
  for (unsigned d = 1U; d < 32U; d *= 2U) {
    amax_m = fmax_(amax_m, __shfl_xor(amax_m, static_cast<int>(d), 32));
    const unsigned ok = static_cast<unsigned>(__shfl_xor(static_cast<int>(bad_k), static_cast<int>(d), 32));
    const float ov = __shfl_xor(bad, static_cast<int>(d), 32);
    if (ok < bad_k) { bad_k = ok; bad = ov; }
  }
  __shared__ float s_amax[8], s_bad[8];
  __shared__ unsigned s_badk[8];
  if (lane == 0U) { s_amax[wave] = amax_m; s_bad[wave] = bad; s_badk[wave] = bad_k; }
  __syncthreads();
  for (unsigned o = 0; o < 8U; ++o) {
    amax_m = fmax_(amax_m, s_amax[o]);
    if (s_badk[o] < bad_k) { bad_k = s_badk[o]; bad = s_bad[o]; }
  }
  const bool finite = (bad_k == 0xFFFFFFFFU);
  const float base = finite ? (amax_m / (7.0f * static_cast<float>(kUMax))) : bad;
  if (tid == 0U) base_out[row] = base;
  const bool coded = finite && base > 0.0f;

  std::uint8_t* cr = codes + static_cast<std::size_t>(row) * (K_pad / 2U);
  std::uint32_t* ur = u_out + static_cast<std::size_t>(row) * blocks;

#pragma unroll
  for (unsigned q = 0; q < kSteps; ++q) {
    const unsigned step_idx = wave + 8U * q;
    if (step_idx >= steps) continue;
    const unsigned blk = 2U * step_idx + half;
    float amax = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) amax = fmax_(amax, a4::fabs_(v[q][j]));
    amax = fmax_(amax, dpp::xor32<1U, dpp::DppExchange>(amax));
    amax = fmax_(amax, dpp::xor32<2U, dpp::DppExchange>(amax));
    int ug = 1;
    if (coded && amax > 0.0f) {
      const float qq = amax / (7.0f * base);
      ug = qq >= static_cast<float>(kUMax) ? kUMax : static_cast<int>(::ceilf(qq));
      if (ug < 1) ug = 1;
    }
    const float step = base * static_cast<float>(ug);
    int code[8];
    if (coded) {
      im::a4_codes_f<-7>(v[q], step, code);
    } else {
#pragma unroll
      for (unsigned j = 0; j < 8U; ++j) code[j] = 0;
    }
    const std::uint32_t packed = pack_codes8(code);
    const unsigned hb = lane & 16U;
    const std::uint32_t uw =
        static_cast<std::uint32_t>(__shfl(ug, static_cast<int>(hb), 32)) |
        (static_cast<std::uint32_t>(__shfl(ug, static_cast<int>(hb + 4U), 32)) << 8U) |
        (static_cast<std::uint32_t>(__shfl(ug, static_cast<int>(hb + 8U), 32)) << 16U) |
        (static_cast<std::uint32_t>(__shfl(ug, static_cast<int>(hb + 12U), 32)) << 24U);
    if (blk < blocks) {
      *reinterpret_cast<std::uint32_t*>(cr + blk * 64U + sub * 4U) = packed;
      if (sub == 0U) ur[blk] = uw;
    }
  }
}

// Inner block dot product on one staged 128-input LDS block (from Strix Engine iu4a4_dense.hpp).
template <unsigned kTw, unsigned kTm>
__device__ __forceinline__ void block_dot(const std::uint8_t* buf, unsigned wn, unsigned wm,
                                          unsigned l16, unsigned hi, float (&acc)[kTw][kTm][8]) {
  const I2* wl = reinterpret_cast<const I2*>(buf + wn * (kTw * 128U) + l16 * 8U);
  const I2* xl = reinterpret_cast<const I2*>(buf + 1024U + wm * (kTm * 128U) + l16 * 8U);
  const std::uint8_t* sd = buf + kCodeBytes;
  std::uint32_t ub[kTm];
#pragma unroll
  for (unsigned j = 0; j < kTm; ++j)
    ub[j] = reinterpret_cast<const std::uint32_t*>(sd + 512U + (wm * kTm + j) * 64U)[l16];
  I8 t[kTw][kTm];
  const I8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (unsigned g = 0; g < kGroupsPerBlock; ++g) {
    I2 w0[kTw], w1[kTw];
#pragma unroll
    for (unsigned i = 0; i < kTw; ++i) {
      w0[i] = wl[((2U * g) * kUnitBytes + i * 128U) / 8U];
      w1[i] = wl[((2U * g + 1U) * kUnitBytes + i * 128U) / 8U];
    }
#pragma unroll
    for (unsigned j = 0; j < kTm; ++j) {
      const I2 x0 = xl[((2U * g) * kUnitBytes + j * 128U) / 8U];
      const I2 x1 = xl[((2U * g + 1U) * kUnitBytes + j * 128U) / 8U];
      I8 c[kTw];
#pragma unroll
      for (unsigned i = 0; i < kTw; ++i)
        c[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, w0[i], true, x0, zero, false);
#pragma unroll
      for (unsigned i = 0; i < kTw; ++i)
        c[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, w1[i], true, x1, c[i], false);
      const int ug = static_cast<int>((ub[j] >> (8U * g)) & 255U);
#pragma unroll
      for (unsigned i = 0; i < kTw; ++i)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e)
          t[i][j][e] = (g == 0U) ? __mul24(ug, c[i][e]) : (__mul24(ug, c[i][e]) + t[i][j][e]);
    }
  }
#pragma unroll
  for (unsigned i = 0; i < kTw; ++i) {
    const F4* sb = reinterpret_cast<const F4*>(sd + (wn * kTw + i) * 64U + hi * 32U);
    const F4 s0 = sb[0], s1 = sb[1];
#pragma unroll
    for (unsigned j = 0; j < kTm; ++j)
#pragma unroll
      for (unsigned e = 0; e < 8U; ++e)
        acc[i][j][e] = __builtin_fmaf(static_cast<float>(t[i][j][e]), e < 4U ? s0[e] : s1[e - 4U], acc[i][j][e]);
  }
}

// Stage 2: Pure Strix Engine grouped IU4xIU4 WMMA GEMM on pre-encoded rotated W codes/steps.
// Coalesced 16-byte global loads (waves 0-1/4-5 copy W, waves 2-3/6-7 copy X), zero spills.
template <unsigned BM, unsigned kWavesN, unsigned kWavesM, unsigned kTw, unsigned kTm>
__global__ __launch_bounds__(256) void moe_w4a4_gemm_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint32_t* __restrict__ a_u,
    const float* __restrict__ a_base,
    const std::int32_t* __restrict__ sorted_ids, const std::int32_t* __restrict__ expert_ids,
    const std::int32_t* __restrict__ ntp, int num_valid, int a_div,
    const std::uint8_t* __restrict__ w_codes, const float* __restrict__ w_steps,
    const float* __restrict__ topk_w,
    std::uint16_t* __restrict__ C, std::int64_t c_stride,
    unsigned N, unsigned K_pad) {
#pragma clang fp contract(off)
  static_assert(kWavesN * kWavesM == 8U && kWavesN * kTw == 8U && kWavesM * kTm * 16U == BM);
  const unsigned m_blk = blockIdx.y;
  if (static_cast<int>(m_blk * BM) >= *ntp) return;
  const int e = expert_ids[m_blk];
  if (e < 0) return;

  __shared__ __attribute__((aligned(16))) std::uint8_t lds[2U * kBlockBytes];
  __shared__ std::int32_t s_id[BM];
  __shared__ std::uint32_t s_arow[BM];
  __shared__ float s_base[BM];
  __shared__ float s_tw[BM];

  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 5U, lane = tid & 31U;
  const unsigned l16 = lane & 15U, hi = lane >> 4U;
  const unsigned wn = wave % kWavesN, wm = wave / kWavesN;
  const unsigned ntiles = N / 16U;
  const unsigned blocks = K_pad / kBlock;

  if (tid < BM) {
    const std::int32_t id = sorted_ids[m_blk * BM + tid];
    s_id[tid] = id;
    const std::uint32_t ar = (id < num_valid) ? static_cast<std::uint32_t>(id / a_div) : 0U;
    s_arow[tid] = ar;
    s_base[tid] = (id < num_valid) ? a_base[ar] : 0.0f;
    s_tw[tid] = (topk_w && id < num_valid) ? topk_w[id] : 1.0f;
  }
  __syncthreads();

  const std::size_t code_stride = static_cast<std::size_t>(N) * (K_pad / 2U);
  const std::size_t step_stride = static_cast<std::size_t>(N) * blocks;
  const std::uint8_t* w_e = w_codes + static_cast<std::size_t>(e) * code_stride;
  const float* s_e = w_steps + static_cast<std::size_t>(e) * step_stride;

  // Strix Engine iu4a4_dense::grouped_gemm_kernel coalesced 16B copy plan:
  // side == 0 (waves 0-1, 4-5): W codes (8 tiles x 8 K16 units = 512 x 16B = 4 per thread)
  // side == 1 (waves 2-3, 6-7): X codes (128 threads -> 64B per row for BM=128, clamped for BM<128)
  const unsigned side = (tid >> 6U) & 1U;
  const unsigned piece = tid & 63U;
  const unsigned cu = tid >> 7U;

  const unsigned wdst = cu * kUnitBytes + piece * 16U;
  const std::size_t wstride = static_cast<std::size_t>(ntiles) * 8U;
  const unsigned wtile = blockIdx.x * 8U + (piece >> 3U);
  const unsigned wct = (wtile < ntiles) ? wtile : (ntiles - 1U);
  const GI4* wsrc = (const GI4*)(w_e) + static_cast<std::size_t>(cu) * wstride +
                    static_cast<std::size_t>(wct) * 8U + (piece & 7U);

  const unsigned xi_raw = piece + 64U * cu;
  const unsigned xi = (xi_raw < BM) ? xi_raw : (BM - 1U);
  const unsigned xdst = 1024U + (xi_raw >> 4U) * 128U + (xi_raw & 15U) * 8U;
  const GI4* xsrc = (const GI4*)(a_codes + static_cast<std::size_t>(s_arow[xi]) * (K_pad / 2U));

  // Side copy (waves 0-1): tid < 32 copies W steps (32 x 16B = 512B), 32 <= tid < 64 copies X u-words (32 x 4 rows)
  const bool wside = (tid < 32U);
  const bool xside = (tid >= 32U && tid < 64U);
  const unsigned sq = tid & 31U;
  const unsigned stile = blockIdx.x * 8U + (sq >> 2U);
  const unsigned stc = (stile < ntiles) ? stile : (ntiles - 1U);
  const GI4* ssrc = (const GI4*)(s_e) + static_cast<std::size_t>(stc) * 4U + (sq & 3U);
  const std::size_t sstride = static_cast<std::size_t>(ntiles) * 4U;

  std::size_t ur[4];
#pragma unroll
  for (unsigned i = 0; i < 4U; ++i) {
    const unsigned r = sq * 4U + i;
    ur[i] = static_cast<std::size_t>(s_arow[r < BM ? r : (BM - 1U)]) * blocks;
  }

  I4 stg[4];
  I4 sstg = {0, 0, 0, 0};

  auto fetch = [&](unsigned b) __attribute__((always_inline)) {
#pragma unroll
    for (unsigned q = 0; q < 4U; ++q) {
      stg[q] = (side == 0U) ? wsrc[(static_cast<std::size_t>(b) * 8U + 2U * q) * wstride]
                            : xsrc[static_cast<std::size_t>(b) * 4U + q];
    }
    if (wside) {
      sstg = ssrc[static_cast<std::size_t>(b) * sstride];
    } else if (xside) {
      sstg = I4{static_cast<int>(a_u[ur[0] + b]), static_cast<int>(a_u[ur[1] + b]),
                static_cast<int>(a_u[ur[2] + b]), static_cast<int>(a_u[ur[3] + b])};
    }
  };

  auto put = [&](unsigned buf) __attribute__((always_inline)) {
    std::uint8_t* base = lds + buf * kBlockBytes;
#pragma unroll
    for (unsigned q = 0; q < 4U; ++q) {
      if (side == 0U) {
        *reinterpret_cast<I4*>(base + wdst + q * 2U * kUnitBytes) = stg[q];
      } else if (xi_raw < BM) {
        const I2 lo = {stg[q][0], stg[q][1]};
        const I2 hv = {stg[q][2], stg[q][3]};
        *reinterpret_cast<I2*>(base + xdst + (2U * q) * kUnitBytes) = lo;
        *reinterpret_cast<I2*>(base + xdst + (2U * q + 1U) * kUnitBytes) = hv;
      }
    }
    if (tid < 64U) *reinterpret_cast<I4*>(base + kCodeBytes + tid * 16U) = sstg;
  };

  float acc[kTw][kTm][8];
#pragma unroll
  for (unsigned i = 0; i < kTw; ++i)
#pragma unroll
    for (unsigned j = 0; j < kTm; ++j)
#pragma unroll
      for (unsigned e_i = 0; e_i < 8U; ++e_i) acc[i][j][e_i] = 0.0f;

  fetch(0U);
  put(0U);
  __syncthreads();

  for (unsigned b = 0; b < blocks; ++b) {
    const bool more = (b + 1U < blocks);
    if (more) fetch(b + 1U);
    block_dot<kTw, kTm>(lds + (b & 1U) * kBlockBytes, wn, wm, l16, hi, acc);
    if (more) put((b + 1U) & 1U);
    __syncthreads();
  }

  // Coalesced BF16 epilogue staged through the dead operand LDS (zero 2-byte global scatter).
  constexpr unsigned kOutCols = kTw * 16U;
  constexpr unsigned kOutStride = kOutCols + 4U;  // padded to avoid LDS bank conflicts
  constexpr unsigned kWaveRows = kTm * 16U;
  std::uint16_t* const st = reinterpret_cast<std::uint16_t*>(lds) + wave * (kWaveRows * kOutStride);
#pragma unroll
  for (unsigned j = 0; j < kTm; ++j) {
    const unsigned r = (wm * kTm + j) * 16U + l16;
    const float scale = s_base[r] * s_tw[r];
#pragma unroll
    for (unsigned i = 0; i < kTw; ++i) {
#pragma unroll
      for (unsigned e_i = 0; e_i < 8U; ++e_i) {
        st[(j * 16U + l16) * kOutStride + i * 16U + 2U * e_i + hi] = f32_to_bf16(acc[i][j][e_i] * scale);
      }
    }
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

  const unsigned n_base = blockIdx.x * 128U + wn * kOutCols;
  constexpr unsigned kLanesPerRow = kOutCols / 8U;  // 8 lanes for kTw=4 (64 BF16 = 8x16B), 4 lanes for kTw=2
  constexpr unsigned kRowsPerIter = 32U / kLanesPerRow;
  const unsigned lr_row = lane / kLanesPerRow;
  const unsigned lr_chunk = lane % kLanesPerRow;
  const unsigned col_off = lr_chunk * 8U;
  const unsigned g_col = n_base + col_off;
  const bool col_aligned = (g_col + 8U <= N) && ((c_stride & 7) == 0);
#pragma unroll
  for (unsigned it = 0; it < kWaveRows / kRowsPerIter; ++it) {
    const unsigned local_r = it * kRowsPerIter + lr_row;
    const unsigned r = wm * kWaveRows + local_r;
    const std::int32_t id = s_id[r];
    if (id >= num_valid || g_col >= N) continue;
    std::uint16_t* dst = C + static_cast<std::size_t>(id) * static_cast<std::size_t>(c_stride) + g_col;
    const std::uint16_t* src_p = st + local_r * kOutStride + col_off;
    if (col_aligned && ((reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U)) {
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src_p);
    } else {
#pragma unroll
      for (unsigned q = 0; q < 8U; ++q) {
        if (g_col + q < N) dst[q] = src_p[q];
      }
    }
  }
}

}  // namespace

void moe_w4a4_encode_mxfp4(const std::uint8_t* W, const std::uint8_t* S,
                           std::uint8_t* w_codes, float* w_steps,
                           int E, int N, int K_real, hipStream_t s) {
  if (E <= 0 || N <= 0 || K_real <= 0) return;
  if (N % 16 != 0 || K_real % 32 != 0)
    throw std::invalid_argument("strix_kernels: moe_w4a4_encode_mxfp4 requires N % 16 == 0 and K % 32 == 0");
  const unsigned K_pad = static_cast<unsigned>(((K_real + 127) / 128) * 128);
  const dim3 grid(static_cast<unsigned>(N / 16), K_pad / kBlock, static_cast<unsigned>(E));
  hipLaunchKernelGGL(encode_mxfp4_kernel, grid, dim3(256), 0, s,
                     W, S, w_codes, w_steps, static_cast<unsigned>(N), static_cast<unsigned>(K_real), K_pad);
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    throw std::runtime_error(std::string("strix_kernels: moe_w4a4_encode_mxfp4: ") + hipGetErrorString(err));
}

void moe_w4a4_quantise_bf16(const std::uint16_t* x, std::int64_t x_stride,
                            std::uint8_t* codes, std::uint32_t* u_out, float* base_out,
                            int rows, int K_real, hipStream_t s) {
  if (rows <= 0) return;
  const unsigned K_pad = static_cast<unsigned>(((K_real + 127) / 128) * 128);
  const unsigned blocks = K_pad / kBlock;
  const unsigned steps = (blocks + 1U) / 2U;
  const unsigned per_wave = (steps + 7U) / 8U;
  const dim3 grid(static_cast<unsigned>(rows));
  if (per_wave <= 1U) {
    hipLaunchKernelGGL((quantise_bf16_cta_kernel<1U>), grid, dim3(256), 0, s,
                       x, x_stride, codes, u_out, base_out, static_cast<unsigned>(rows), static_cast<unsigned>(K_real), K_pad);
  } else if (per_wave <= 3U) {
    hipLaunchKernelGGL((quantise_bf16_cta_kernel<3U>), grid, dim3(256), 0, s,
                       x, x_stride, codes, u_out, base_out, static_cast<unsigned>(rows), static_cast<unsigned>(K_real), K_pad);
  } else if (per_wave <= 6U) {
    hipLaunchKernelGGL((quantise_bf16_cta_kernel<6U>), grid, dim3(256), 0, s,
                       x, x_stride, codes, u_out, base_out, static_cast<unsigned>(rows), static_cast<unsigned>(K_real), K_pad);
  } else if (per_wave <= 12U) {
    hipLaunchKernelGGL((quantise_bf16_cta_kernel<12U>), grid, dim3(256), 0, s,
                       x, x_stride, codes, u_out, base_out, static_cast<unsigned>(rows), static_cast<unsigned>(K_real), K_pad);
  } else {
    throw std::invalid_argument("strix_kernels: moe_w4a4_quantise_bf16 K exceeds 24576");
  }
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    throw std::runtime_error(std::string("strix_kernels: moe_w4a4_quantise_bf16: ") + hipGetErrorString(err));
}

void moe_w4a4_mxfp4(const MoeW4A4& m, hipStream_t s) {
  if (m.em_blocks <= 0) return;
  if (m.N % 16 != 0 || m.K % 32 != 0)
    throw std::invalid_argument("strix_kernels: moe_w4a4_mxfp4 requires N % 16 == 0 and K % 32 == 0");
  const unsigned K_pad = static_cast<unsigned>(((m.K + 127) / 128) * 128);
  const dim3 grid(static_cast<unsigned>((m.N + 127) / 128), static_cast<unsigned>(m.em_blocks));
  switch (m.bm) {
    case 32:
      hipLaunchKernelGGL((moe_w4a4_gemm_kernel<32U, 4U, 2U, 2U, 1U>), grid, dim3(256), 0, s,
                         m.a_codes, m.a_u, m.a_base, m.sorted_ids, m.expert_ids, m.ntp, m.num_valid, m.a_div,
                         m.w_codes, m.w_steps, m.topk_w, m.C, m.c_stride,
                         static_cast<unsigned>(m.N), K_pad);
      break;
    case 64:
      hipLaunchKernelGGL((moe_w4a4_gemm_kernel<64U, 2U, 4U, 4U, 1U>), grid, dim3(256), 0, s,
                         m.a_codes, m.a_u, m.a_base, m.sorted_ids, m.expert_ids, m.ntp, m.num_valid, m.a_div,
                         m.w_codes, m.w_steps, m.topk_w, m.C, m.c_stride,
                         static_cast<unsigned>(m.N), K_pad);
      break;
    case 128:
      hipLaunchKernelGGL((moe_w4a4_gemm_kernel<128U, 2U, 4U, 4U, 2U>), grid, dim3(256), 0, s,
                         m.a_codes, m.a_u, m.a_base, m.sorted_ids, m.expert_ids, m.ntp, m.num_valid, m.a_div,
                         m.w_codes, m.w_steps, m.topk_w, m.C, m.c_stride,
                         static_cast<unsigned>(m.N), K_pad);
      break;
    default:
      throw std::invalid_argument("strix_kernels: moe_w4a4_mxfp4 bm must be 32, 64, or 128");
  }
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    throw std::runtime_error(std::string("strix_kernels: moe_w4a4_mxfp4: ") + hipGetErrorString(err));
}

}  // namespace strix_kernels
