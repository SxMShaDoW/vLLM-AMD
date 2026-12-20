// SPDX-License-Identifier: Apache-2.0
// Single-pass RDNA 3.5 (gfx1151) WMMA kernels for small-batch W8A16 (INT8 per-channel) and
// W4A16 (INT4 g128) dense linear projections (M = 1..32, e.g. DFlash-2 k=15 verify M=16).
//
// Design for near-peak gfx1151 DRAM bandwidth (~220-245 GB/s):
//   1. Coalesced 64-byte non-temporal weight loads: 4 consecutive lanes read 4 x 16 B = 64 B
//      contiguous per row into wave-private bank-conflict-free LDS ([8][16][5] uint4).
//   2. Workgroup-shared LDS staging for A (X): all WN waves sharing a K-slice cooperatively
//      load X once into LDS (cutting L2/MALL activation reads by 4-8x at M=16/32).
//   3. Streaming dequant: decode 1 uint4 (16 W8 or 32 W4 weights) at a time directly before
//      halo::mma so VGPR pressure stays low (~48 VGPRs, zero scratch spills even at M=32).
//   4. Union-aliased LDS between K-loop staging and epilogue WK reduction.
//   5. W4 uses exact bf16 (128 + q) via 0x4300 | q + v_perm_b32 and precomputed x_gsum[M, K/128].
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels.hpp"
#include "third_party/radiance/halo_wmma.h"

namespace strix_kernels {
namespace {

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32;  // 8 waves per workgroup

__device__ __forceinline__ uint4 load_nt_u4(const void* p) {
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return uint4{v.x, v.y, v.z, v.w};
}

__device__ __forceinline__ float from_bf16(std::uint16_t v) {
  return __uint_as_float(static_cast<std::uint32_t>(v) << 16);
}

__device__ __forceinline__ std::uint16_t to_bf16(float v) {
  std::uint32_t u = __float_as_uint(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

// Exact INT8 [-128, 127] -> 16 bf16 WMMA fragment (low 16 bits of f32 are always 0).
__device__ __forceinline__ v16bf deq16_i8_bf16(const uint4 wv) {
  union {
    std::uint32_t u[8];
    v16bf f;
  } q;
  const std::uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t w = ws[i];
    const float f0 = static_cast<float>(static_cast<std::int8_t>(w));
    const float f1 = static_cast<float>(static_cast<std::int8_t>(w >> 8));
    const float f2 = static_cast<float>(static_cast<std::int8_t>(w >> 16));
    const float f3 = static_cast<float>(static_cast<std::int8_t>(w >> 24));
    q.u[i * 2 + 0] = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
    q.u[i * 2 + 1] = (__float_as_uint(f2) >> 16) | (__float_as_uint(f3) & 0xFFFF0000u);
  }
  return q.f;
}

// Exact UINT4 [0, 15] -> 16 bf16 values equal to (128.0f + q) via 0x4300 | q.
__device__ __forceinline__ v16bf deq16_u4_bf16_plus128(std::uint32_t w0, std::uint32_t w1) {
  union {
    std::uint32_t u[8];
    v16bf f;
  } q;
  const std::uint32_t lo0 = w0 & 0x0F0F0F0Fu;
  const std::uint32_t hi0 = (w0 >> 4) & 0x0F0F0F0Fu;
  q.u[0] = __builtin_amdgcn_perm(hi0, lo0, 0x0C040C00u) | 0x43004300u;
  q.u[1] = __builtin_amdgcn_perm(hi0, lo0, 0x0C050C01u) | 0x43004300u;
  q.u[2] = __builtin_amdgcn_perm(hi0, lo0, 0x0C060C02u) | 0x43004300u;
  q.u[3] = __builtin_amdgcn_perm(hi0, lo0, 0x0C070C03u) | 0x43004300u;

  const std::uint32_t lo1 = w1 & 0x0F0F0F0Fu;
  const std::uint32_t hi1 = (w1 >> 4) & 0x0F0F0F0Fu;
  q.u[4] = __builtin_amdgcn_perm(hi1, lo1, 0x0C040C00u) | 0x43004300u;
  q.u[5] = __builtin_amdgcn_perm(hi1, lo1, 0x0C050C01u) | 0x43004300u;
  q.u[6] = __builtin_amdgcn_perm(hi1, lo1, 0x0C060C02u) | 0x43004300u;
  q.u[7] = __builtin_amdgcn_perm(hi1, lo1, 0x0C070C03u) | 0x43004300u;
  return q.f;
}

// ------------------------------------------------------------------------------------------------
// W8A16 INT8 per-channel (smode=1) coalesced WMMA kernel for M <= 16*MT_TILES (MT_TILES in {1, 2}).
// ------------------------------------------------------------------------------------------------
template <int MT_TILES, int WN, int WK>
__global__ __launch_bounds__(kThreads) void w8_i8_wmma_bf16_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride,
    const std::uint8_t* __restrict__ w, std::int64_t ldw,
    const float* __restrict__ scale, const std::uint16_t* __restrict__ bias,
    std::uint16_t* __restrict__ out, std::int64_t out_stride,
    int M, int N, int K) {
  static_assert(WN * WK == kWaves, "WN * WK must equal 8 waves");
  constexpr int BM = MT_TILES * 16;
  constexpr int A_STRIDE = 72;  // 64 bf16 + 8 pad avoids bank conflicts (144 B/row)

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wn = wave % WN;
  const int wk = wave / WN;
  const int col = lane & 15;
  const int half = lane >> 4;

  const int r_lo = lane >> 2;
  const int r_hi = r_lo + 8;
  const int c4 = lane & 3;
  const int c_off = c4 * 16;

  const int n_base = (blockIdx.x * WN + wn) * 16;
  const int n = n_base + col;
  const int n_lo = (n_base + r_lo < N) ? (n_base + r_lo) : (N - 1);
  const int n_hi = (n_base + r_hi < N) ? (n_base + r_hi) : (N - 1);
  const std::uint8_t* wr_lo = w + static_cast<std::int64_t>(n_lo) * ldw;
  const std::uint8_t* wr_hi = w + static_cast<std::int64_t>(n_hi) * ldw;

  union Smem {
    struct {
      uint4 w[kWaves][16][5];
      std::uint16_t a[WK][BM][A_STRIDE];
    } kloop;
    float red[WN][WK][BM][16];
  };
  __shared__ Smem smem;

  v8f acc[MT_TILES];
#pragma unroll
  for (int t = 0; t < MT_TILES; ++t) acc[t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  // Cooperative A loader: WN*32 threads share wk's A tile [BM][64] = BM*8 uint4 chunks (8 bf16 each).
  const int tid_in_wk = wn * 32 + lane;
  constexpr int threads_per_wk = WN * 32;
  constexpr int a_u4_total = BM * 8;  // 64 bf16 = 8 uint4 per row

  const int num_steps = (K + WK * 64 - 1) / (WK * 64);
  uint4 wlo_cur = {0, 0, 0, 0}, whi_cur = {0, 0, 0, 0};
  if (num_steps > 0) {
    const int k0 = wk * 64;
    if (k0 + c_off < K) {
      wlo_cur = load_nt_u4(wr_lo + k0 + c_off);
      whi_cur = load_nt_u4(wr_hi + k0 + c_off);
    }
  }
  for (int step = 0; step < num_steps; ++step) {
    const int k = (step * WK + wk) * 64;
    const bool valid_k = (k < K);
    const int kn = ((step + 1) * WK + wk) * 64;

    // Load A cooperatively into LDS (100% coalesced 16 B loads).
#pragma unroll
    for (int idx = tid_in_wk; idx < a_u4_total; idx += threads_per_wk) {
      const int am = idx >> 3;
      const int ak = (idx & 7) << 3;
      uint4 av = {0, 0, 0, 0};
      if (valid_k && am < M && (k + ak) < K) {
        av = *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(am) * x_stride + k + ak);
      }
      *reinterpret_cast<uint4*>(&smem.kloop.a[wk][am][ak]) = av;
    }

    smem.kloop.w[wave][r_lo][c4] = wlo_cur;
    smem.kloop.w[wave][r_hi][c4] = whi_cur;
    __syncthreads();

    // Prefetch next step's weights in flight while WMMA runs on current step.
    uint4 wlo_nxt = {0, 0, 0, 0}, whi_nxt = {0, 0, 0, 0};
    if (step + 1 < num_steps && kn + c_off < K) {
      wlo_nxt = load_nt_u4(wr_lo + kn + c_off);
      whi_nxt = load_nt_u4(wr_hi + kn + c_off);
    }

    if (valid_k) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const v16bf bj = deq16_i8_bf16(smem.kloop.w[wave][col][j]);
        const int ko = j * 16;
#pragma unroll
        for (int t = 0; t < MT_TILES; ++t) {
          const v16bf aj = halo::mk_ldg<v16bf>(&smem.kloop.a[wk][t * 16 + col][ko]);
          acc[t] = halo::mma(aj, bj, acc[t]);
        }
      }
    }
    wlo_cur = wlo_nxt;
    whi_cur = whi_nxt;
    __syncthreads();
  }

  if constexpr (WK == 1) {
    if (n < N) {
      const float s = scale[n];
      const float b = bias ? from_bf16(bias[n]) : 0.f;
#pragma unroll
      for (int t = 0; t < MT_TILES; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int m = t * 16 + 2 * e + half;
          if (m < M) {
            out[static_cast<std::int64_t>(m) * out_stride + n] = to_bf16(fmaf(acc[t][e], s, b));
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int t = 0; t < MT_TILES; ++t) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        smem.red[wn][wk][t * 16 + 2 * e + half][col] = acc[t][e];
      }
    }
    __syncthreads();
    if (wk == 0 && n < N) {
      const float s = scale[n];
      const float b = bias ? from_bf16(bias[n]) : 0.f;
#pragma unroll
      for (int t = 0; t < MT_TILES; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int mr = t * 16 + 2 * e + half;
          if (mr < M) {
            float v = smem.red[wn][0][mr][col];
#pragma unroll
            for (int r = 1; r < WK; ++r) v += smem.red[wn][r][mr][col];
            out[static_cast<std::int64_t>(mr) * out_stride + n] = to_bf16(fmaf(v, s, b));
          }
        }
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------
// W4A16 INT4 g128 coalesced WMMA kernel for M <= 16*MT_TILES (MT_TILES in {1, 2}), bf16 activations.
// ------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void w4_x_gsum_bf16_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride,
    float* __restrict__ x_gsum, int M, int K, int G) {
  const int ng = K / G;
  const int wid = static_cast<int>(blockIdx.x) * (kThreads / 32) + (threadIdx.x >> 5);
  const int total = M * ng;
  if (wid >= total) return;
  const int m = wid / ng;
  const int grp = wid % ng;
  const int lane = threadIdx.x & 31;
  const std::uint16_t* xr = x + static_cast<std::int64_t>(m) * x_stride + static_cast<std::int64_t>(grp) * G;
  float sum = 0.f;
  for (int k = lane; k < G; k += 32) sum += from_bf16(xr[k]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
  if (lane == 0) x_gsum[wid] = sum;
}

template <int MT_TILES, int WN, int WK>
__global__ __launch_bounds__(kThreads) void w4_g128_wmma_bf16_kernel(
    const std::uint16_t* __restrict__ x, std::int64_t x_stride,
    const float* __restrict__ x_gsum,
    const std::uint8_t* __restrict__ w, std::int64_t ldw,
    const std::uint16_t* __restrict__ scales,
    const std::uint8_t* __restrict__ zeros, int zmode,
    const std::uint16_t* __restrict__ bias,
    std::uint16_t* __restrict__ out, std::int64_t out_stride,
    int M, int N, int K) {
  static_assert(WN * WK == kWaves, "WN * WK must equal 8 waves");
  constexpr int BM = MT_TILES * 16;
  constexpr int A_STRIDE = 136;  // 128 bf16 + 8 pad avoids LDS bank conflicts

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wn = wave % WN;
  const int wk = wave / WN;
  const int col = lane & 15;
  const int half = lane >> 4;

  const int r_lo = lane >> 2;
  const int r_hi = r_lo + 8;
  const int c4 = lane & 3;
  const int c_off = c4 * 16;

  const int n_base = (blockIdx.x * WN + wn) * 16;
  const int n = n_base + col;
  const int n_safe = (n < N) ? n : (N - 1);
  const int n_lo = (n_base + r_lo < N) ? (n_base + r_lo) : (N - 1);
  const int n_hi = (n_base + r_hi < N) ? (n_base + r_hi) : (N - 1);
  const int ng = K >> 7;
  const std::uint8_t* wr_lo = w + static_cast<std::int64_t>(n_lo) * ldw;
  const std::uint8_t* wr_hi = w + static_cast<std::int64_t>(n_hi) * ldw;
  const std::uint16_t* srow = scales + static_cast<std::int64_t>(n_safe) * ng;
  const std::uint8_t* zrow =
      (zmode == 2 && zeros) ? (zeros + static_cast<std::int64_t>(n_safe) * ng)
      : (zmode == 1 && zeros) ? (zeros + static_cast<std::int64_t>(n_safe >> 1) * ng)
                              : nullptr;

  union Smem {
    struct {
      uint4 w[kWaves][16][5];
      std::uint16_t a[WK][BM][A_STRIDE];
    } kloop;
    float red[WN][WK][BM][16];
  };
  __shared__ Smem smem;

  v8f acc[MT_TILES];
#pragma unroll
  for (int t = 0; t < MT_TILES; ++t) acc[t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int tid_in_wk = wn * 32 + lane;
  constexpr int threads_per_wk = WN * 32;
  constexpr int a_u4_total = BM * 16;  // 128 bf16 = 16 uint4 per row

  const int num_steps = (ng + WK - 1) / WK;
  uint4 wlo_cur = {0, 0, 0, 0}, whi_cur = {0, 0, 0, 0};
  if (wk < ng) {
    wlo_cur = load_nt_u4(wr_lo + (wk << 6) + c_off);
    whi_cur = load_nt_u4(wr_hi + (wk << 6) + c_off);
  }
  for (int step = 0; step < num_steps; ++step) {
    const int grp = step * WK + wk;
    const bool valid_g = (grp < ng);
    const int grp_n = (step + 1) * WK + wk;

    const int k_base = grp << 7;
#pragma unroll
    for (int idx = tid_in_wk; idx < a_u4_total; idx += threads_per_wk) {
      const int am = idx >> 4;
      const int ak = (idx & 15) << 3;
      uint4 av = {0, 0, 0, 0};
      if (valid_g && am < M) {
        av = *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(am) * x_stride + k_base + ak);
      }
      *reinterpret_cast<uint4*>(&smem.kloop.a[wk][am][ak]) = av;
    }

    smem.kloop.w[wave][r_lo][c4] = wlo_cur;
    smem.kloop.w[wave][r_hi][c4] = whi_cur;
    __syncthreads();

    // Prefetch next group's weights in flight while WMMA computes current group.
    uint4 wlo_nxt = {0, 0, 0, 0}, whi_nxt = {0, 0, 0, 0};
    if (grp_n < ng) {
      wlo_nxt = load_nt_u4(wr_lo + (grp_n << 6) + c_off);
      whi_nxt = load_nt_u4(wr_hi + (grp_n << 6) + c_off);
    }

    if (valid_g) {
      const float s = from_bf16(srow[grp]);
      float z = 8.f;
      if (zmode == 2 && zrow) {
        z = static_cast<float>(zrow[grp]);
      } else if (zmode == 1 && zrow) {
        z = static_cast<float>((zrow[grp] >> ((n_safe & 1) * 4)) & 0xFu);
      }
      const float bias_z = 128.f + z;

      v8f gacc[MT_TILES];
#pragma unroll
      for (int t = 0; t < MT_TILES; ++t) gacc[t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 wj = smem.kloop.w[wave][col][j];
        const int ko = j * 32;
        const v16bf b0 = deq16_u4_bf16_plus128(wj.x, wj.y);
#pragma unroll
        for (int t = 0; t < MT_TILES; ++t) {
          gacc[t] = halo::mma(halo::mk_ldg<v16bf>(&smem.kloop.a[wk][t * 16 + col][ko]), b0, gacc[t]);
        }
        const v16bf b1 = deq16_u4_bf16_plus128(wj.z, wj.w);
#pragma unroll
        for (int t = 0; t < MT_TILES; ++t) {
          gacc[t] = halo::mma(halo::mk_ldg<v16bf>(&smem.kloop.a[wk][t * 16 + col][ko + 16]), b1, gacc[t]);
        }
      }

#pragma unroll
      for (int t = 0; t < MT_TILES; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int mr = t * 16 + 2 * e + half;
          if (mr < M) {
            const float xg = x_gsum[mr * ng + grp];
            acc[t][e] = fmaf(s, fmaf(-bias_z, xg, gacc[t][e]), acc[t][e]);
          }
        }
      }
    }
    wlo_cur = wlo_nxt;
    whi_cur = whi_nxt;
    __syncthreads();
  }

  if constexpr (WK == 1) {
    if (n < N) {
      const float b = bias ? from_bf16(bias[n]) : 0.f;
#pragma unroll
      for (int t = 0; t < MT_TILES; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int mr = t * 16 + 2 * e + half;
          if (mr < M) {
            out[static_cast<std::int64_t>(mr) * out_stride + n] = to_bf16(acc[t][e] + b);
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int t = 0; t < MT_TILES; ++t) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        smem.red[wn][wk][t * 16 + 2 * e + half][col] = acc[t][e];
      }
    }
    __syncthreads();
    if (wk == 0 && n < N) {
      const float b = bias ? from_bf16(bias[n]) : 0.f;
#pragma unroll
      for (int t = 0; t < MT_TILES; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int mr = t * 16 + 2 * e + half;
          if (mr < M) {
            float v = smem.red[wn][0][mr][col];
#pragma unroll
            for (int r = 1; r < WK; ++r) v += smem.red[wn][r][mr][col];
            out[static_cast<std::int64_t>(mr) * out_stride + n] = to_bf16(v + b);
          }
        }
      }
    }
  }
}

void check_hip(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels ") + what + ": " + hipGetErrorString(e));
}

}  // namespace

void w8_i8_wmma_bf16(const std::uint16_t* x, std::int64_t x_stride, const std::uint8_t* w, std::int64_t ldw,
                     const float* scale, const std::uint16_t* bias, std::uint16_t* out, std::int64_t out_stride,
                     int M, int N, int K, int cfg, hipStream_t s) {
  if (M <= 0 || N <= 0) return;
  if (M > 32 || (K % 32) != 0)
    throw std::invalid_argument("strix_kernels: w8_i8_wmma_bf16 requires 1 <= M <= 32 and K % 32 == 0");
  if (ldw <= 0) ldw = K;
  auto launch = [&]<int MT_TILES>() {
    if (cfg == 1) {
      dim3 grid((N + 63) / 64);
      hipLaunchKernelGGL((w8_i8_wmma_bf16_kernel<MT_TILES, 4, 2>), grid, dim3(kThreads), 0, s,
                         x, x_stride, w, ldw, scale, bias, out, out_stride, M, N, K);
    } else if (cfg == 2) {
      dim3 grid((N + 127) / 128);
      hipLaunchKernelGGL((w8_i8_wmma_bf16_kernel<MT_TILES, 8, 1>), grid, dim3(kThreads), 0, s,
                         x, x_stride, w, ldw, scale, bias, out, out_stride, M, N, K);
    } else {
      dim3 grid((N + 31) / 32);
      hipLaunchKernelGGL((w8_i8_wmma_bf16_kernel<MT_TILES, 2, 4>), grid, dim3(kThreads), 0, s,
                         x, x_stride, w, ldw, scale, bias, out, out_stride, M, N, K);
    }
  };
  if (M <= 16) launch.template operator()<1>();
  else launch.template operator()<2>();
  check_hip("w8_i8_wmma_bf16");
}

void w4_g128_wmma_bf16(const std::uint16_t* x, std::int64_t x_stride, float* x_gsum,
                       const std::uint8_t* w, std::int64_t ldw, const std::uint16_t* scales,
                       const std::uint8_t* zeros, int zmode, const std::uint16_t* bias,
                       std::uint16_t* out, std::int64_t out_stride, int M, int N, int K,
                       int cfg, hipStream_t s) {
  if (M <= 0 || N <= 0) return;
  if (M > 32 || (K % 128) != 0)
    throw std::invalid_argument("strix_kernels: w4_g128_wmma_bf16 requires 1 <= M <= 32 and K % 128 == 0");
  if (ldw <= 0) ldw = K / 2;
  const int ng = K / 128;
  const int total_g = M * ng;
  const int wpb = kThreads / 32;
  hipLaunchKernelGGL(w4_x_gsum_bf16_kernel, dim3((total_g + wpb - 1) / wpb), dim3(kThreads), 0, s,
                     x, x_stride, x_gsum, M, K, 128);
  auto launch = [&]<int MT_TILES>() {
    if (cfg == 1) {
      dim3 grid((N + 63) / 64);
      hipLaunchKernelGGL((w4_g128_wmma_bf16_kernel<MT_TILES, 4, 2>), grid, dim3(kThreads), 0, s,
                         x, x_stride, x_gsum, w, ldw, scales, zeros, zmode, bias, out, out_stride, M, N, K);
    } else if (cfg == 2) {
      dim3 grid((N + 127) / 128);
      hipLaunchKernelGGL((w4_g128_wmma_bf16_kernel<MT_TILES, 8, 1>), grid, dim3(kThreads), 0, s,
                         x, x_stride, x_gsum, w, ldw, scales, zeros, zmode, bias, out, out_stride, M, N, K);
    } else {
      dim3 grid((N + 31) / 32);
      hipLaunchKernelGGL((w4_g128_wmma_bf16_kernel<MT_TILES, 2, 4>), grid, dim3(kThreads), 0, s,
                         x, x_stride, x_gsum, w, ldw, scales, zeros, zmode, bias, out, out_stride, M, N, K);
    }
  };
  if (M <= 16) launch.template operator()<1>();
  else launch.template operator()<2>();
  check_hip("w4_g128_wmma_bf16");
}

}  // namespace strix_kernels
