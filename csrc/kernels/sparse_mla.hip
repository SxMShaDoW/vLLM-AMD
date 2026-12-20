// SPDX-License-Identifier: Apache-2.0
// Ragged sparse MLA (NOPE=512, ROPE=64, BF16 Q/KV, native learnable sinks) with RDNA 3.5 WMMA.
//
// Each workgroup has 8 waves (256 threads) processing one (token, head_block_16[, split_k]) tile.
// To eliminate register spilling on gfx1151, the 512 NoPE dimensions are partitioned across the
// 8 waves (64 dims = 4 WMMA fragments per wave -> ~88 VGPRs/thread, 26.3 KB LDS, 0 spills):
//   - All 256 threads collaboratively stage 16 KV rows [16][576] into LDS.
//   - Each wave computes its partial S^T[16 keys x 16 heads] = K_slice @ Q_slice^T (4-5 WMMAs)
//     and reduces across the 8 waves in 8 KB LDS.
//   - Every wave runs identical lane-private base-2 online softmax and updates its own 64-dim
//     slice of O^T[64 x 16] += V^T_slice @ P^T (4 WMMAs).
//   - Prefill (num_splits == 1) writes final BF16 output + natural-log LSE directly; decode
//     (num_splits > 1) writes split partials combined by sparse_mla_reduce_kernel with sinks.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels.hpp"
#include "third_party/radiance/halo_wmma.h"

namespace strix_kernels {
namespace {

constexpr int kNope = 512;
constexpr int kRope = 64;
constexpr int kKB = 16;                // keys per tile
constexpr int kWaves = 8;
constexpr int kThreads = kWaves * 32;  // 256
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

__device__ __forceinline__ v16bf zero_bf16_frag() {
  uint32_t z[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  return halo::mk<v16bf>(z);
}

template <bool SPLIT, bool HAS_ROPE>
__global__ __launch_bounds__(kThreads) void sparse_mla_bf16_kernel(
    const std::uint16_t* __restrict__ q, std::int64_t q_tok, std::int64_t q_head,
    const std::uint16_t* __restrict__ kv, std::int64_t kv_stride, int num_kv,
    const std::int32_t* __restrict__ indices, const std::int32_t* __restrict__ indptr,
    const float* __restrict__ sinks, float scale_log2e, int H, int num_splits,
    std::uint16_t* __restrict__ out, std::int64_t o_tok, std::int64_t o_head,
    float* __restrict__ lse, std::int64_t lse_tok,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l) {
  constexpr int kDim = HAS_ROPE ? (kNope + kRope) : kNope;  // 576 or 512
  constexpr int kKS = kDim + 8;                             // 584 or 520 bf16 (16 B aligned)
  __shared__ alignas(16) std::uint16_t sKV[kKB * kKS];
  __shared__ alignas(16) float sST[kWaves][256];
  __shared__ std::int32_t sValid[kKB];

  const int tok = blockIdx.x;
  const int split = SPLIT ? static_cast<int>(blockIdx.y) : 0;
  const int hb = SPLIT ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int half = lane >> 4;
  const int col = halo::b_col(lane);
  const int head = hb * 16 + col;
  const bool head_ok = head < H;

  const int k_start_all = indptr[tok];
  const int k_end_all = indptr[tok + 1];
  const int total_k = k_end_all > k_start_all ? (k_end_all - k_start_all) : 0;
  const int total_tiles = (total_k + kKB - 1) / kKB;

  int tile_begin = 0;
  int tile_end = total_tiles;
  if constexpr (SPLIT) {
    const int tps = (total_tiles + num_splits - 1) / num_splits;
    tile_begin = split * tps;
    tile_end = min(total_tiles, tile_begin + tps);
  }

  // Fast empty-split exit for split-K
  if constexpr (SPLIT) {
    if (tile_begin >= tile_end) {
      if (wave == 0 && half == 0 && head_ok) {
        const std::int64_t idx = (static_cast<std::int64_t>(tok) * num_splits + split) * H + head;
        part_m[idx] = -INFINITY;
        part_l[idx] = 0.f;
      }
      return;
    }
  }

  // Load wave's Q slice: 4 NoPE chunks (64 dims) + optional 1 RoPE chunk for waves 0..3.
  v16bf q_nope[4];
  v16bf q_rope = zero_bf16_frag();
  if (head_ok) {
    const std::uint16_t* qp = q + static_cast<std::int64_t>(tok) * q_tok + static_cast<std::int64_t>(head) * q_head;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      q_nope[c] = halo::mk_ldg<v16bf>(qp + wave * 64 + c * 16);
    }
    if constexpr (HAS_ROPE) {
      if (wave < 4) {
        q_rope = halo::mk_ldg<v16bf>(qp + kNope + wave * 16);
      }
    }
  } else {
#pragma unroll
    for (int c = 0; c < 4; ++c) q_nope[c] = zero_bf16_frag();
  }

  v8f oacc[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) oacc[c] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  float m_run = -INFINITY;
  float l_run = 0.f;

  const int kr = halo::a_row(lane);
  const int d_base = wave * 64 + kr;

  for (int tile = tile_begin; tile < tile_end; ++tile) {
    const int k0 = k_start_all + tile * kKB;

    // 1) Collaboratively stage 16 KV rows (16 x 576 bf16 = 1152 uint4s across 256 threads).
    if (tid < kKB) {
      const int idx_pos = k0 + tid;
      const int sl = (idx_pos < k_end_all) ? indices[idx_pos] : -1;
      sValid[tid] = (sl >= 0 && sl < num_kv) ? sl : -1;
    }
    __syncthreads();

#pragma unroll
    for (int i = tid; i < kKB * (kDim / 8); i += kThreads) {
      const int k = i / (kDim / 8);
      const int dc = i % (kDim / 8);
      const int sl = sValid[k];
      uint4 v = {0, 0, 0, 0};
      if (sl >= 0) {
        v = *reinterpret_cast<const uint4*>(kv + static_cast<std::int64_t>(sl) * kv_stride + dc * 8);
      }
      *reinterpret_cast<uint4*>(&sKV[k * kKS + dc * 8]) = v;
    }
    __syncthreads();

    // 2) Partial S^T[16 keys x 16 heads] = K_slice @ Q_slice^T.
    v8f st = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    const std::uint16_t* krow = &sKV[kr * kKS];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const v16bf kf = halo::mk_ldg<v16bf>(krow + wave * 64 + c * 16);
      st = halo::mma(kf, q_nope[c], st);
    }
    if constexpr (HAS_ROPE) {
      if (wave < 4) {
        const v16bf kf = halo::mk_ldg<v16bf>(krow + kNope + wave * 16);
        st = halo::mma(kf, q_rope, st);
      }
    }

    // Reduce S^T across the 8 waves in LDS (bank-conflict-free).
#pragma unroll
    for (int e = 0; e < 8; ++e) sST[wave][e * 32 + lane] = st[e];
    __syncthreads();

#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float sum = sST[0][e * 32 + lane];
#pragma unroll
      for (int w = 1; w < kWaves; ++w) sum += sST[w][e * 32 + lane];
      st[e] = sum;
    }

    // 3) Lane-private base-2 online softmax.
    float mx = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int k_idx = 2 * e + half;
      const float v = (head_ok && sValid[k_idx] >= 0) ? (st[e] * scale_log2e) : -INFINITY;
      st[e] = v;
      mx = fmaxf(mx, v);
    }
    mx = fmaxf(mx, halo::swap16(mx));
    const float m_new = fmaxf(m_run, mx);
    const float alpha = (m_run == -INFINITY || m_new == -INFINITY) ? 0.f : exp2f(m_run - m_new);
    float psum = 0.f;
    float p[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      p[e] = (m_new == -INFINITY || st[e] == -INFINITY) ? 0.f : exp2f(st[e] - m_new);
      psum += p[e];
    }
    psum += halo::swap16(psum);
    l_run = l_run * alpha + psum;
    m_run = m_new;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
      for (int e = 0; e < 8; ++e) oacc[c][e] *= alpha;
    }

    // Pack P^T as B fragment.
    uint32_t pk[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float mine = p[e];
      const float other = halo::swap16(p[e]);
      const float k_even = (half == 0) ? mine : other;
      const float k_odd = (half == 0) ? other : mine;
      pk[e] = halo::pk_bf16(k_even, k_odd);
    }
    const v16bf pf = halo::mk<v16bf>(pk);

    // 4) Update O^T[64 dims x 16 heads] += V^T_slice @ P^T.
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = d_base + c * 16;
      uint32_t vw[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint16_t v0 = sKV[(2 * i) * kKS + d];
        const std::uint16_t v1 = sKV[(2 * i + 1) * kKS + d];
        vw[i] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
      }
      const v16bf vf = halo::mk<v16bf>(vw);
      oacc[c] = halo::mma(vf, pf, oacc[c]);
    }
    __syncthreads();
  }

  if (!head_ok) return;

  if constexpr (!SPLIT) {
    float m_final = m_run;
    float l_final = l_run;
    float scale_o = 1.f;
    if (sinks != nullptr) {
      const float sink_log2 = sinks[head] * kLog2E;
      m_final = fmaxf(m_run, sink_log2);
      const float alpha_s = (m_run == -INFINITY) ? 0.f : exp2f(m_run - m_final);
      l_final = l_run * alpha_s + exp2f(sink_log2 - m_final);
      scale_o = alpha_s;
    }
    const float inv_l = (l_final > 0.f) ? (scale_o / l_final) : 0.f;
    std::uint16_t* op = out + static_cast<std::int64_t>(tok) * o_tok + static_cast<std::int64_t>(head) * o_head;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        op[wave * 64 + c * 16 + halo::d_row(lane, e)] = halo::f32_to_bf16(oacc[c][e] * inv_l);
      }
    }
    if (wave == 0 && half == 0 && lse != nullptr) {
      lse[static_cast<std::int64_t>(tok) * lse_tok + head] =
          (l_final > 0.f) ? (m_final * kLn2 + logf(l_final)) : -INFINITY;
    }
  } else {
    const std::int64_t slot = (static_cast<std::int64_t>(tok) * num_splits + split) * H + head;
    float* po = part_o + slot * kNope;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        po[wave * 64 + c * 16 + halo::d_row(lane, e)] = oacc[c][e];
      }
    }
    if (wave == 0 && half == 0) {
      part_m[slot] = m_run;
      part_l[slot] = l_run;
    }
  }
}

__global__ __launch_bounds__(256) void sparse_mla_reduce_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ sinks, int H, int num_splits,
    std::uint16_t* __restrict__ out, std::int64_t o_tok, std::int64_t o_head,
    float* __restrict__ lse, std::int64_t lse_tok) {
  const int tok = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;  // 0..255 -> 2 dims per thread (512 total)

  float m_final = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    const std::int64_t slot = (static_cast<std::int64_t>(tok) * num_splits + s) * H + head;
    m_final = fmaxf(m_final, part_m[slot]);
  }
  const float sink_log2 = (sinks != nullptr) ? (sinks[head] * kLog2E) : -INFINITY;
  if (sinks != nullptr) m_final = fmaxf(m_final, sink_log2);

  float l_final = (sinks != nullptr && m_final > -INFINITY) ? exp2f(sink_log2 - m_final) : 0.f;
  float acc0 = 0.f, acc1 = 0.f;
  const int d0 = tid;
  const int d1 = tid + 256;

  for (int s = 0; s < num_splits; ++s) {
    const std::int64_t slot = (static_cast<std::int64_t>(tok) * num_splits + s) * H + head;
    const float ms = part_m[slot];
    if (ms == -INFINITY) continue;
    const float w = exp2f(ms - m_final);
    l_final += w * part_l[slot];
    const float* po = part_o + slot * kNope;
    acc0 += w * po[d0];
    acc1 += w * po[d1];
  }

  const float inv_l = (l_final > 0.f) ? (1.f / l_final) : 0.f;
  std::uint16_t* op = out + static_cast<std::int64_t>(tok) * o_tok + static_cast<std::int64_t>(head) * o_head;
  op[d0] = halo::f32_to_bf16(acc0 * inv_l);
  op[d1] = halo::f32_to_bf16(acc1 * inv_l);

  if (tid == 0 && lse != nullptr) {
    lse[static_cast<std::int64_t>(tok) * lse_tok + head] =
        (l_final > 0.f) ? (m_final * kLn2 + logf(l_final)) : -INFINITY;
  }
}

void check_err(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_kernels: ") + what + ": " + hipGetErrorString(e));
}

}  // namespace

void sparse_mla_bf16(const SparseMla& p, hipStream_t s) {
  if (p.T <= 0 || p.H <= 0) return;
  if (p.rope_dim != 0 && p.rope_dim != kRope) {
    throw std::invalid_argument("strix_kernels: sparse_mla_bf16 only supports rope_dim 0 or 64");
  }
  const int hblocks = (p.H + 15) / 16;
  const float scale_log2e = p.scale * kLog2E;
  const bool has_rope = (p.rope_dim == kRope);
  if (p.num_splits <= 1) {
    if (has_rope) {
      hipLaunchKernelGGL((sparse_mla_bf16_kernel<false, true>), dim3(p.T, hblocks), dim3(kThreads), 0, s,
                         p.q, p.q_tok, p.q_head, p.kv, p.kv_stride, p.num_kv, p.indices, p.indptr, p.sinks,
                         scale_log2e, p.H, 1, p.out, p.o_tok, p.o_head, p.lse, p.lse_tok,
                         nullptr, nullptr, nullptr);
    } else {
      hipLaunchKernelGGL((sparse_mla_bf16_kernel<false, false>), dim3(p.T, hblocks), dim3(kThreads), 0, s,
                         p.q, p.q_tok, p.q_head, p.kv, p.kv_stride, p.num_kv, p.indices, p.indptr, p.sinks,
                         scale_log2e, p.H, 1, p.out, p.o_tok, p.o_head, p.lse, p.lse_tok,
                         nullptr, nullptr, nullptr);
    }
    check_err("sparse_mla_bf16");
  } else {
    if (has_rope) {
      hipLaunchKernelGGL((sparse_mla_bf16_kernel<true, true>), dim3(p.T, p.num_splits, hblocks), dim3(kThreads), 0, s,
                         p.q, p.q_tok, p.q_head, p.kv, p.kv_stride, p.num_kv, p.indices, p.indptr, p.sinks,
                         scale_log2e, p.H, p.num_splits, p.out, p.o_tok, p.o_head, p.lse, p.lse_tok,
                         p.part_o, p.part_m, p.part_l);
    } else {
      hipLaunchKernelGGL((sparse_mla_bf16_kernel<true, false>), dim3(p.T, p.num_splits, hblocks), dim3(kThreads), 0, s,
                         p.q, p.q_tok, p.q_head, p.kv, p.kv_stride, p.num_kv, p.indices, p.indptr, p.sinks,
                         scale_log2e, p.H, p.num_splits, p.out, p.o_tok, p.o_head, p.lse, p.lse_tok,
                         p.part_o, p.part_m, p.part_l);
    }
    check_err("sparse_mla_bf16_split");
    hipLaunchKernelGGL(sparse_mla_reduce_kernel, dim3(p.T, p.H), dim3(256), 0, s,
                       p.part_o, p.part_m, p.part_l, p.sinks, p.H, p.num_splits,
                       p.out, p.o_tok, p.o_head, p.lse, p.lse_tok);
    check_err("sparse_mla_reduce");
  }
}

namespace {

constexpr int kMqaDim = 256;
constexpr int kMqaKB = 16;
constexpr int kMqaWaves = 4;
constexpr int kMqaThreads = kMqaWaves * 32;  // 128

// Zero-spill RDNA 3.5 WMMA sparse MQA (HEAD_DIM=256, KV=[K(256)|V(256)] bf16):
// 4 waves (128 threads), 64 dims (4 WMMA frags) per wave, ~21 KB LDS -> 3 WGs/CU.
__global__ __launch_bounds__(kMqaThreads) void sparse_mqa_bf16_kernel(
    const std::uint16_t* __restrict__ q, std::int64_t q_tok, std::int64_t q_head,
    const std::uint16_t* __restrict__ kv, std::int64_t kv_stride, int num_kv,
    const std::int32_t* __restrict__ indices, std::int64_t idx_tok,
    const std::int32_t* __restrict__ topk_length, int index_topk,
    float scale_log2e, int H,
    std::uint16_t* __restrict__ out, std::int64_t o_tok, std::int64_t o_head,
    float* __restrict__ max_logits, float* __restrict__ lse, std::int64_t lse_tok) {
  constexpr int kKS = kMqaDim + 8;  // 264 bf16 (16 B aligned, bank-conflict-free)
  __shared__ alignas(16) std::uint16_t sK[kMqaKB * kKS];
  __shared__ alignas(16) std::uint16_t sV[kMqaKB * kKS];
  __shared__ alignas(16) float sST[kMqaWaves][256];
  __shared__ std::int32_t sValid[kMqaKB];

  const int tok = blockIdx.x;
  const int hb = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int half = lane >> 4;
  const int col = halo::b_col(lane);
  const int head = hb * 16 + col;
  const bool head_ok = head < H;

  int loop_end = index_topk;
  if (topk_length != nullptr) {
    const int tl = topk_length[tok];
    if (tl < loop_end) loop_end = tl;
  }
  if (loop_end < 0) loop_end = 0;

  v16bf q_frag[4];
  if (head_ok) {
    const std::uint16_t* qp = q + static_cast<std::int64_t>(tok) * q_tok + static_cast<std::int64_t>(head) * q_head;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      q_frag[c] = halo::mk_ldg<v16bf>(qp + wave * 64 + c * 16);
    }
  } else {
#pragma unroll
    for (int c = 0; c < 4; ++c) q_frag[c] = zero_bf16_frag();
  }

  v8f oacc[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) oacc[c] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  float m_run = -INFINITY;
  float l_run = 0.f;

  const int kr = halo::a_row(lane);
  const int d_base = wave * 64 + kr;
  const std::int32_t* idx_row = indices + static_cast<std::int64_t>(tok) * idx_tok;

  for (int k0 = 0; k0 < loop_end; k0 += kMqaKB) {
    if (tid < kMqaKB) {
      const int pos = k0 + tid;
      const int sl = (pos < loop_end) ? idx_row[pos] : -1;
      sValid[tid] = (sl >= 0 && sl < num_kv) ? sl : -1;
    }
    __syncthreads();

    // Collaboratively load 16 K rows and 16 V rows (512 uint4 each across 128 threads = 4 iters).
#pragma unroll
    for (int i = tid; i < kMqaKB * (kMqaDim / 8); i += kMqaThreads) {
      const int k = i / (kMqaDim / 8);
      const int dc = i % (kMqaDim / 8);
      const int sl = sValid[k];
      uint4 vk = {0, 0, 0, 0}, vv = {0, 0, 0, 0};
      if (sl >= 0) {
        const std::uint16_t* rowp = kv + static_cast<std::int64_t>(sl) * kv_stride;
        vk = *reinterpret_cast<const uint4*>(rowp + dc * 8);
        vv = *reinterpret_cast<const uint4*>(rowp + kMqaDim + dc * 8);
      }
      *reinterpret_cast<uint4*>(&sK[k * kKS + dc * 8]) = vk;
      *reinterpret_cast<uint4*>(&sV[k * kKS + dc * 8]) = vv;
    }
    __syncthreads();

    // Partial S^T[16 keys x 16 heads] = K_slice @ Q_slice^T.
    v8f st = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    const std::uint16_t* krow = &sK[kr * kKS];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const v16bf kf = halo::mk_ldg<v16bf>(krow + wave * 64 + c * 16);
      st = halo::mma(kf, q_frag[c], st);
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) sST[wave][e * 32 + lane] = st[e];
    __syncthreads();

#pragma unroll
    for (int e = 0; e < 8; ++e) {
      st[e] = sST[0][e * 32 + lane] + sST[1][e * 32 + lane] + sST[2][e * 32 + lane] + sST[3][e * 32 + lane];
    }

    // Lane-private base-2 online softmax.
    float mx = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int k_idx = 2 * e + half;
      const float v = (head_ok && sValid[k_idx] >= 0) ? (st[e] * scale_log2e) : -INFINITY;
      st[e] = v;
      mx = fmaxf(mx, v);
    }
    mx = fmaxf(mx, halo::swap16(mx));
    const float m_new = fmaxf(m_run, mx);
    const float alpha = (m_run == -INFINITY || m_new == -INFINITY) ? 0.f : exp2f(m_run - m_new);
    float psum = 0.f;
    float p[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      p[e] = (m_new == -INFINITY || st[e] == -INFINITY) ? 0.f : exp2f(st[e] - m_new);
      psum += p[e];
    }
    psum += halo::swap16(psum);
    l_run = l_run * alpha + psum;
    m_run = m_new;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
      for (int e = 0; e < 8; ++e) oacc[c][e] *= alpha;
    }

    uint32_t pk[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float mine = p[e];
      const float other = halo::swap16(p[e]);
      const float k_even = (half == 0) ? mine : other;
      const float k_odd = (half == 0) ? other : mine;
      pk[e] = halo::pk_bf16(k_even, k_odd);
    }
    const v16bf pf = halo::mk<v16bf>(pk);

    // Update O^T[64 dims x 16 heads] += V^T_slice @ P^T.
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = d_base + c * 16;
      uint32_t vw[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint16_t v0 = sV[(2 * i) * kKS + d];
        const std::uint16_t v1 = sV[(2 * i + 1) * kKS + d];
        vw[i] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
      }
      const v16bf vf = halo::mk<v16bf>(vw);
      oacc[c] = halo::mma(vf, pf, oacc[c]);
    }
    __syncthreads();
  }

  if (!head_ok) return;
  const bool has_valid = (l_run > 0.f);
  const float inv_l = has_valid ? (1.f / l_run) : 0.f;
  std::uint16_t* op = out + static_cast<std::int64_t>(tok) * o_tok + static_cast<std::int64_t>(head) * o_head;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      op[wave * 64 + c * 16 + halo::d_row(lane, e)] = halo::f32_to_bf16(oacc[c][e] * inv_l);
    }
  }
  if (wave == 0 && half == 0) {
    const std::int64_t loff = static_cast<std::int64_t>(tok) * lse_tok + head;
    if (lse != nullptr) {
      lse[loff] = has_valid ? (m_run * kLn2 + logf(l_run)) : INFINITY;
    }
    if (max_logits != nullptr) {
      max_logits[loff] = has_valid ? (m_run * kLn2) : -INFINITY;
    }
  }
}

}  // namespace

void sparse_mqa_bf16(const SparseMqa& p, hipStream_t s) {
  if (p.T <= 0 || p.H <= 0) return;
  const int hblocks = (p.H + 15) / 16;
  const float scale_log2e = p.scale * kLog2E;
  hipLaunchKernelGGL(sparse_mqa_bf16_kernel, dim3(p.T, hblocks), dim3(kMqaThreads), 0, s,
                     p.q, p.q_tok, p.q_head, p.kv, p.kv_stride, p.num_kv,
                     p.indices, p.idx_tok, p.topk_length, p.index_topk,
                     scale_log2e, p.H, p.out, p.o_tok, p.o_head,
                     p.max_logits, p.lse, p.lse_tok);
  check_err("sparse_mqa_bf16");
}

}  // namespace strix_kernels
