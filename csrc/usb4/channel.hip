// SPDX-License-Identifier: Apache-2.0
// GPU <-> USB4 channel for a two-rank tensor-parallel pair, safe to record into HIP graphs.
//
// Every collective is two kernels on the caller's stream plus work on a persistent CPU
// progress thread:
//
//   post kernel     copies the local operand into a pinned TX buffer, takes the next sequence
//                   number from a device-resident counter, writes the op descriptor and
//                   publishes tx_seq (system-scope release) in a coherent host page.
//   progress thread spins on tx_seq, moves the bytes over the tbstreams (TbStreamSet) and
//                   publishes rx_seq.
//   finish kernel   spins until rx_seq reaches its sequence number, then combines the peer's
//                   bytes from the pinned RX buffer (sum, copy or gather) into the output.
//
// Nothing a replayed graph needs is baked in at capture time: the sequence number lives in
// device memory and advances on every replay, and the progress thread is driven only by what
// the kernels publish. One TX and one RX buffer suffice: ops on the pair are serialised on one
// stream, the progress thread starts op n+1 only after the GPU published it (so after the
// finish kernel of op n consumed RX), and write() copies TX out before it returns.
#include "channel.hpp"

#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace strix_usb4 {
namespace {

using Clock = std::chrono::steady_clock;

void check(hipError_t e, const char* what) {
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_usb4: ") + what + ": " + hipGetErrorString(e));
}

int env_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::atoi(v) : fallback;
}

__device__ inline void store_release_sys(volatile std::uint64_t* p, std::uint64_t v) {
  __hip_atomic_store(const_cast<std::uint64_t*>(p), v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ inline std::uint64_t load_acquire_sys(volatile std::uint64_t* p) {
  return __hip_atomic_load(const_cast<std::uint64_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Copy `bytes` (multiple of 16 when aligned, any size otherwise) into ring slot ((seq+1) & 1), then publish.
__global__ void post_kernel(const std::uint8_t* __restrict__ src, std::uint64_t bytes,
                            std::uint8_t* __restrict__ tx_base, std::uint64_t slot_stride, HostCtl* ctl, DevState* st,
                            std::uint32_t kind) {
  const std::uint64_t next_seq = st->seq + 1;
  const int slot = static_cast<int>(next_seq & 1ull);
  std::uint8_t* tx = tx_base + static_cast<std::uint64_t>(slot) * slot_stride;
  const std::uint64_t tid = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x;
  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  if (src) {
    const std::uint64_t vec = bytes / 16;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(tx);
    for (std::uint64_t i = tid; i < vec; i += stride) d4[i] = s4[i];
    for (std::uint64_t i = vec * 16 + tid; i < bytes; i += stride) tx[i] = src[i];
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x != 0) return;
  const std::uint32_t done = atomicAdd(&st->blocks_done, 1u) + 1u;
  if (done != gridDim.x) return;
  // Last block: every block's copy is visible system-wide. Publish unless channel aborted.
  st->blocks_done = 0;
  if (load_acquire_sys(&ctl->abort) != 0) return;
  st->seq = next_seq;
  ctl->desc_bytes[slot] = bytes;
  ctl->desc_kind[slot] = kind;
  __threadfence_system();
  store_release_sys(&ctl->tx_seq, next_seq);
}

// Block until the progress thread finished op (st->seq - seq_lag) (or failed). Returns false on failure.
// Only block 0 polls the coherent host page; it then opens a device-memory gate the other blocks
// spin on in L2. Many blocks hammering host memory slowed the CPU-side transfer ~2.5x.
// Consumer gate (Kirei #1498): check ctl->abort immediately on entry, periodically during spin,
// and once more before accepting rx_seq so a failed transport never feeds corrupt RX bytes.
__device__ inline bool wait_rx(HostCtl* ctl, DevState* st, int seq_lag, std::uint64_t timeout_ticks) {
  __shared__ int ok;
  if (threadIdx.x == 0) {
    const std::uint64_t seq = st->seq - static_cast<std::uint64_t>(seq_lag);
    int good = 1;
    if (blockIdx.x == 0) {
      if (load_acquire_sys(&ctl->abort) != 0) {
        good = 0;
      } else {
        const std::uint64_t t0 = wall_clock64();
        unsigned polls = 0;
        while (load_acquire_sys(&ctl->rx_seq) < seq) {
          // Check abort every 64 polls and realtime clock every 256 polls (avoids s_sendmsg_rtn stall).
          if ((++polls & 63u) == 0u) {
            if (load_acquire_sys(&ctl->abort) != 0) { good = 0; break; }
            if ((polls & 255u) == 0u && wall_clock64() - t0 > timeout_ticks) {
              st->error = 1;
              store_release_sys(&ctl->gpu_timeout, 1);
              good = 0;
              break;
            }
          }
          __builtin_amdgcn_s_sleep(2);
        }
        if (good && load_acquire_sys(&ctl->abort) != 0) good = 0;
      }
      __hip_atomic_store(&st->gate, good ? seq : ~0ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      std::uint64_t g;
      while ((g = __hip_atomic_load(&st->gate, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) < seq)
        __builtin_amdgcn_s_sleep(1);
      good = g == ~0ull ? 0 : 1;
      if (good) __atomic_thread_fence(__ATOMIC_ACQUIRE);  // rx data was released system-wide before rx_seq
    }
    ok = good;
  }
  __syncthreads();
  return ok != 0;
}

// 16-bit element types on raw bits (no dependence on the HIP bf16/half headers).
struct BF16 {
  using bits = std::uint16_t;
  __device__ static inline float load(bits v) { return __uint_as_float(static_cast<std::uint32_t>(v) << 16); }
  __device__ static inline bits store(float f) {
    std::uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) return static_cast<bits>((u >> 16) | ((u & 0xFFFFu) ? 0x40u : 0u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<bits>(u >> 16);
  }
};
struct F16 {
  using bits = std::uint16_t;
  __device__ static inline float load(bits v) { return static_cast<float>(__builtin_bit_cast(_Float16, v)); }
  __device__ static inline bits store(float f) { return __builtin_bit_cast(bits, static_cast<_Float16>(f)); }
};
struct F32 {
  using bits = float;
  __device__ static inline float load(bits v) { return v; }
  __device__ static inline bits store(float f) { return f; }
};
struct I8 {
  using bits = std::int8_t;
  __device__ static inline int load(bits v) { return static_cast<int>(v); }
  __device__ static inline bits store(int v) { return static_cast<bits>(v); }
};

// out[i] = a[i] + rx[i], computed in f32 and rounded once. Both ranks compute the same sum
// (addition is commutative), so the two halves of the pair stay bit-identical.
// 16-byte loads from the uncached RX buffer match allreduce_small_kernel (element loads are slow).
template <typename E>
__global__ void finish_sum_kernel(typename E::bits* __restrict__ out, const typename E::bits* __restrict__ a,
                                  const std::uint8_t* __restrict__ rx_base, std::uint64_t slot_stride,
                                  std::uint64_t n, int seq_lag, HostCtl* ctl, DevState* st,
                                  std::uint64_t timeout_ticks) {
  if (!wait_rx(ctl, st, seq_lag, timeout_ticks)) return;
  const int slot = static_cast<int>((st->seq - static_cast<std::uint64_t>(seq_lag)) & 1ull);
  const auto* rx = reinterpret_cast<const typename E::bits*>(rx_base + static_cast<std::uint64_t>(slot) * slot_stride);
  const std::uint64_t tid = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x;
  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  constexpr int kPer = 16 / sizeof(typename E::bits);
  const bool aligned = ((reinterpret_cast<std::uintptr_t>(out) | reinterpret_cast<std::uintptr_t>(a) |
                         reinterpret_cast<std::uintptr_t>(rx)) & 15u) == 0;
  const std::uint64_t nvec = aligned ? n / kPer : 0;
  const uint4* a4 = reinterpret_cast<const uint4*>(a);
  const uint4* r4 = reinterpret_cast<const uint4*>(rx);
  uint4* o4 = reinterpret_cast<uint4*>(out);
  for (std::uint64_t i = tid; i < nvec; i += stride) {
    const uint4 av = a4[i], rv = r4[i];
    uint4 ov;
    const auto* ae = reinterpret_cast<const typename E::bits*>(&av);
    const auto* re = reinterpret_cast<const typename E::bits*>(&rv);
    auto* oe = reinterpret_cast<typename E::bits*>(&ov);
#pragma unroll
    for (int k = 0; k < kPer; ++k) oe[k] = E::store(E::load(ae[k]) + E::load(re[k]));
    o4[i] = ov;
  }
  for (std::uint64_t i = nvec * kPer + tid; i < n; i += stride) out[i] = E::store(E::load(a[i]) + E::load(rx[i]));
}

// Decode-size all-reduce in ONE single-block kernel: copy to TX, publish, wait, sum. Saves the
// second launch (and its gap) of the post + finish pair for the 188 per-token decode reductions.
template <typename E>
__global__ void allreduce_small_kernel(typename E::bits* __restrict__ out, const typename E::bits* __restrict__ a,
                                       std::uint8_t* __restrict__ tx_base, const std::uint8_t* __restrict__ rx_base,
                                       std::uint64_t slot_stride, std::uint64_t n, HostCtl* ctl, DevState* st,
                                       std::uint64_t timeout_ticks) {
  const std::uint64_t next_seq = st->seq + 1;
  const int slot = static_cast<int>(next_seq & 1ull);
  std::uint8_t* tx = tx_base + static_cast<std::uint64_t>(slot) * slot_stride;
  const auto* rx = reinterpret_cast<const typename E::bits*>(rx_base + static_cast<std::uint64_t>(slot) * slot_stride);
  const std::uint64_t bytes = n * sizeof(typename E::bits);
  const std::uint64_t vec = bytes / 16;
  const uint4* s4 = reinterpret_cast<const uint4*>(a);
  uint4* d4 = reinterpret_cast<uint4*>(tx);
  for (std::uint64_t i = threadIdx.x; i < vec; i += blockDim.x) d4[i] = s4[i];
  const std::uint8_t* sb = reinterpret_cast<const std::uint8_t*>(a);
  for (std::uint64_t i = vec * 16 + threadIdx.x; i < bytes; i += blockDim.x) tx[i] = sb[i];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && load_acquire_sys(&ctl->abort) == 0) {
    st->seq = next_seq;
    ctl->desc_bytes[slot] = bytes;
    ctl->desc_kind[slot] = kExchange;
    __threadfence_system();
    store_release_sys(&ctl->tx_seq, next_seq);
  }
  __syncthreads();
  if (!wait_rx(ctl, st, 0, timeout_ticks)) return;
  // 16-byte loads from the uncached RX buffer (element loads are slow once messages exceed a few KiB)
  constexpr int kPer = 16 / sizeof(typename E::bits);
  const bool aligned = ((reinterpret_cast<std::uintptr_t>(out) | reinterpret_cast<std::uintptr_t>(a)) & 15u) == 0;
  const std::uint64_t nvec = aligned ? n / kPer : 0;
  const uint4* r4 = reinterpret_cast<const uint4*>(rx);
  uint4* o4 = reinterpret_cast<uint4*>(out);
  for (std::uint64_t i = threadIdx.x; i < nvec; i += blockDim.x) {
    const uint4 av = s4[i], rv = r4[i];
    uint4 ov;
    const auto* ae = reinterpret_cast<const typename E::bits*>(&av);
    const auto* re = reinterpret_cast<const typename E::bits*>(&rv);
    auto* oe = reinterpret_cast<typename E::bits*>(&ov);
#pragma unroll
    for (int k = 0; k < kPer; ++k) oe[k] = E::store(E::load(ae[k]) + E::load(re[k]));
    o4[i] = ov;
  }
  for (std::uint64_t i = nvec * kPer + threadIdx.x; i < n; i += blockDim.x)
    out[i] = E::store(E::load(a[i]) + E::load(rx[i]));
}

// Decode all-reduce fused with the residual add and RMSNorm that follow it (vLLM's native
// fused_add_rms_norm order): s = round(a + rx) (the all-reduce result), x = f32(s) + f32(res),
// res_out = round(x), y = round(round(x * rsqrt(mean(x^2) + eps)) * w). One block, rows <= 16 KiB.
constexpr int kArNormMaxPer = 32;  // elements per thread per row: H <= 256 * 32 = 8192
template <typename E>
__global__ void allreduce_add_rmsnorm_kernel(typename E::bits* __restrict__ out, typename E::bits* __restrict__ res_out,
                                             const typename E::bits* __restrict__ a,
                                             const typename E::bits* __restrict__ res,
                                             const typename E::bits* __restrict__ w,
                                             std::uint8_t* __restrict__ tx_base,
                                             const std::uint8_t* __restrict__ rx_base, std::uint64_t slot_stride,
                                             int rows, int H, float eps, HostCtl* ctl, DevState* st,
                                             std::uint64_t timeout_ticks) {
  const std::uint64_t next_seq = st->seq + 1;
  const int slot = static_cast<int>(next_seq & 1ull);
  std::uint8_t* tx = tx_base + static_cast<std::uint64_t>(slot) * slot_stride;
  const auto* rx = reinterpret_cast<const typename E::bits*>(rx_base + static_cast<std::uint64_t>(slot) * slot_stride);
  const std::uint64_t n = static_cast<std::uint64_t>(rows) * H;
  const std::uint64_t bytes = n * sizeof(typename E::bits);
  const std::uint64_t vec = bytes / 16;
  const uint4* s4 = reinterpret_cast<const uint4*>(a);
  uint4* d4 = reinterpret_cast<uint4*>(tx);
  for (std::uint64_t i = threadIdx.x; i < vec; i += blockDim.x) d4[i] = s4[i];
  const std::uint8_t* sb = reinterpret_cast<const std::uint8_t*>(a);
  for (std::uint64_t i = vec * 16 + threadIdx.x; i < bytes; i += blockDim.x) tx[i] = sb[i];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && load_acquire_sys(&ctl->abort) == 0) {
    st->seq = next_seq;
    ctl->desc_bytes[slot] = bytes;
    ctl->desc_kind[slot] = kExchange;
    __threadfence_system();
    store_release_sys(&ctl->tx_seq, next_seq);
  }
  __syncthreads();
  if (!wait_rx(ctl, st, 0, timeout_ticks)) return;
  __shared__ float red[32];
  // Vector path: each thread owns C = H / blockDim contiguous elements, C a multiple of 8 (16 B).
  const int C = H / static_cast<int>(blockDim.x);
  const bool vec_ok = C * static_cast<int>(blockDim.x) == H && C % 8 == 0 && C <= kArNormMaxPer;
  for (int r = 0; r < rows; ++r) {
    const std::int64_t base = static_cast<std::int64_t>(r) * H;
    float xv[kArNormMaxPer];
    float ss = 0.f;
    if (vec_ok) {
      const int e0 = threadIdx.x * C;
#pragma unroll
      for (int q = 0; q < kArNormMaxPer / 8; ++q) {
        if (q * 8 < C) {
          const int e = e0 + q * 8;
          const uint4 va = *reinterpret_cast<const uint4*>(a + base + e);
          const uint4 vr = *reinterpret_cast<const uint4*>(rx + base + e);
          const uint4 vs = *reinterpret_cast<const uint4*>(res + base + e);
          const std::uint32_t wa[4] = {va.x, va.y, va.z, va.w};
          const std::uint32_t wr[4] = {vr.x, vr.y, vr.z, vr.w};
          const std::uint32_t ws[4] = {vs.x, vs.y, vs.z, vs.w};
          std::uint32_t wo[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            std::uint32_t packed = 0;
#pragma unroll
            for (int hlf = 0; hlf < 2; ++hlf) {
              const auto ta = static_cast<typename E::bits>(wa[k] >> (16 * hlf));
              const auto tr = static_cast<typename E::bits>(wr[k] >> (16 * hlf));
              const auto ts = static_cast<typename E::bits>(ws[k] >> (16 * hlf));
              const float x = E::load(E::store(E::load(ta) + E::load(tr))) + E::load(ts);
              xv[q * 8 + k * 2 + hlf] = x;
              ss += x * x;
              packed |= static_cast<std::uint32_t>(E::store(x)) << (16 * hlf);
            }
            wo[k] = packed;
          }
          *reinterpret_cast<uint4*>(res_out + base + e) = uint4{wo[0], wo[1], wo[2], wo[3]};
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < kArNormMaxPer; ++j) {
        const int i = threadIdx.x + j * blockDim.x;
        if (i < H) {
          const float x = E::load(E::store(E::load(a[base + i]) + E::load(rx[base + i]))) + E::load(res[base + i]);
          res_out[base + i] = E::store(x);
          xv[j] = x;
          ss += x * x;
        }
      }
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 32);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
      float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
      if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(red[0] / static_cast<float>(H) + eps);
    if (vec_ok) {
      const int e0 = threadIdx.x * C;
#pragma unroll
      for (int q = 0; q < kArNormMaxPer / 8; ++q) {
        if (q * 8 < C) {
          const int e = e0 + q * 8;
          const uint4 vw = *reinterpret_cast<const uint4*>(w + e);
          const std::uint32_t ww[4] = {vw.x, vw.y, vw.z, vw.w};
          std::uint32_t wo[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            std::uint32_t packed = 0;
#pragma unroll
            for (int hlf = 0; hlf < 2; ++hlf) {
              const auto tw = static_cast<typename E::bits>(ww[k] >> (16 * hlf));
              const float y = E::load(E::store(xv[q * 8 + k * 2 + hlf] * inv)) * E::load(tw);
              packed |= static_cast<std::uint32_t>(E::store(y)) << (16 * hlf);
            }
            wo[k] = packed;
          }
          *reinterpret_cast<uint4*>(out + base + e) = uint4{wo[0], wo[1], wo[2], wo[3]};
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < kArNormMaxPer; ++j) {
        const int i = threadIdx.x + j * blockDim.x;
        if (i < H) out[base + i] = E::store(E::load(E::store(xv[j] * inv)) * E::load(w[i]));
      }
    }
    __syncthreads();  // red[] reuse by the next row
  }
}

// dst[i] = rx[i] (recv, gather peer half). Byte copy, vectorised.
__global__ void finish_copy_kernel(std::uint8_t* __restrict__ dst, const std::uint8_t* __restrict__ rx_base,
                                   std::uint64_t slot_stride, std::uint64_t bytes, int seq_lag, HostCtl* ctl,
                                   DevState* st, std::uint64_t timeout_ticks) {
  if (!wait_rx(ctl, st, seq_lag, timeout_ticks)) return;
  if (!dst) return;
  const int slot = static_cast<int>((st->seq - static_cast<std::uint64_t>(seq_lag)) & 1ull);
  const std::uint8_t* rx = rx_base + static_cast<std::uint64_t>(slot) * slot_stride;
  const std::uint64_t tid = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x;
  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const std::uint64_t vec = bytes / 16;
  if ((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(rx)) % 16 == 0) {
    const uint4* s4 = reinterpret_cast<const uint4*>(rx);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (std::uint64_t i = tid; i < vec; i += stride) d4[i] = s4[i];
    for (std::uint64_t i = vec * 16 + tid; i < bytes; i += stride) dst[i] = rx[i];
  } else {
    for (std::uint64_t i = tid; i < bytes; i += stride) dst[i] = rx[i];
  }
}

unsigned grid_for(std::uint64_t work, unsigned per_block, unsigned max_blocks) {
  std::uint64_t g = (work + per_block - 1) / per_block;
  if (g < 1) g = 1;
  if (g > max_blocks) g = max_blocks;
  return static_cast<unsigned>(g);
}

}  // namespace

Channel::Channel(std::vector<std::string> paths, int rank, std::size_t capacity, int open_timeout_ms)
    : streams_(std::move(paths), rank, open_timeout_ms), rank_(rank), capacity_(capacity) {
  init_buffers();
}

Channel::Channel(std::vector<int> fds, int rank, std::size_t capacity)
    : streams_(std::move(fds), rank), rank_(rank), capacity_(capacity) {
  init_buffers();
}

void Channel::init_buffers() {
  timeout_ms_ = env_int("VLLM_STRIX_USB4_TIMEOUT_MS", 600000);
  if (timeout_ms_ <= 0) throw std::invalid_argument("strix_usb4: VLLM_STRIX_USB4_TIMEOUT_MS must be > 0");
  idle_spin_us_ = env_int("VLLM_STRIX_USB4_IDLE_SPIN_US", 20000);
  if (idle_spin_us_ < 0) throw std::invalid_argument("strix_usb4: VLLM_STRIX_USB4_IDLE_SPIN_US must be >= 0");
  progress_cpu_ = env_int("VLLM_STRIX_USB4_PROGRESS_CPU", -1);
  const int mb = env_int("VLLM_STRIX_USB4_MAX_BLOCKS", 80);
  if (mb < 1) throw std::invalid_argument("strix_usb4: VLLM_STRIX_USB4_MAX_BLOCKS must be >= 1");
  max_blocks_ = static_cast<unsigned>(mb);
  fused_small_ = env_int("VLLM_STRIX_USB4_FUSED_SMALL", 1) != 0;
  fused_max_ = static_cast<std::size_t>(env_int("VLLM_STRIX_USB4_FUSED_MAX", 16384));  // bytes; spec verify rows exceed 16 KiB
  slot_stride_ = (capacity_ / 2) & ~std::size_t{63};
  if (slot_stride_ == 0) slot_stride_ = capacity_;
  const int pipe_mb = env_int("VLLM_STRIX_USB4_PIPE_MB", 4);
  pipe_chunk_ = pipe_mb > 0 ? std::min(slot_stride_, static_cast<std::size_t>(pipe_mb) << 20) : 0;
  const unsigned coherent = hipHostMallocMapped | hipHostMallocCoherent;
  check(hipHostMalloc(reinterpret_cast<void**>(&ctl_), sizeof(HostCtl), coherent), "hipHostMalloc ctl");
  std::memset(ctl_, 0, sizeof(HostCtl));
  check(hipHostMalloc(reinterpret_cast<void**>(&tx_), capacity_, coherent), "hipHostMalloc tx");
  check(hipHostMalloc(reinterpret_cast<void**>(&rx_), capacity_, coherent), "hipHostMalloc rx");
  check(hipHostGetDevicePointer(reinterpret_cast<void**>(&ctl_dev_), ctl_, 0), "device ptr ctl");
  check(hipHostGetDevicePointer(reinterpret_cast<void**>(&tx_dev_), tx_, 0), "device ptr tx");
  check(hipHostGetDevicePointer(reinterpret_cast<void**>(&rx_dev_), rx_, 0), "device ptr rx");
  check(hipMalloc(reinterpret_cast<void**>(&st_), sizeof(DevState)), "hipMalloc state");
  check(hipMemset(st_, 0, sizeof(DevState)), "hipMemset state");
  int dev = 0, khz = 0;
  check(hipGetDevice(&dev), "hipGetDevice");
  check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev), "wall clock rate");
  wall_khz_ = khz > 0 ? static_cast<std::uint64_t>(khz) : 100000ull;
  check(hipDeviceSynchronize(), "sync");
}

Channel::~Channel() {
  stop_progress();
  // The descriptors are closed by streams_' destructor. If the pair failed we never reach a
  // clean goodbye; the caller is expected to keep the process (and so the fds) alive until the
  // peer has also stopped, see vllm_strix.communicator.
  if (st_) (void)hipFree(st_);
  if (rx_) (void)hipHostFree(rx_);
  if (tx_) (void)hipHostFree(tx_);
  if (ctl_) (void)hipHostFree(ctl_);
}

std::string Channel::pair(std::uint64_t nonce, int timeout_ms) {
  std::string desc = streams_.pair(nonce, timeout_ms);
  start_progress();
  return desc;
}

void Channel::start_progress() {
  if (progress_.joinable()) return;
  stop_.store(false);
  progress_ = std::thread([this] { progress_loop(); });
}

void Channel::stop_progress() {
  stop_.store(true);
  if (progress_.joinable()) progress_.join();
}

void Channel::progress_loop() {
  if (progress_cpu_ >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(progress_cpu_, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
  }
  std::uint64_t done = 0;
  auto last_work = Clock::now();
  while (!stop_.load(std::memory_order_relaxed)) {
    const std::uint64_t seq = __atomic_load_n(&ctl_->tx_seq, __ATOMIC_ACQUIRE);
    if (seq == done) {
      if (Clock::now() - last_work > std::chrono::microseconds(idle_spin_us_))
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      else
        __builtin_ia32_pause();
      continue;
    }
    if (seq > done + 2) {
      fail("sequence jumped from " + std::to_string(done) + " to " + std::to_string(seq) +
           " (exceeded 2-slot pipeline depth)");
      return;
    }
    while (done < seq) {
      const std::uint64_t next = done + 1;
      const int slot = static_cast<int>(next & 1ull);
      const std::uint64_t bytes = ctl_->desc_bytes[slot];
      const std::uint64_t kind = ctl_->desc_kind[slot];
      std::uint8_t* tx_slot = tx_ + static_cast<std::size_t>(slot) * slot_stride_;
      std::uint8_t* rx_slot = rx_ + static_cast<std::size_t>(slot) * slot_stride_;
      bool ok = false;
      switch (kind) {
        case kExchange: ok = streams_.exchange(tx_slot, rx_slot, bytes, next, timeout_ms_); break;
        case kSend: ok = streams_.send(tx_slot, bytes, next, timeout_ms_); break;
        case kRecv: ok = streams_.recv(rx_slot, bytes, next, timeout_ms_); break;
        default: ok = false;
      }
      if (!ok) {
        fail(streams_.failed() ? streams_.error() : "unknown op kind " + std::to_string(kind));
        return;
      }
      done = next;
      __atomic_store_n(&ctl_->rx_seq, done, __ATOMIC_RELEASE);
      last_work = Clock::now();
    }
  }
}

void Channel::fail(const std::string& why) {
  {
    std::lock_guard<std::mutex> lk(err_mu_);
    error_ = why;
  }
  __atomic_store_n(&ctl_->abort, 1, __ATOMIC_RELEASE);
}

std::string Channel::error() const {
  std::lock_guard<std::mutex> lk(err_mu_);
  if (!error_.empty()) return error_;
  if (__atomic_load_n(&ctl_->gpu_timeout, __ATOMIC_ACQUIRE)) return "GPU wait timed out";
  return {};
}

void Channel::check_healthy() const {
  if (__atomic_load_n(&ctl_->abort, __ATOMIC_ACQUIRE) || __atomic_load_n(&ctl_->gpu_timeout, __ATOMIC_ACQUIRE))
    throw std::runtime_error("strix_usb4: channel failed: " + error());
}

std::uint64_t Channel::timeout_ticks() const {
  return static_cast<std::uint64_t>(timeout_ms_ + 30000) * wall_khz_;  // wall_clock64 ticks
}

void Channel::launch_post(const void* src, std::size_t bytes, std::uint32_t kind, hipStream_t s) {
  const unsigned grid = src ? grid_for(bytes, 256 * 16 * 4, max_blocks_) : 1;
  hipLaunchKernelGGL(post_kernel, dim3(grid), dim3(256), 0, s, static_cast<const std::uint8_t*>(src),
                     static_cast<std::uint64_t>(bytes), tx_dev_, static_cast<std::uint64_t>(slot_stride_), ctl_dev_,
                     st_, kind);
  check(hipGetLastError(), "post_kernel");
}

void Channel::launch_finish_sum(void* out, const void* a, std::size_t n, int dtype, int seq_lag, hipStream_t s) {
  const std::size_t esize = dtype_size(dtype);
  // Decode-size messages (<= 16 KiB): one block. Above that one block reading uncached RX is slow.
  const unsigned grid = n * esize <= 16384 ? 1u : grid_for(n, 256 * 8, max_blocks_);
  switch (dtype) {
    case kBF16:
      hipLaunchKernelGGL(finish_sum_kernel<BF16>, dim3(grid), dim3(256), 0, s, reinterpret_cast<std::uint16_t*>(out),
                         reinterpret_cast<const std::uint16_t*>(a), rx_dev_, static_cast<std::uint64_t>(slot_stride_),
                         static_cast<std::uint64_t>(n), seq_lag, ctl_dev_, st_, timeout_ticks());
      break;
    case kF16:
      hipLaunchKernelGGL(finish_sum_kernel<F16>, dim3(grid), dim3(256), 0, s, reinterpret_cast<std::uint16_t*>(out),
                         reinterpret_cast<const std::uint16_t*>(a), rx_dev_, static_cast<std::uint64_t>(slot_stride_),
                         static_cast<std::uint64_t>(n), seq_lag, ctl_dev_, st_, timeout_ticks());
      break;
    case kF32:
      hipLaunchKernelGGL(finish_sum_kernel<F32>, dim3(grid), dim3(256), 0, s, reinterpret_cast<float*>(out),
                         reinterpret_cast<const float*>(a), rx_dev_, static_cast<std::uint64_t>(slot_stride_),
                         static_cast<std::uint64_t>(n), seq_lag, ctl_dev_, st_, timeout_ticks());
      break;
    case kI8:
      hipLaunchKernelGGL(finish_sum_kernel<I8>, dim3(grid), dim3(256), 0, s, reinterpret_cast<std::int8_t*>(out),
                         reinterpret_cast<const std::int8_t*>(a), rx_dev_, static_cast<std::uint64_t>(slot_stride_),
                         static_cast<std::uint64_t>(n), seq_lag, ctl_dev_, st_, timeout_ticks());
      break;
    default:
      throw std::invalid_argument("strix_usb4: all_reduce dtype must be bf16, f16, f32 or i8");
  }
  check(hipGetLastError(), "finish_sum_kernel");
}

void Channel::all_reduce(void* out, const void* in, std::size_t numel, int dtype, hipStream_t s, bool split_wait) {
  check_healthy();
  const std::size_t esize = dtype_size(dtype);
  const std::size_t total_bytes = numel * esize;
  // Double-buffered prefill pipeline: overlap GPU->TX copy of slice k+1 and RX->GPU sum of slice k-1
  // with the USB4 wire exchange of slice k on one HIP stream (100% graph-capturable).
  if (!split_wait && pipe_chunk_ > 0 && slot_stride_ >= pipe_chunk_ && total_bytes >= 2 * pipe_chunk_) {
    const std::size_t per_slice = (pipe_chunk_ / esize) & ~std::size_t{15};
    if (per_slice > 0) {
      std::size_t prev_off = 0;
      std::size_t prev_n = std::min(per_slice, numel);
      launch_post(in, prev_n * esize, kExchange, s);
      for (std::size_t off = prev_n; off < numel; off += per_slice) {
        const std::size_t n = std::min(per_slice, numel - off);
        const auto* a = static_cast<const std::uint8_t*>(in) + off * esize;
        launch_post(a, n * esize, kExchange, s);
        const auto* pa = static_cast<const std::uint8_t*>(in) + prev_off * esize;
        auto* po = static_cast<std::uint8_t*>(out) + prev_off * esize;
        launch_finish_sum(po, pa, prev_n, dtype, 1, s);
        prev_off = off;
        prev_n = n;
      }
      const auto* pa = static_cast<const std::uint8_t*>(in) + prev_off * esize;
      auto* po = static_cast<std::uint8_t*>(out) + prev_off * esize;
      launch_finish_sum(po, pa, prev_n, dtype, 0, s);
      return;
    }
  }
  const std::size_t per_chunk = slot_stride_ / esize;
  for (std::size_t off = 0; off < numel; off += per_chunk) {
    const std::size_t n = std::min(per_chunk, numel - off);
    const auto* a = static_cast<const std::uint8_t*>(in) + off * esize;
    auto* o = static_cast<std::uint8_t*>(out) + off * esize;
    if (n * esize <= fused_max_ && fused_small_ && !split_wait) {  // decode: one fused single-block kernel
      switch (dtype) {
        case kBF16:
          hipLaunchKernelGGL(allreduce_small_kernel<BF16>, dim3(1), dim3(256), 0, s, reinterpret_cast<std::uint16_t*>(o),
                             reinterpret_cast<const std::uint16_t*>(a), tx_dev_, rx_dev_,
                             static_cast<std::uint64_t>(slot_stride_), static_cast<std::uint64_t>(n), ctl_dev_, st_,
                             timeout_ticks());
          break;
        case kF16:
          hipLaunchKernelGGL(allreduce_small_kernel<F16>, dim3(1), dim3(256), 0, s, reinterpret_cast<std::uint16_t*>(o),
                             reinterpret_cast<const std::uint16_t*>(a), tx_dev_, rx_dev_,
                             static_cast<std::uint64_t>(slot_stride_), static_cast<std::uint64_t>(n), ctl_dev_, st_,
                             timeout_ticks());
          break;
        case kF32:
          hipLaunchKernelGGL(allreduce_small_kernel<F32>, dim3(1), dim3(256), 0, s, reinterpret_cast<float*>(o),
                             reinterpret_cast<const float*>(a), tx_dev_, rx_dev_,
                             static_cast<std::uint64_t>(slot_stride_), static_cast<std::uint64_t>(n), ctl_dev_, st_,
                             timeout_ticks());
          break;
        case kI8:
          hipLaunchKernelGGL(allreduce_small_kernel<I8>, dim3(1), dim3(256), 0, s, reinterpret_cast<std::int8_t*>(o),
                             reinterpret_cast<const std::int8_t*>(a), tx_dev_, rx_dev_,
                             static_cast<std::uint64_t>(slot_stride_), static_cast<std::uint64_t>(n), ctl_dev_, st_,
                             timeout_ticks());
          break;
        default:
          throw std::invalid_argument("strix_usb4: all_reduce dtype must be bf16, f16, f32 or i8");
      }
      check(hipGetLastError(), "allreduce_small_kernel");
      continue;
    }
    launch_post(a, n * esize, kExchange, s);
    if (split_wait) {
      hipLaunchKernelGGL(finish_copy_kernel, dim3(1), dim3(64), 0, s, nullptr, rx_dev_,
                         static_cast<std::uint64_t>(slot_stride_), 0ull, 0, ctl_dev_, st_, timeout_ticks());
      check(hipGetLastError(), "finish_copy_kernel (wait)");
    }
    launch_finish_sum(o, a, n, dtype, 0, s);
  }
}

bool Channel::allreduce_add_rmsnorm(void* out, void* res_out, const void* in, const void* res, const void* weight,
                                    int rows, int H, float eps, int dtype, hipStream_t s) {
  check_healthy();
  const std::size_t esize = dtype_size(dtype);
  if (dtype == kF32 || dtype == kI8 || rows <= 0 || H <= 0 || H > 256 * kArNormMaxPer ||
      static_cast<std::size_t>(rows) * H * esize > 16384 || static_cast<std::size_t>(rows) * H * esize > slot_stride_)
    return false;
  // the kernel's vector path assumes 16-byte aligned rows
  const auto al = [](const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; };
  if (!al(out) || !al(res_out) || !al(in) || !al(res) || !al(weight)) return false;
  if (dtype == kBF16)
    hipLaunchKernelGGL(allreduce_add_rmsnorm_kernel<BF16>, dim3(1), dim3(256), 0, s, static_cast<std::uint16_t*>(out),
                       static_cast<std::uint16_t*>(res_out), static_cast<const std::uint16_t*>(in),
                       static_cast<const std::uint16_t*>(res), static_cast<const std::uint16_t*>(weight), tx_dev_,
                       rx_dev_, static_cast<std::uint64_t>(slot_stride_), rows, H, eps, ctl_dev_, st_,
                       timeout_ticks());
  else
    hipLaunchKernelGGL(allreduce_add_rmsnorm_kernel<F16>, dim3(1), dim3(256), 0, s, static_cast<std::uint16_t*>(out),
                       static_cast<std::uint16_t*>(res_out), static_cast<const std::uint16_t*>(in),
                       static_cast<const std::uint16_t*>(res), static_cast<const std::uint16_t*>(weight), tx_dev_,
                       rx_dev_, static_cast<std::uint64_t>(slot_stride_), rows, H, eps, ctl_dev_, st_,
                       timeout_ticks());
  check(hipGetLastError(), "allreduce_add_rmsnorm_kernel");
  return true;
}

// Symmetric swap: send `bytes` from src, receive the peer's `bytes` into dst.
void Channel::swap(void* dst, const void* src, std::size_t bytes, hipStream_t s) {
  check_healthy();
  for (std::size_t off = 0; off < bytes; off += slot_stride_) {
    const std::size_t n = std::min(slot_stride_, bytes - off);
    launch_post(static_cast<const std::uint8_t*>(src) + off, n, kExchange, s);
    hipLaunchKernelGGL(finish_copy_kernel, dim3(grid_for(n, 256 * 16 * 4, max_blocks_)), dim3(256), 0, s,
                       static_cast<std::uint8_t*>(dst) + off, rx_dev_, static_cast<std::uint64_t>(slot_stride_),
                       static_cast<std::uint64_t>(n), 0, ctl_dev_, st_, timeout_ticks());
    check(hipGetLastError(), "finish_copy_kernel");
  }
}

void Channel::send(const void* src, std::size_t bytes, hipStream_t s) {
  check_healthy();
  for (std::size_t off = 0; off < bytes; off += slot_stride_) {
    const std::size_t n = std::min(slot_stride_, bytes - off);
    launch_post(static_cast<const std::uint8_t*>(src) + off, n, kSend, s);
    // Wait for completion too, so TX is not overwritten by the next op before write() copied it.
    hipLaunchKernelGGL(finish_copy_kernel, dim3(1), dim3(64), 0, s, nullptr, rx_dev_,
                       static_cast<std::uint64_t>(slot_stride_), 0ull, 0, ctl_dev_, st_, timeout_ticks());
    check(hipGetLastError(), "finish_copy_kernel");
  }
}

void Channel::recv(void* dst, std::size_t bytes, hipStream_t s) {
  check_healthy();
  for (std::size_t off = 0; off < bytes; off += slot_stride_) {
    const std::size_t n = std::min(slot_stride_, bytes - off);
    launch_post(nullptr, n, kRecv, s);
    hipLaunchKernelGGL(finish_copy_kernel, dim3(grid_for(n, 256 * 16 * 4, max_blocks_)), dim3(256), 0, s,
                       static_cast<std::uint8_t*>(dst) + off, rx_dev_, static_cast<std::uint64_t>(slot_stride_),
                       static_cast<std::uint64_t>(n), 0, ctl_dev_, st_, timeout_ticks());
    check(hipGetLastError(), "finish_copy_kernel");
  }
}

void Channel::host_send(const void* src, std::size_t bytes, std::uint64_t seq) {
  check_healthy();
  if (!quiesce(timeout_ms_)) {
    fail("host_send: quiesce timed out");
    check_healthy();
  }
  if (!streams_.send(src, bytes, seq, timeout_ms_)) {
    fail(streams_.failed() ? streams_.error() : "host_send failed");
    check_healthy();
  }
}

void Channel::host_recv(void* dst, std::size_t bytes, std::uint64_t seq) {
  check_healthy();
  if (!quiesce(timeout_ms_)) {
    fail("host_recv: quiesce timed out");
    check_healthy();
  }
  if (!streams_.recv(dst, bytes, seq, timeout_ms_)) {
    fail(streams_.failed() ? streams_.error() : "host_recv failed");
    check_healthy();
  }
}

// Wait until the progress thread has finished everything the GPU published.
bool Channel::quiesce(int timeout_ms) {
  const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {
    if (__atomic_load_n(&ctl_->abort, __ATOMIC_ACQUIRE)) return false;
    const auto tx = __atomic_load_n(&ctl_->tx_seq, __ATOMIC_ACQUIRE);
    const auto rx = __atomic_load_n(&ctl_->rx_seq, __ATOMIC_ACQUIRE);
    if (tx == rx) return true;
    if (Clock::now() > deadline) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

bool Channel::goodbye(int timeout_ms) {
  stop_progress();
  if (__atomic_load_n(&ctl_->abort, __ATOMIC_ACQUIRE)) return false;
  return streams_.goodbye(timeout_ms);
}

void Channel::close() {
  stop_progress();
  streams_.close();
}

std::string Channel::stats() const {
  const auto& s = streams_.stats();
  return "messages=" + std::to_string(s.messages) + " out=" + std::to_string(s.bytes_out) +
         " in=" + std::to_string(s.bytes_in) + " polls=" + std::to_string(s.polls) +
         " streams=" + std::to_string(streams_.opened_streams()) + " per_stream=" + [&] {
           std::string r;
           for (std::size_t i = 0; i < streams_.opened_streams() && i < 8; ++i)
             r += (i ? "/" : "") + std::to_string(s.stream_bytes[i] >> 20) + "MiB";
           return r;
         }();
}

std::size_t dtype_size(int dtype) {
  switch (dtype) {
    case kBF16:
    case kF16: return 2;
    case kF32: return 4;
    case kI8: return 1;
    default: throw std::invalid_argument("strix_usb4: unsupported dtype");
  }
}

}  // namespace strix_usb4
