// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace pybind11 {
class module_;
}

namespace strix_kernels {

// 16-bit tensors are passed as raw uint16 bit patterns; `bf16` selects bf16 vs f16.
struct W4Gemv {
  const std::uint16_t* x = nullptr;  // [M][K] activations, row stride x_stride (elements)
  std::int64_t x_stride = 0;
  const std::uint8_t* w = nullptr;   // [N][K/2]
  const std::uint16_t* scales = nullptr;  // [N][K/G]
  const std::uint8_t* zeros = nullptr;
  int zmode = 0;
  const std::uint16_t* bias = nullptr;    // [N] or null
  std::uint16_t* out = nullptr;           // [M][N], row stride out_stride
  std::int64_t out_stride = 0;
  int M = 0, N = 0, K = 0, G = 128;
  bool bf16 = false;
  std::int64_t ldw = 0;  // weight row stride in bytes (0 = K/2); padded rows avoid 4 KiB channel aliasing
  bool x_f16 = false;    // when bf16=true: x was pre-converted to f16 (scales/bias/out stay bf16)
  int groups = 1;        // batched independent groups (e.g. DSv4.1 wo_a): x [M][groups][K], w [groups*N][K/2], out [M][groups*N]
};

struct MoeW4 {
  const std::uint16_t* x = nullptr;  // [T][H]
  std::int64_t x_stride = 0;
  const std::int32_t* topk_ids = nullptr;  // [T][top_k]
  const float* topk_w = nullptr;           // [T][top_k]
  const std::int32_t* expert_map = nullptr;  // [E_global] -> local expert or -1, or null
  int T = 0, top_k = 0;
  const std::uint8_t* w13 = nullptr;  // [E][2I][H/2]
  const std::uint16_t* s13 = nullptr; // [E][2I][H/G]
  const std::uint8_t* z13 = nullptr;
  const std::uint8_t* w2 = nullptr;   // [E][H][I/2]
  const std::uint16_t* s2 = nullptr;  // [E][H][I/G]
  const std::uint8_t* z2 = nullptr;
  int zmode = 0;
  std::uint16_t* inter = nullptr;     // workspace [T*top_k][I]
  float* down_part = nullptr;         // optional workspace f32 [T*top_k][H] for T>=2 expert dedup
  std::uint16_t* out = nullptr;       // [T][H]
  std::int64_t out_stride = 0;
  int I = 0, H = 0, G = 128;
  int act = 0;                        // 0 silu, 1 gelu(tanh)
  bool bf16 = false;
  // Optional fused routing (softmax top-k from router logits inside the gate_up kernel). When
  // logits is set, topk_ids / topk_w are ignored and ids_out / w_out receive the routing.
  const void* logits = nullptr;       // [T][E], f32 or the activation dtype
  int logits_f32 = 0, E = 0, renorm = 0;
  std::int32_t* ids_out = nullptr;    // [T][top_k]
  float* w_out = nullptr;             // [T][top_k]
};

struct MoeMx {  // MXFP4 routed experts (DeepSeek-V4.1), see mxfp4.hip
  const std::uint16_t* x = nullptr;  // [T][H] bf16 (x_bf16) or f16
  std::int64_t x_stride = 0;
  bool x_bf16 = true;
  const std::int32_t* topk_ids = nullptr;    // [T][top_k]
  const float* topk_w = nullptr;             // [T][top_k], applied before down (null = 1)
  const std::int32_t* expert_map = nullptr;  // [E_global] -> local expert or -1, or null
  int T = 0, top_k = 0;
  const std::uint8_t* w13 = nullptr;  // [E][2I][H/2] E2M1
  const std::uint8_t* s13 = nullptr;  // [E][2I][H/32] E8M0
  const std::uint8_t* w2 = nullptr;   // [E][H][I/2]
  const std::uint8_t* s2 = nullptr;   // [E][H][I/32]
  void* inter = nullptr;              // workspace f16 [T*top_k][I]
  float* down_part = nullptr;         // optional workspace f32 [T*top_k][H] for T>=2 expert dedup
  void* out = nullptr;                // [T][H]: out_fmt 0 f16, 1 bf16, 2 f32
  std::int64_t out_stride = 0;
  int out_fmt = 1;
  int I = 0, H = 0;
  float limit = 0.f;                  // SwiGLU clamp (DeepSeek swiglu_limit), 0 = none
  float situ_beta = 0.f;              // SiTU-GLU beta (ERNIE-5.5: 4.0; 0 = standard SwiGLU)
  float situ_linear_beta = 0.f;       // SiTU-GLU up soft-clip beta (ERNIE-5.5: 25.0; <=0 = none)
  bool model_bf16 = true;             // round projections/intermediate like the model dtype
  bool non_gated = false;             // true = w1 [E][I][H/2] + clamped squared-ReLU (Mistral 5 NemoChonk)
};

struct MoeNvfp4 {  // NVFP4 (E2M1 + per-16 FP8-E4M3FN + per-expert f32 global scale), see nvfp4.hip
  const std::uint16_t* x = nullptr;  // [T][H] bf16 (x_bf16) or f16
  std::int64_t x_stride = 0;
  bool x_bf16 = true;
  void* xf16_buf = nullptr;          // [T][H] f16 scratch when x_bf16=true
  const std::int32_t* topk_ids = nullptr;    // [T][top_k]
  const float* topk_w = nullptr;             // [T][top_k]
  const std::int32_t* expert_map = nullptr;  // [E_global] -> local expert or -1, or null
  int T = 0, top_k = 0;
  const std::uint8_t* w13 = nullptr;  // [E][2I][H/2] E2M1
  const std::uint8_t* s13 = nullptr;  // [E][2I][H/16] FP8-E4M3FN
  const float* gs13 = nullptr;        // [E] f32 outer scale (or null = 1)
  const std::uint8_t* w2 = nullptr;   // [E][H][I/2] E2M1
  const std::uint8_t* s2 = nullptr;   // [E][H][I/16] FP8-E4M3FN
  const float* gs2 = nullptr;         // [E] f32 outer scale (or null = 1)
  void* inter = nullptr;              // workspace f16 [T*top_k][I]
  float* down_part = nullptr;         // optional workspace f32 [T*top_k][H] for dedup
  void* out = nullptr;                // [T][H]: out_fmt 0 f16, 1 bf16, 2 f32
  std::int64_t out_stride = 0;
  int out_fmt = 1;
  int I = 0, H = 0;
  float gate_cap = 0.f, up_cap = 0.f;  // Inkling 2 tanh softcap (0 = off)
  float swiglu_limit = 0.f;            // hard SwiGLU clamp (GLM-5.3-Flash: 10.0; 0 = off)
  bool interleaved_gu = false;         // true = [2i]=gate, [2i+1]=up (Inkling 2); false = [i]=gate, [i+I]=up
  bool model_bf16 = true;
};
void moe_nvfp4(const MoeNvfp4& a, hipStream_t s);
void nvfp4_dequant(const std::uint8_t* w, const std::uint8_t* s, const float* gs, int rows_per_expert, int N, int K,
                   std::uint16_t* out, bool bf16, hipStream_t stream);

struct MoeBf16 {
  const std::uint16_t* x = nullptr;          // [T][H] bf16 activations
  std::int64_t x_stride = 0;
  const std::int32_t* topk_ids = nullptr;    // [T][top_k]
  const float* topk_w = nullptr;             // [T][top_k]
  const std::int32_t* expert_map = nullptr;  // optional global->local map
  int T = 0, top_k = 0;
  const std::uint16_t* w13 = nullptr;        // [E][2I][H] bf16 (stride w13_ld)
  std::int64_t w13_ld = 0;                   // row stride in bf16 elements (0 = H)
  const std::uint16_t* w2 = nullptr;         // [E][H][I] bf16 (stride w2_ld)
  std::int64_t w2_ld = 0;                    // row stride in bf16 elements (0 = I)
  std::uint16_t* inter = nullptr;            // workspace bf16 [T*top_k][I]
  float* down_part = nullptr;                // optional workspace f32 [T*top_k][H] for dedup (pairs <= 128)
  std::uint16_t* out = nullptr;              // [T][H] bf16 output
  std::int64_t out_stride = 0;
  int I = 0, H = 0;
  float swiglu_limit = 0.f;
  int gu_lpr = 0;                            // optional tuning override (0 = default 16)
  int dn_lpr = 0;                            // optional tuning override (0 = default 8 for I<=256 else 16)
};
void moe_bf16(const MoeBf16& a, hipStream_t s);

struct MxConfig {  // MXFP4 MoE decode launch shape
  int gu_lpr = 16, gu_inf = 4;  // gate_up lanes per row, 16-byte loads in flight per lane
  int dn_lpr = 16, dn_inf = 4;  // down (sweep 2026-11-25: 16/4 + 8 waves = 252/292 us at I=1056/1248, was 276/322)
  int dn_waves = 8;             // waves per down block (0 = one per slot)
};

struct MhcSeam {  // fused DeepSeek-V4.1 mHC seam (hc_mult 4), see mhc.hip
  const std::uint16_t* res = nullptr;      // [T][4][H] bf16 residual streams
  const std::uint16_t* sub = nullptr;      // [T][H] previous sublayer output (null: no post step)
  const float* post_prev = nullptr;        // [T][4]
  const float* comb_prev = nullptr;        // [T][4][4]
  std::uint16_t* res_out = nullptr;        // [T][4][H] post-mixed residual (when sub != null)
  const float* fn = nullptr;               // [24][4H] hc_fn
  const float* pre_mix = nullptr;          // [T][4] carried pre-mix (null: layer input = stream 0)
  std::uint16_t* li_out = nullptr;         // [T][H] layer input (normalised in place when norm_w)
  float* part = nullptr;                   // [C][T][26] workspace
  const float* hc_scale = nullptr;         // [3]
  const float* hc_base = nullptr;          // [24]
  float* post_out = nullptr;               // [T][4]
  float* comb_out = nullptr;               // [T][4][4]
  float* pre_out = nullptr;                // [T][4]
  const std::uint16_t* norm_w = nullptr;   // [H] bf16 RMSNorm weight or null
  float rms_eps = 0.f, pre_eps = 0.f, sk_eps = 0.f, post_mult = 2.f, norm_eps = 1e-6f;
  int sk_iters = 20, T = 0, H = 0, C = 40;
  bool do_mix = true;                      // false: post step only (standalone mhc_post)
  bool immediate = false;                  // true: collapse layer_input with new pre_out (GLM-5.3-Flash)
};

struct W8Gemv {
  const std::uint16_t* x = nullptr;  // [M][K]
  std::int64_t x_stride = 0;
  const std::uint8_t* w = nullptr;   // [N][K] fp8 e4m3fn (fmt 0) or int8 (fmt 1)
  int fmt = 0;
  const float* scale = nullptr;      // smode 0: [1], 1: [N], 2: [ceil(N/bn)][ceil(K/bk)]
  int smode = 0, bn = 128, bk = 128;
  const std::uint16_t* bias = nullptr;
  std::uint16_t* out = nullptr;
  std::int64_t out_stride = 0;
  int M = 0, N = 0, K = 0;
  bool bf16 = false;
  std::int64_t ldw = 0;  // weight row stride in bytes (0 = K); padded rows avoid 2 KiB channel aliasing
  int groups = 1;        // batched independent groups (e.g. DSv4.1 wo_a): x [M][groups][K], w [groups*N][K], out [M][groups*N]
};

struct W8AffineGemv {
  const std::uint16_t* x = nullptr;       // [M][K] bf16/f16 activations
  std::int64_t x_stride = 0;
  const std::uint8_t* w = nullptr;        // [N][ldw] uint8 codes 0..255
  const std::uint16_t* scales = nullptr;  // [N][K/G] bf16/f16 per-group scales
  const std::uint16_t* qbiases = nullptr; // [N][K/G] bf16/f16 per-group affine biases (w = q * scale + qbias)
  const std::uint16_t* bias = nullptr;    // optional linear bias [N]
  std::uint16_t* out = nullptr;           // [M][N] bf16/f16 output
  std::int64_t out_stride = 0;
  int M = 0, N = 0, K = 0, G = 64;
  bool bf16 = true;
  std::int64_t ldw = 0;  // weight row stride in bytes (0 = K)
};

void w8_affine_gemv(const W8AffineGemv& a, hipStream_t stream);
void w8_affine_dequant(const std::uint8_t* w, const std::uint16_t* scales, const std::uint16_t* qbiases,
                       std::uint16_t* out, int N, int K, int G, bool bf16, hipStream_t stream, std::int64_t ldw = 0);

struct W6AffineGemv {
  const std::uint16_t* x = nullptr;       // [M][K] bf16/f16 activations
  std::int64_t x_stride = 0;
  const std::uint8_t* w = nullptr;        // [N][ldw] MLX 6-bit packed bitstream (12 B per 16 weights)
  const std::uint16_t* scales = nullptr;  // [N][K/G] bf16/f16 per-group scales
  const std::uint16_t* qbiases = nullptr; // [N][K/G] bf16/f16 per-group affine biases (w = q * scale + qbias)
  const std::uint16_t* bias = nullptr;    // optional linear bias [N]
  std::uint16_t* out = nullptr;           // [M][N] bf16/f16 output
  std::int64_t out_stride = 0;
  int M = 0, N = 0, K = 0, G = 64;
  bool bf16 = true;
  std::int64_t ldw = 0;  // weight row stride in bytes (0 = K * 3 / 4)
  float* x_gsum = nullptr;  // optional [M][K/G] f32 scratch for precomputed group sums (M >= 2)
};

void w6_affine_gemv(const W6AffineGemv& a, hipStream_t stream);
void w6_affine_dequant(const std::uint8_t* w, const std::uint16_t* scales, const std::uint16_t* qbiases,
                       std::uint16_t* out, int N, int K, int G, bool bf16, hipStream_t stream, std::int64_t ldw = 0);

struct MoeW8 {
  const std::uint16_t* x = nullptr;  // [T][H]
  std::int64_t x_stride = 0;
  const std::int32_t* topk_ids = nullptr;
  const float* topk_w = nullptr;
  const std::int32_t* expert_map = nullptr;
  int T = 0, top_k = 0;
  const std::uint8_t* w13 = nullptr;  // [E][2I][H] e4m3fn
  const float* s13 = nullptr;         // [E][ceil(2I/bn)][ceil(H/bk)]
  const std::uint8_t* w2 = nullptr;   // [E][H][I]
  const float* s2 = nullptr;          // [E][ceil(H/bn)][ceil(I/bk)]
  int bn = 128, bk = 128;
  std::uint16_t* inter = nullptr;     // [T*top_k][I]
  std::uint16_t* out = nullptr;
  std::int64_t out_stride = 0;
  int I = 0, H = 0;
  bool bf16 = false;
  float swiglu_limit = 0.f;
  float* down_part = nullptr;         // optional [T*top_k][H] f32 scratch for dedup (2 <= T <= 8, pairs <= 64)
};

void moe_fp8(const MoeW8& a, hipStream_t s);

// Grouped MoE GEMM (prefill): see moe_wmma.hip.
struct MoeWmma {
  const std::uint16_t* A = nullptr;
  std::int64_t a_stride = 0;
  const std::int32_t* sorted_ids = nullptr;
  const std::int32_t* expert_ids = nullptr;
  const std::int32_t* ntp = nullptr;   // device scalar: rows after padding
  int em_blocks = 0;                    // sorted_ids.numel() / 64 (grid size)
  int num_valid = 0, a_div = 1;
  const std::uint8_t* W = nullptr;
  const void* scales = nullptr;
  const std::uint8_t* zeros = nullptr;
  int bfmt = 0, zmode = 0, G = 128, bn = 128, bk = 128;
  const float* topk_w = nullptr;
  std::uint16_t* C = nullptr;
  std::int64_t c_stride = 0;
  int N = 0, K = 0;
  bool bf16 = false;
  int cfg = 0;                          // tile configuration (see moe_wmma.hip)
  const std::uint8_t* W_hi = nullptr;   // bfmt 3/4 (NK3) high bit plane
  const void* bias = nullptr;           // bfmt 4: per-group float bias, [E][N][K/G] (activation dtype)
  std::int64_t w_stride = 0;            // bfmt 8 (raw bf16/f16): row stride in 16-bit elements (0 = K)
};
void moe_wmma(const MoeWmma& m, hipStream_t s);
int moe_wmma_bm(int cfg);
void moe_align_split(const std::int32_t* ids, int nv, int E, const std::int32_t* expert_map, std::int32_t* s_full,
                     std::int32_t* e_full, std::int32_t* ntp_full, std::int32_t* s_tail, std::int32_t* e_tail,
                     std::int32_t* ntp_tail, int cap_tail_rows, int cap_full_rows, hipStream_t s);
void w4_gemv(const W4Gemv& a, hipStream_t s);
void w8_gemv(const W8Gemv& a, hipStream_t s);
// llama.cpp i-quant weights (iq.hip): GGUF type ids
constexpr int kIqIQ2XXS = 16, kIqIQ2XS = 17, kIqIQ1M = 29;
void iq_dequant(int type, const std::uint8_t* src, std::int64_t row_bytes, int rows, int K, std::uint16_t* out,
                hipStream_t s);
void iq_gemv_q8(int type, const std::uint16_t* x, std::int64_t x_stride, const std::uint8_t* w, std::int64_t row_bytes,
                std::uint16_t* out, std::int64_t out_stride, int M, int N, int K, void* ws, hipStream_t s);
void iq_moe_q8(int tg, int td, const std::uint16_t* x, std::int64_t x_stride, int T, int H, const std::int32_t* ids,
               const float* tw, int top_k, const std::uint8_t* gate, const std::uint8_t* up, std::int64_t gu_row_bytes,
               const std::uint8_t* down, std::int64_t dn_row_bytes, int I, float limit, std::uint16_t* out,
               std::int64_t out_stride, void* ws, hipStream_t s);
void iq_gemv(int type, const std::uint16_t* x, std::int64_t x_stride, const std::uint8_t* w, std::int64_t row_bytes,
             std::uint16_t* out, std::int64_t out_stride, int M, int N, int K, hipStream_t s);
void w8_dequant(const std::uint8_t* w, int fmt, const float* scale, int smode, int bn, int bk, std::uint16_t* out,
                int N, int K, bool bf16, hipStream_t s, std::int64_t ldw = 0);
void moe_w4(const MoeW4& a, hipStream_t s);
void moe_mxfp4(const MoeMx& a, hipStream_t s);
void swiglu_clamp(const std::uint16_t* c1, std::uint16_t* inter, std::int64_t rows, int I, float limit, hipStream_t s);
void clamped_relu2(const std::uint16_t* c1, std::uint16_t* inter, std::int64_t rows, int I, float limit, hipStream_t s);
void moe_combine_bf16(const std::uint16_t* c3, std::uint16_t* out, int T, int top_k, int H, hipStream_t s);
void mhc_seam(const MhcSeam& a, hipStream_t s);
void indexer_logits(const std::uint8_t* q, const std::uint8_t* cache, const float* w, const std::int32_t* ctx,
                    bool ctx_per_row, const std::int32_t* block_tables, int bt_stride, int B, int next_n, int H, int D,
                    int block_size, std::int64_t block_bytes, int max_len, bool shuffled, float* logits,
                    hipStream_t s);
void gemv_skinny(const void* x, std::int64_t x_stride, bool x_bf16, const void* w, bool w_bf16, int M, int N, int K,
                 int splits, float* partial, void* out, std::int64_t out_stride, bool out_bf16, hipStream_t s,
                 std::int64_t ldw = 0);
void mx_set_config(const MxConfig& c);
void mx_dequant(const std::uint8_t* w, const std::uint8_t* sc, std::int64_t N, int K, std::uint16_t* out, bool bf16,
                hipStream_t s);
void w4_dequant(const std::uint8_t* w, const std::uint16_t* scales, const std::uint8_t* zeros, int zmode,
                std::uint16_t* out, int N, int K, int G, bool bf16, hipStream_t s, std::int64_t ldw = 0);

void w4_tune(int variant, const std::uint16_t* x, const std::uint8_t* w, const std::uint16_t* scales,
             const std::uint8_t* zeros, std::uint16_t* out, int N, int K, int G, hipStream_t s);
void read_bw(const std::uint8_t* p, std::uint64_t bytes, std::uint32_t* sink, int blocks, bool nt, hipStream_t s);

struct AttnPrefill {
  const std::uint16_t* q = nullptr;
  std::int64_t q_tok = 0, q_head = 0;
  const std::uint16_t* kc = nullptr;
  const std::uint16_t* vc = nullptr;
  std::int64_t kc_block = 0, kc_head = 0, vc_block = 0, vc_head = 0;
  std::int64_t kc_tok = 0, vc_tok = 0;  // layout 1 only: stride between the tokens of a block
  int layout = 0;  // 0: ROCM_ATTN (K [blk][H][HD/8][16][8], V [blk][H][HD][16]); 1: token-major [blk][16][H][HD]
  const std::int32_t* block_table = nullptr;
  int bt_stride = 0;
  const std::int32_t* q_start = nullptr;
  const std::int32_t* seq_lens = nullptr;
  std::uint16_t* o = nullptr;
  std::int64_t o_tok = 0, o_head = 0;
  int hq = 0, hkv = 0, head_dim = 128, block_size = 16, num_seqs = 0, max_query_len = 0;
  float sm_scale = 1.f;
  bool bf16 = false;
};
void attn_prefill(const AttnPrefill& p, hipStream_t s);

struct SparseMla {
  const std::uint16_t* q = nullptr;
  std::int64_t q_tok = 0, q_head = 0;
  const std::uint16_t* kv = nullptr;
  std::int64_t kv_stride = 0;
  int num_kv = 0;
  const std::int32_t* indices = nullptr;
  const std::int32_t* indptr = nullptr;
  const float* sinks = nullptr;
  float scale = 1.f;
  int T = 0, H = 0, num_splits = 1, rope_dim = 64;
  std::uint16_t* out = nullptr;
  std::int64_t o_tok = 0, o_head = 0;
  float* lse = nullptr;
  std::int64_t lse_tok = 0;
  float* part_o = nullptr;
  float* part_m = nullptr;
  float* part_l = nullptr;
};
void sparse_mla_bf16(const SparseMla& p, hipStream_t s);

// Top-k sparse MQA (HEAD_DIM=256, BF16 Q and [K(256)|V(256)] KV workspace) with gfx1151 WMMA (sparse_mla.hip).
struct SparseMqa {
  const std::uint16_t* q = nullptr;
  std::int64_t q_tok = 0, q_head = 0;
  const std::uint16_t* kv = nullptr;
  std::int64_t kv_stride = 0;
  int num_kv = 0;
  const std::int32_t* indices = nullptr;
  std::int64_t idx_tok = 0;
  const std::int32_t* topk_length = nullptr;
  int index_topk = 0;
  float scale = 1.f;
  int T = 0, H = 0;
  std::uint16_t* out = nullptr;
  std::int64_t o_tok = 0, o_head = 0;
  float* max_logits = nullptr;
  float* lse = nullptr;
  std::int64_t lse_tok = 0;
};
void sparse_mqa_bf16(const SparseMqa& p, hipStream_t s);

// Paged sparse GQA (HEAD_DIM=256, GROUP_SIZE<=16, BF16 Q/K/V) with gfx1151 WMMA (qsa_gqa.hip).
struct QsaSparseGqa {
  const std::uint16_t* q = nullptr;
  std::int64_t q_row = 0, q_head = 0;
  const std::uint16_t* kc = nullptr;
  std::int64_t k_block = 0, k_tok = 0, k_head = 0;
  const std::uint16_t* vc = nullptr;
  std::int64_t v_block = 0, v_tok = 0, v_head = 0;
  const std::int32_t* indices = nullptr;
  std::int64_t idx_row = 0;
  const std::int32_t* block_table = nullptr;
  std::int64_t bt_req = 0;
  const std::int32_t* token_to_req = nullptr;
  int T = 0, num_kv_heads = 0, group_size = 0;
  int num_blocks = 0, page_size = 0, page_table_width = 0, num_reqs = 0, topk = 0;
  int num_splits = 1;
  float scale = 0.0625f;
  std::uint16_t* out = nullptr;
  std::int64_t o_row = 0, o_head = 0;
  float* part_o = nullptr;
  float* part_m = nullptr;
  float* part_l = nullptr;
};
void qsa_sparse_gqa_bf16(const QsaSparseGqa& p, hipStream_t s);

// 3-bit (NK3 layout, see w3.hip) single-token GEMV and MoE decode.
struct W3Gemv {
  const std::uint16_t* x = nullptr;
  const std::uint8_t* lo = nullptr;   // [N][K/4]
  const std::uint8_t* hi = nullptr;   // [N][K/8]
  const std::uint16_t* s = nullptr;   // [N][K/G]
  const std::uint8_t* z = nullptr;    // [N][K/G]
  std::uint16_t* out = nullptr;
  int N = 0, K = 0, G = 128;
  bool bf16 = false;
};
void w3_gemv(const W3Gemv& a, hipStream_t s);

struct MoeW3 {
  const std::uint16_t* x = nullptr;
  std::int64_t x_stride = 0;
  const std::int32_t* topk_ids = nullptr;
  const float* topk_w = nullptr;
  const std::int32_t* expert_map = nullptr;
  int T = 0, top_k = 0;
  const std::uint8_t* lo13 = nullptr;   // [E][2I][H/4]
  const std::uint8_t* hi13 = nullptr;   // [E][2I][H/8]
  const std::uint16_t* s13 = nullptr;   // [E][2I][H/G]
  const std::uint8_t* z13 = nullptr;    // [E][2I][H/G]
  const std::uint8_t* lo2 = nullptr;    // [E][H][I/4]
  const std::uint8_t* hi2 = nullptr;    // [E][H][I/8]
  const std::uint16_t* s2 = nullptr;    // [E][H][I/G]
  const std::uint8_t* z2 = nullptr;     // [E][H][I/G]
  std::uint16_t* inter = nullptr;       // [T*top_k][I]
  std::uint16_t* out = nullptr;
  std::int64_t out_stride = 0;
  int I = 0, H = 0, G = 128;
  bool bf16 = false;
  // MLX-style float bias per group (w = s*q + b) instead of the u8 zero points (z13/z2 unused)
  const std::uint16_t* b13 = nullptr;   // [E][2I][H/G]
  const std::uint16_t* b2 = nullptr;    // [E][H][I/G]
};
void moe_w3(const MoeW3& a, hipStream_t s);

// Rotated W4A4 (IU4 x IU4 WMMA) MXFP4 MoE prefill (derived from Strix Engine / Kirei, Apache-2.0).
struct MoeW4A4 {
  const std::uint8_t* a_codes = nullptr;  // [rows][K_pad/2] signed int4 codes
  const std::uint32_t* a_u = nullptr;     // [rows][K_pad/128] packed 4 x u8 group scales
  const float* a_base = nullptr;          // [rows] f32 row base scale
  const std::int32_t* sorted_ids = nullptr;
  const std::int32_t* expert_ids = nullptr;
  const std::int32_t* ntp = nullptr;
  int em_blocks = 0, num_valid = 0, a_div = 1;
  const std::uint8_t* w_codes = nullptr;  // [E][K_pad/16][N/16][16][8] pre-encoded rotated int4 codes
  const float* w_steps = nullptr;         // [E][K_pad/128][N/16][2][8] pre-encoded block steps
  const float* topk_w = nullptr;          // [num_valid] or null
  std::uint16_t* C = nullptr;             // [num_valid][N] BF16
  std::int64_t c_stride = 0;
  int N = 0, K = 0, bm = 64;
};
void moe_w4a4_encode_mxfp4(const std::uint8_t* W, const std::uint8_t* S,
                           std::uint8_t* w_codes, float* w_steps,
                           int E, int N, int K_real, hipStream_t s);
void moe_w4a4_quantise_bf16(const std::uint16_t* x, std::int64_t x_stride,
                            std::uint8_t* codes, std::uint32_t* u_out, float* base_out,
                            int rows, int K_real, hipStream_t s);
void moe_w4a4_mxfp4(const MoeW4A4& m, hipStream_t s);

// Single-pass RDNA 3.5 WMMA dense W8A16 (INT8 per-channel) and W4A16 (INT4 g128) for M = 1..32.
void w8_i8_wmma_bf16(const std::uint16_t* x, std::int64_t x_stride, const std::uint8_t* w, std::int64_t ldw,
                     const float* scale, const std::uint16_t* bias, std::uint16_t* out, std::int64_t out_stride,
                     int M, int N, int K, int cfg, hipStream_t s);
void w4_g128_wmma_bf16(const std::uint16_t* x, std::int64_t x_stride, float* x_gsum,
                       const std::uint8_t* w, std::int64_t ldw, const std::uint16_t* scales,
                       const std::uint8_t* zeros, int zmode, const std::uint16_t* bias,
                       std::uint16_t* out, std::int64_t out_stride, int M, int N, int K,
                       int cfg, hipStream_t s);

void bind(pybind11::module_& m);

}  // namespace strix_kernels
