// SPDX-License-Identifier: Apache-2.0
#include <pybind11/pybind11.h>

#include "kernels.hpp"

namespace py = pybind11;

namespace strix_kernels {
namespace {
template <typename T>
T* P(std::uintptr_t p) { return reinterpret_cast<T*>(p); }
inline hipStream_t S(std::uintptr_t s) { return reinterpret_cast<hipStream_t>(s); }
}  // namespace

void bind(py::module_& m) {
  m.def(
      "w4_gemv",
      [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t w, std::uintptr_t scales, std::uintptr_t zeros,
         int zmode, std::uintptr_t bias, std::uintptr_t out, std::int64_t out_stride, int M, int N, int K, int G,
         bool bf16, std::uintptr_t stream, std::int64_t ldw, bool x_f16, int groups) {
        W4Gemv a;
        a.x = P<const std::uint16_t>(x);
        a.x_stride = x_stride;
        a.w = P<const std::uint8_t>(w);
        a.scales = P<const std::uint16_t>(scales);
        a.zeros = P<const std::uint8_t>(zeros);
        a.zmode = zmode;
        a.bias = P<const std::uint16_t>(bias);
        a.out = P<std::uint16_t>(out);
        a.out_stride = out_stride;
        a.M = M;
        a.N = N;
        a.K = K;
        a.G = G;
        a.bf16 = bf16;
        a.ldw = ldw;
        a.x_f16 = x_f16;
        a.groups = groups;
        w4_gemv(a, S(stream));
      },
      "W4A16 GEMV for small M (decode).", pybind11::arg("x"), pybind11::arg("x_stride"), pybind11::arg("w"),
      pybind11::arg("scales"), pybind11::arg("zeros"), pybind11::arg("zmode"), pybind11::arg("bias"),
      pybind11::arg("out"), pybind11::arg("out_stride"), pybind11::arg("M"), pybind11::arg("N"),
      pybind11::arg("K"), pybind11::arg("G"), pybind11::arg("bf16"), pybind11::arg("stream"),
      pybind11::arg("ldw") = 0, pybind11::arg("x_f16") = false, pybind11::arg("groups") = 1);
  m.def(
      "moe_w4",
      [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t topk_ids, std::uintptr_t topk_w,
         std::uintptr_t expert_map, int T, int top_k, std::uintptr_t w13, std::uintptr_t s13, std::uintptr_t z13,
         std::uintptr_t w2, std::uintptr_t s2, std::uintptr_t z2, int zmode, std::uintptr_t inter, std::uintptr_t out,
         std::int64_t out_stride, int I, int H, int G, int act, bool bf16, std::uintptr_t stream, std::uintptr_t logits,
         int logits_f32, int E, int renorm, std::uintptr_t ids_out, std::uintptr_t w_out, std::uintptr_t down_part) {
        MoeW4 a;
        a.x = P<const std::uint16_t>(x);
        a.x_stride = x_stride;
        a.topk_ids = P<const std::int32_t>(topk_ids);
        a.topk_w = P<const float>(topk_w);
        a.expert_map = P<const std::int32_t>(expert_map);
        a.T = T;
        a.top_k = top_k;
        a.w13 = P<const std::uint8_t>(w13);
        a.s13 = P<const std::uint16_t>(s13);
        a.z13 = P<const std::uint8_t>(z13);
        a.w2 = P<const std::uint8_t>(w2);
        a.s2 = P<const std::uint16_t>(s2);
        a.z2 = P<const std::uint8_t>(z2);
        a.zmode = zmode;
        a.inter = P<std::uint16_t>(inter);
        a.down_part = P<float>(down_part);
        a.out = P<std::uint16_t>(out);
        a.out_stride = out_stride;
        a.I = I;
        a.H = H;
        a.G = G;
        a.act = act;
        a.bf16 = bf16;
        a.logits = reinterpret_cast<const void*>(logits);
        a.logits_f32 = logits_f32;
        a.E = E;
        a.renorm = renorm;
        a.ids_out = P<std::int32_t>(ids_out);
        a.w_out = P<float>(w_out);
        moe_w4(a, S(stream));
      },
      "W4A16 fused MoE decode (gate_up+act, down+weighted combine); optional fused softmax top-k routing.",
      pybind11::arg("x"), pybind11::arg("x_stride"), pybind11::arg("topk_ids"), pybind11::arg("topk_w"),
      pybind11::arg("expert_map"), pybind11::arg("T"), pybind11::arg("top_k"), pybind11::arg("w13"),
      pybind11::arg("s13"), pybind11::arg("z13"), pybind11::arg("w2"), pybind11::arg("s2"), pybind11::arg("z2"),
      pybind11::arg("zmode"), pybind11::arg("inter"), pybind11::arg("out"), pybind11::arg("out_stride"),
      pybind11::arg("I"), pybind11::arg("H"), pybind11::arg("G"), pybind11::arg("act"), pybind11::arg("bf16"),
      pybind11::arg("stream"), pybind11::arg("logits") = 0, pybind11::arg("logits_f32") = 0, pybind11::arg("E") = 0,
      pybind11::arg("renorm") = 0, pybind11::arg("ids_out") = 0, pybind11::arg("w_out") = 0,
      pybind11::arg("down_part") = 0);
  m.def(
      "w4_dequant",
      [](std::uintptr_t w, std::uintptr_t scales, std::uintptr_t zeros, int zmode, std::uintptr_t out, int N, int K,
         int G, bool bf16, std::uintptr_t stream, std::int64_t ldw) {
        w4_dequant(P<const std::uint8_t>(w), P<const std::uint16_t>(scales), P<const std::uint8_t>(zeros), zmode,
                   P<std::uint16_t>(out), N, K, G, bf16, S(stream), ldw);
      },
      "Dequantise NK4 weights to a dense [N][K] matrix.", pybind11::arg("w"), pybind11::arg("scales"),
      pybind11::arg("zeros"), pybind11::arg("zmode"), pybind11::arg("out"), pybind11::arg("N"),
      pybind11::arg("K"), pybind11::arg("G"), pybind11::arg("bf16"), pybind11::arg("stream"),
      pybind11::arg("ldw") = 0);
  m.def(
      "w8_gemv",
      [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t w, int fmt, std::uintptr_t scale, int smode, int bn,
         int bk, std::uintptr_t bias, std::uintptr_t out, std::int64_t out_stride, int M, int N, int K, bool bf16,
         std::uintptr_t stream, std::int64_t ldw, int groups) {
        W8Gemv a;
        a.ldw = ldw;
        a.x = P<const std::uint16_t>(x);
        a.x_stride = x_stride;
        a.w = P<const std::uint8_t>(w);
        a.fmt = fmt;
        a.scale = P<const float>(scale);
        a.smode = smode;
        a.bn = bn;
        a.bk = bk;
        a.bias = P<const std::uint16_t>(bias);
        a.out = P<std::uint16_t>(out);
        a.out_stride = out_stride;
        a.M = M;
        a.N = N;
        a.K = K;
        a.bf16 = bf16;
        a.groups = groups;
        w8_gemv(a, S(stream));
      },
      "FP8/INT8 weight GEMV for small M (decode).", pybind11::arg("x"), pybind11::arg("x_stride"), pybind11::arg("w"),
      pybind11::arg("fmt"), pybind11::arg("scale"), pybind11::arg("smode"), pybind11::arg("bn"), pybind11::arg("bk"),
      pybind11::arg("bias"), pybind11::arg("out"), pybind11::arg("out_stride"), pybind11::arg("M"), pybind11::arg("N"),
      pybind11::arg("K"), pybind11::arg("bf16"), pybind11::arg("stream"), pybind11::arg("ldw") = 0,
      pybind11::arg("groups") = 1);
  m.def(
      "w8_affine_gemv",
      [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t w, std::uintptr_t scales, std::uintptr_t qbiases,
         std::uintptr_t bias, std::uintptr_t out, std::int64_t out_stride, int M, int N, int K, int G, bool bf16,
         std::uintptr_t stream, std::int64_t ldw) {
        W8AffineGemv a;
        a.x = P<const std::uint16_t>(x);
        a.x_stride = x_stride;
        a.w = P<const std::uint8_t>(w);
        a.scales = P<const std::uint16_t>(scales);
        a.qbiases = P<const std::uint16_t>(qbiases);
        a.bias = P<const std::uint16_t>(bias);
        a.out = P<std::uint16_t>(out);
        a.out_stride = out_stride;
        a.M = M;
        a.N = N;
        a.K = K;
        a.G = G;
        a.bf16 = bf16;
        a.ldw = ldw;
        w8_affine_gemv(a, S(stream));
      },
      "MLX 8-bit affine (q * scale + bias) GEMV for small M (decode).", pybind11::arg("x"), pybind11::arg("x_stride"),
      pybind11::arg("w"), pybind11::arg("scales"), pybind11::arg("qbiases"), pybind11::arg("bias"),
      pybind11::arg("out"), pybind11::arg("out_stride"), pybind11::arg("M"), pybind11::arg("N"), pybind11::arg("K"),
      pybind11::arg("G"), pybind11::arg("bf16"), pybind11::arg("stream"), pybind11::arg("ldw") = 0);
  m.def(
      "w8_affine_dequant",
      [](std::uintptr_t w, std::uintptr_t scales, std::uintptr_t qbiases, std::uintptr_t out, int N, int K, int G,
         bool bf16, std::uintptr_t stream, std::int64_t ldw) {
        w8_affine_dequant(P<const std::uint8_t>(w), P<const std::uint16_t>(scales), P<const std::uint16_t>(qbiases),
                          P<std::uint16_t>(out), N, K, G, bf16, S(stream), ldw);
      },
      "Dequantise MLX 8-bit affine weights to dense [N][K].", pybind11::arg("w"), pybind11::arg("scales"),
      pybind11::arg("qbiases"), pybind11::arg("out"), pybind11::arg("N"), pybind11::arg("K"), pybind11::arg("G"),
      pybind11::arg("bf16"), pybind11::arg("stream"), pybind11::arg("ldw") = 0);
  m.def(
      "w6_affine_gemv",
      [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t w, std::uintptr_t scales, std::uintptr_t qbiases,
         std::uintptr_t bias, std::uintptr_t out, std::int64_t out_stride, int M, int N, int K, int G, bool bf16,
         std::uintptr_t stream, std::int64_t ldw, std::uintptr_t x_gsum) {
        W6AffineGemv a;
        a.x = P<const std::uint16_t>(x);
        a.x_stride = x_stride;
        a.w = P<const std::uint8_t>(w);
        a.scales = P<const std::uint16_t>(scales);
        a.qbiases = P<const std::uint16_t>(qbiases);
        a.bias = P<const std::uint16_t>(bias);
        a.out = P<std::uint16_t>(out);
        a.out_stride = out_stride;
        a.M = M;
        a.N = N;
        a.K = K;
        a.G = G;
        a.bf16 = bf16;
        a.ldw = ldw;
        a.x_gsum = P<float>(x_gsum);
        w6_affine_gemv(a, S(stream));
      },
      "MLX 6-bit affine (q * scale + bias) GEMV for small M (decode).", pybind11::arg("x"), pybind11::arg("x_stride"),
      pybind11::arg("w"), pybind11::arg("scales"), pybind11::arg("qbiases"), pybind11::arg("bias"),
      pybind11::arg("out"), pybind11::arg("out_stride"), pybind11::arg("M"), pybind11::arg("N"), pybind11::arg("K"),
      pybind11::arg("G"), pybind11::arg("bf16"), pybind11::arg("stream"), pybind11::arg("ldw") = 0,
      pybind11::arg("x_gsum") = 0);
  m.def(
      "w6_affine_dequant",
      [](std::uintptr_t w, std::uintptr_t scales, std::uintptr_t qbiases, std::uintptr_t out, int N, int K, int G,
         bool bf16, std::uintptr_t stream, std::int64_t ldw) {
        w6_affine_dequant(P<const std::uint8_t>(w), P<const std::uint16_t>(scales), P<const std::uint16_t>(qbiases),
                          P<std::uint16_t>(out), N, K, G, bf16, S(stream), ldw);
      },
      "Dequantise MLX 6-bit affine weights to dense [N][K].", pybind11::arg("w"), pybind11::arg("scales"),
      pybind11::arg("qbiases"), pybind11::arg("out"), pybind11::arg("N"), pybind11::arg("K"), pybind11::arg("G"),
      pybind11::arg("bf16"), pybind11::arg("stream"), pybind11::arg("ldw") = 0);
  m.def(
      "moe_nvfp4",
      [](std::uintptr_t x, std::int64_t x_stride, bool x_bf16, std::uintptr_t xf16_buf, std::uintptr_t topk_ids,
         std::uintptr_t topk_w, std::uintptr_t expert_map, int T, int top_k, std::uintptr_t w13, std::uintptr_t s13,
         std::uintptr_t gs13, std::uintptr_t w2, std::uintptr_t s2, std::uintptr_t gs2, std::uintptr_t inter,
         std::uintptr_t down_part, std::uintptr_t out, std::int64_t out_stride, int out_fmt, int I, int H,
         float gate_cap, float up_cap, bool interleaved_gu, bool model_bf16, std::uintptr_t stream,
         float swiglu_limit) {
        MoeNvfp4 a;
        a.x = P<const std::uint16_t>(x);
        a.x_stride = x_stride;
        a.x_bf16 = x_bf16;
        a.xf16_buf = P<void>(xf16_buf);
        a.topk_ids = P<const std::int32_t>(topk_ids);
        a.topk_w = P<const float>(topk_w);
        a.expert_map = P<const std::int32_t>(expert_map);
        a.T = T;
        a.top_k = top_k;
        a.w13 = P<const std::uint8_t>(w13);
        a.s13 = P<const std::uint8_t>(s13);
        a.gs13 = P<const float>(gs13);
        a.w2 = P<const std::uint8_t>(w2);
        a.s2 = P<const std::uint8_t>(s2);
        a.gs2 = P<const float>(gs2);
        a.inter = P<void>(inter);
        a.down_part = P<float>(down_part);
        a.out = P<void>(out);
        a.out_stride = out_stride;
        a.out_fmt = out_fmt;
        a.I = I;
        a.H = H;
        a.gate_cap = gate_cap;
        a.up_cap = up_cap;
        a.swiglu_limit = swiglu_limit;
        a.interleaved_gu = interleaved_gu;
        a.model_bf16 = model_bf16;
        moe_nvfp4(a, S(stream));
      },
      "NVFP4 (E2M1 + per-16 FP8-E4M3 + per-expert f32 scale) MoE decode for gfx1151.",
      pybind11::arg("x"), pybind11::arg("x_stride"), pybind11::arg("x_bf16"), pybind11::arg("xf16_buf"),
      pybind11::arg("topk_ids"), pybind11::arg("topk_w"), pybind11::arg("expert_map"), pybind11::arg("T"),
      pybind11::arg("top_k"), pybind11::arg("w13"), pybind11::arg("s13"), pybind11::arg("gs13"), pybind11::arg("w2"),
      pybind11::arg("s2"), pybind11::arg("gs2"), pybind11::arg("inter"), pybind11::arg("down_part"),
      pybind11::arg("out"), pybind11::arg("out_stride"), pybind11::arg("out_fmt"), pybind11::arg("I"),
      pybind11::arg("H"), pybind11::arg("gate_cap"), pybind11::arg("up_cap"), pybind11::arg("interleaved_gu"),
      pybind11::arg("model_bf16"), pybind11::arg("stream"), pybind11::arg("swiglu_limit") = 0.f);
  m.def(
      "nvfp4_dequant",
      [](std::uintptr_t w, std::uintptr_t s, std::uintptr_t gs, int rows_per_expert, int N, int K,
         std::uintptr_t out, bool bf16, std::uintptr_t stream) {
        nvfp4_dequant(P<const std::uint8_t>(w), P<const std::uint8_t>(s), P<const float>(gs), rows_per_expert, N, K,
                      P<std::uint16_t>(out), bf16, S(stream));
      },
      "Dequantise NVFP4 weights [N][K/2] -> bf16/f16 [N][K].");
  m.def(
      "moe_bf16",
      [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t topk_ids, std::uintptr_t topk_w,
         std::uintptr_t expert_map, int T, int top_k, std::uintptr_t w13, std::int64_t w13_ld, std::uintptr_t w2,
         std::int64_t w2_ld, std::uintptr_t inter, std::uintptr_t down_part, std::uintptr_t out,
         std::int64_t out_stride, int I, int H, std::uintptr_t stream, float swiglu_limit, int gu_lpr, int dn_lpr) {
        MoeBf16 a;
        a.x = P<const std::uint16_t>(x);
        a.x_stride = x_stride;
        a.topk_ids = P<const std::int32_t>(topk_ids);
        a.topk_w = P<const float>(topk_w);
        a.expert_map = P<const std::int32_t>(expert_map);
        a.T = T;
        a.top_k = top_k;
        a.w13 = P<const std::uint16_t>(w13);
        a.w13_ld = w13_ld;
        a.w2 = P<const std::uint16_t>(w2);
        a.w2_ld = w2_ld;
        a.inter = P<std::uint16_t>(inter);
        a.down_part = P<float>(down_part);
        a.out = P<std::uint16_t>(out);
        a.out_stride = out_stride;
        a.I = I;
        a.H = H;
        a.swiglu_limit = swiglu_limit;
        a.gu_lpr = gu_lpr;
        a.dn_lpr = dn_lpr;
        moe_bf16(a, S(stream));
      },
      "Native lossless BF16 MoE decode & 64/128-pair dedup verify for gfx1151.",
      pybind11::arg("x"), pybind11::arg("x_stride"), pybind11::arg("topk_ids"), pybind11::arg("topk_w"),
      pybind11::arg("expert_map"), pybind11::arg("T"), pybind11::arg("top_k"), pybind11::arg("w13"),
      pybind11::arg("w13_ld"), pybind11::arg("w2"), pybind11::arg("w2_ld"), pybind11::arg("inter"),
      pybind11::arg("down_part"), pybind11::arg("out"), pybind11::arg("out_stride"), pybind11::arg("I"),
      pybind11::arg("H"), pybind11::arg("stream"), pybind11::arg("swiglu_limit") = 0.f, pybind11::arg("gu_lpr") = 0,
      pybind11::arg("dn_lpr") = 0);
  m.def("iq_dequant", [](int type, std::uintptr_t src, std::int64_t row_bytes, int rows, int K, std::uintptr_t out,
                         std::uintptr_t stream) {
    iq_dequant(type, P<const std::uint8_t>(src), row_bytes, rows, K, P<std::uint16_t>(out), S(stream));
  }, "llama.cpp i-quant (IQ1_M=29, IQ2_XXS=16, IQ2_XS=17) rows -> bf16.");
  m.def("iq_gemv", [](int type, std::uintptr_t x, std::int64_t x_stride, std::uintptr_t w, std::int64_t row_bytes,
                      std::uintptr_t out, std::int64_t out_stride, int M, int N, int K, std::uintptr_t stream) {
    iq_gemv(type, P<const std::uint16_t>(x), x_stride, P<const std::uint8_t>(w), row_bytes, P<std::uint16_t>(out),
            out_stride, M, N, K, S(stream));
  }, "i-quant weight GEMV for M <= 8 rows (bf16 activations/output).");
  m.def("iq_gemv_q8", [](int type, std::uintptr_t x, std::int64_t x_stride, std::uintptr_t w, std::int64_t row_bytes,
                         std::uintptr_t out, std::int64_t out_stride, int M, int N, int K, std::uintptr_t ws,
                         std::uintptr_t stream) {
    iq_gemv_q8(type, P<const std::uint16_t>(x), x_stride, P<const std::uint8_t>(w), row_bytes, P<std::uint16_t>(out),
               out_stride, M, N, K, reinterpret_cast<void*>(ws), S(stream));
  }, "i-quant GEMV with int8 activations (v_dot4); ws = M*K*(1 + 4/32 + 4/8) bytes.");
  m.def("iq_moe_q8", [](int tg, int td, std::uintptr_t x, std::int64_t x_stride, int T, int H, std::uintptr_t ids,
                        std::uintptr_t tw, int top_k, std::uintptr_t gate, std::uintptr_t up, std::int64_t gu_row_bytes,
                        std::uintptr_t down, std::int64_t dn_row_bytes, int I, float limit, std::uintptr_t out,
                        std::int64_t out_stride, std::uintptr_t ws, std::uintptr_t stream) {
    iq_moe_q8(tg, td, P<const std::uint16_t>(x), x_stride, T, H, P<const std::int32_t>(ids), P<const float>(tw), top_k,
              P<const std::uint8_t>(gate), P<const std::uint8_t>(up), gu_row_bytes, P<const std::uint8_t>(down),
              dn_row_bytes, I, limit, P<std::uint16_t>(out), out_stride, reinterpret_cast<void*>(ws), S(stream));
  }, "MoE decode on i-quant experts (gate/up one type, down its own), int8 activations, clamped SwiGLU.");
  m.def("w8_dequant", [](std::uintptr_t w, int fmt, std::uintptr_t scale, int smode, int bn, int bk, std::uintptr_t out,
                         int N, int K, bool bf16, std::uintptr_t stream, std::int64_t ldw) {
    w8_dequant(P<const std::uint8_t>(w), fmt, P<const float>(scale), smode, bn, bk, P<std::uint16_t>(out), N, K, bf16,
               S(stream), ldw);
  }, pybind11::arg("w"), pybind11::arg("fmt"), pybind11::arg("scale"), pybind11::arg("smode"), pybind11::arg("bn"),
     pybind11::arg("bk"), pybind11::arg("out"), pybind11::arg("N"), pybind11::arg("K"), pybind11::arg("bf16"),
     pybind11::arg("stream"), pybind11::arg("ldw") = 0);
  m.def(
      "moe_fp8",
      [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t topk_ids, std::uintptr_t topk_w,
         std::uintptr_t expert_map, int T, int top_k, std::uintptr_t w13, std::uintptr_t s13, std::uintptr_t w2,
         std::uintptr_t s2, int bn, int bk, std::uintptr_t inter, std::uintptr_t out, std::int64_t out_stride, int I, int H,
         bool bf16, std::uintptr_t stream, float swiglu_limit, std::uintptr_t down_part) {
        MoeW8 a;
        a.x = P<const std::uint16_t>(x);
        a.x_stride = x_stride;
        a.topk_ids = P<const std::int32_t>(topk_ids);
        a.topk_w = P<const float>(topk_w);
        a.expert_map = P<const std::int32_t>(expert_map);
        a.T = T;
        a.top_k = top_k;
        a.w13 = P<const std::uint8_t>(w13);
        a.s13 = P<const float>(s13);
        a.w2 = P<const std::uint8_t>(w2);
        a.s2 = P<const float>(s2);
        a.bn = bn;
        a.bk = bk;
        a.inter = P<std::uint16_t>(inter);
        a.out = P<std::uint16_t>(out);
        a.out_stride = out_stride;
        a.I = I;
        a.H = H;
        a.bf16 = bf16;
        a.swiglu_limit = swiglu_limit;
        a.down_part = P<float>(down_part);
        moe_fp8(a, S(stream));
      },
      pybind11::arg("x"), pybind11::arg("x_stride"), pybind11::arg("topk_ids"), pybind11::arg("topk_w"),
      pybind11::arg("expert_map"), pybind11::arg("T"), pybind11::arg("top_k"), pybind11::arg("w13"),
      pybind11::arg("s13"), pybind11::arg("w2"), pybind11::arg("s2"), pybind11::arg("bn"), pybind11::arg("bk"),
      pybind11::arg("inter"), pybind11::arg("out"), pybind11::arg("out_stride"), pybind11::arg("I"),
      pybind11::arg("H"), pybind11::arg("bf16"), pybind11::arg("stream"), pybind11::arg("swiglu_limit") = 0.0f,
      pybind11::arg("down_part") = 0,
      "FP8 block-scaled fused MoE decode.");
  m.def(
      "moe_wmma",
      [](std::uintptr_t A, std::int64_t a_stride, std::uintptr_t sorted_ids, std::uintptr_t expert_ids,
         std::uintptr_t ntp, int em_blocks, int num_valid, int a_div, std::uintptr_t W, std::uintptr_t scales,
         std::uintptr_t zeros, int bfmt, int zmode, int G, int bn, int bk, std::uintptr_t topk_w, std::uintptr_t C,
         std::int64_t c_stride, int N, int K, bool bf16, int cfg, std::uintptr_t stream, std::uintptr_t W_hi,
         std::uintptr_t bias, std::int64_t w_stride) {
        MoeWmma m;
        m.cfg = cfg;
        m.bias = reinterpret_cast<const void*>(bias);
        m.W_hi = P<const std::uint8_t>(W_hi);
        m.w_stride = w_stride;
        m.A = P<const std::uint16_t>(A);
        m.a_stride = a_stride;
        m.sorted_ids = P<const std::int32_t>(sorted_ids);
        m.expert_ids = P<const std::int32_t>(expert_ids);
        m.ntp = P<const std::int32_t>(ntp);
        m.em_blocks = em_blocks;
        m.num_valid = num_valid;
        m.a_div = a_div;
        m.W = P<const std::uint8_t>(W);
        m.scales = P<const void>(scales);
        m.zeros = P<const std::uint8_t>(zeros);
        m.bfmt = bfmt;
        m.zmode = zmode;
        m.G = G;
        m.bn = bn;
        m.bk = bk;
        m.topk_w = P<const float>(topk_w);
        m.C = P<std::uint16_t>(C);
        m.c_stride = c_stride;
        m.N = N;
        m.K = K;
        m.bf16 = bf16;
        moe_wmma(m, S(stream));
      },
      "Grouped MoE GEMM (WMMA, in-register dequant) for prefill.", pybind11::arg("A"), pybind11::arg("a_stride"), pybind11::arg("sorted_ids"), pybind11::arg("expert_ids"), pybind11::arg("ntp"), pybind11::arg("em_blocks"), pybind11::arg("num_valid"), pybind11::arg("a_div"), pybind11::arg("W"), pybind11::arg("scales"), pybind11::arg("zeros"), pybind11::arg("bfmt"), pybind11::arg("zmode"), pybind11::arg("G"), pybind11::arg("bn"), pybind11::arg("bk"), pybind11::arg("topk_w"), pybind11::arg("C"), pybind11::arg("c_stride"), pybind11::arg("N"), pybind11::arg("K"), pybind11::arg("bf16"), pybind11::arg("cfg"), pybind11::arg("stream"), pybind11::arg("W_hi") = 0, pybind11::arg("bias") = 0, pybind11::arg("w_stride") = 0);
  m.def("moe_wmma_bm", &moe_wmma_bm);
  m.def("moe_align_split", [](std::uintptr_t ids, int nv, int E, std::uintptr_t emap, std::uintptr_t s_full,
                              std::uintptr_t e_full, std::uintptr_t ntp_full, std::uintptr_t s_tail, std::uintptr_t e_tail,
                              std::uintptr_t ntp_tail, int cap_tail_rows, int cap_full_rows, std::uintptr_t stream) {
    moe_align_split(P<const std::int32_t>(ids), nv, E, P<const std::int32_t>(emap), P<std::int32_t>(s_full),
                    P<std::int32_t>(e_full), P<std::int32_t>(ntp_full), P<std::int32_t>(s_tail), P<std::int32_t>(e_tail),
                    P<std::int32_t>(ntp_tail), cap_tail_rows, cap_full_rows, S(stream));
  });
  m.def(
      "attn_prefill",
      [](std::uintptr_t q, std::int64_t q_tok, std::int64_t q_head, std::uintptr_t kc, std::uintptr_t vc,
         std::int64_t kc_block, std::int64_t kc_head, std::int64_t vc_block, std::int64_t vc_head,
         std::uintptr_t block_table, int bt_stride, std::uintptr_t q_start, std::uintptr_t seq_lens, std::uintptr_t o,
         std::int64_t o_tok, std::int64_t o_head, int hq, int hkv, int head_dim, int block_size, int num_seqs,
         int max_query_len, float sm_scale, bool bf16, std::uintptr_t stream, int layout, std::int64_t kc_tok,
         std::int64_t vc_tok) {
        AttnPrefill p;
        p.layout = layout;
        p.kc_tok = kc_tok;
        p.vc_tok = vc_tok;
        p.q = P<const std::uint16_t>(q);
        p.q_tok = q_tok;
        p.q_head = q_head;
        p.kc = P<const std::uint16_t>(kc);
        p.vc = P<const std::uint16_t>(vc);
        p.kc_block = kc_block;
        p.kc_head = kc_head;
        p.vc_block = vc_block;
        p.vc_head = vc_head;
        p.block_table = P<const std::int32_t>(block_table);
        p.bt_stride = bt_stride;
        p.q_start = P<const std::int32_t>(q_start);
        p.seq_lens = P<const std::int32_t>(seq_lens);
        p.o = P<std::uint16_t>(o);
        p.o_tok = o_tok;
        p.o_head = o_head;
        p.hq = hq;
        p.hkv = hkv;
        p.head_dim = head_dim;
        p.block_size = block_size;
        p.num_seqs = num_seqs;
        p.max_query_len = max_query_len;
        p.sm_scale = sm_scale;
        p.bf16 = bf16;
        attn_prefill(p, S(stream));
      },
      "Causal prefill attention over the paged KV cache (WMMA).", pybind11::arg("q"), pybind11::arg("q_tok"),
      pybind11::arg("q_head"), pybind11::arg("kc"), pybind11::arg("vc"), pybind11::arg("kc_block"),
      pybind11::arg("kc_head"), pybind11::arg("vc_block"), pybind11::arg("vc_head"), pybind11::arg("block_table"),
      pybind11::arg("bt_stride"), pybind11::arg("q_start"), pybind11::arg("seq_lens"), pybind11::arg("o"),
      pybind11::arg("o_tok"), pybind11::arg("o_head"), pybind11::arg("hq"), pybind11::arg("hkv"),
      pybind11::arg("head_dim"), pybind11::arg("block_size"), pybind11::arg("num_seqs"),
      pybind11::arg("max_query_len"), pybind11::arg("sm_scale"), pybind11::arg("bf16"), pybind11::arg("stream"),
      pybind11::arg("layout") = 0, pybind11::arg("kc_tok") = 0, pybind11::arg("vc_tok") = 0);
  m.def("w3_gemv", [](std::uintptr_t x, std::uintptr_t lo, std::uintptr_t hi, std::uintptr_t sc, std::uintptr_t z,
                      std::uintptr_t out, int N, int K, int G, bool bf16, std::uintptr_t stream) {
    W3Gemv a;
    a.x = P<const std::uint16_t>(x);
    a.lo = P<const std::uint8_t>(lo);
    a.hi = P<const std::uint8_t>(hi);
    a.s = P<const std::uint16_t>(sc);
    a.z = P<const std::uint8_t>(z);
    a.out = P<std::uint16_t>(out);
    a.N = N;
    a.K = K;
    a.G = G;
    a.bf16 = bf16;
    w3_gemv(a, S(stream));
  });
  m.def("moe_w3", [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t topk_ids, std::uintptr_t topk_w,
                     std::uintptr_t expert_map, int T, int top_k, std::uintptr_t lo13, std::uintptr_t hi13,
                     std::uintptr_t s13, std::uintptr_t z13, std::uintptr_t lo2, std::uintptr_t hi2, std::uintptr_t s2,
                     std::uintptr_t z2, std::uintptr_t inter, std::uintptr_t out, std::int64_t out_stride, int I, int H,
                     int G, bool bf16, std::uintptr_t stream, std::uintptr_t b13, std::uintptr_t b2) {
    MoeW3 a;
    a.b13 = P<const std::uint16_t>(b13);
    a.b2 = P<const std::uint16_t>(b2);
    a.x = P<const std::uint16_t>(x);
    a.x_stride = x_stride;
    a.topk_ids = P<const std::int32_t>(topk_ids);
    a.topk_w = P<const float>(topk_w);
    a.expert_map = P<const std::int32_t>(expert_map);
    a.T = T;
    a.top_k = top_k;
    a.lo13 = P<const std::uint8_t>(lo13);
    a.hi13 = P<const std::uint8_t>(hi13);
    a.s13 = P<const std::uint16_t>(s13);
    a.z13 = P<const std::uint8_t>(z13);
    a.lo2 = P<const std::uint8_t>(lo2);
    a.hi2 = P<const std::uint8_t>(hi2);
    a.s2 = P<const std::uint16_t>(s2);
    a.z2 = P<const std::uint8_t>(z2);
    a.inter = P<std::uint16_t>(inter);
    a.out = P<std::uint16_t>(out);
    a.out_stride = out_stride;
    a.I = I;
    a.H = H;
    a.G = G;
    a.bf16 = bf16;
    moe_w3(a, S(stream));
  }, pybind11::arg("x"), pybind11::arg("x_stride"), pybind11::arg("topk_ids"), pybind11::arg("topk_w"),
     pybind11::arg("expert_map"), pybind11::arg("T"), pybind11::arg("top_k"), pybind11::arg("lo13"),
     pybind11::arg("hi13"), pybind11::arg("s13"), pybind11::arg("z13"), pybind11::arg("lo2"), pybind11::arg("hi2"),
     pybind11::arg("s2"), pybind11::arg("z2"), pybind11::arg("inter"), pybind11::arg("out"), pybind11::arg("out_stride"),
     pybind11::arg("I"), pybind11::arg("H"), pybind11::arg("G"), pybind11::arg("bf16"), pybind11::arg("stream"),
     pybind11::arg("b13") = 0, pybind11::arg("b2") = 0);
  m.def("w4_tune", [](int variant, std::uintptr_t x, std::uintptr_t w, std::uintptr_t s, std::uintptr_t z, std::uintptr_t out,
                      int N, int K, int G, std::uintptr_t stream) {
    w4_tune(variant, P<const std::uint16_t>(x), P<const std::uint8_t>(w), P<const std::uint16_t>(s),
            P<const std::uint8_t>(z), P<std::uint16_t>(out), N, K, G, S(stream));
  });
  m.def(
      "moe_mxfp4",
      [](std::uintptr_t x, std::int64_t x_stride, bool x_bf16, std::uintptr_t topk_ids, std::uintptr_t topk_w,
         std::uintptr_t expert_map, int T, int top_k, std::uintptr_t w13, std::uintptr_t s13, std::uintptr_t w2,
         std::uintptr_t s2, std::uintptr_t inter, std::uintptr_t out, std::int64_t out_stride, int out_fmt, int I, int H,
         float limit, bool model_bf16, std::uintptr_t stream, std::uintptr_t down_part, float situ_beta,
         float situ_linear_beta, bool non_gated) {
        MoeMx a;
        a.x = P<const std::uint16_t>(x);
        a.x_stride = x_stride;
        a.x_bf16 = x_bf16;
        a.topk_ids = P<const std::int32_t>(topk_ids);
        a.topk_w = P<const float>(topk_w);
        a.expert_map = P<const std::int32_t>(expert_map);
        a.T = T;
        a.top_k = top_k;
        a.w13 = P<const std::uint8_t>(w13);
        a.s13 = P<const std::uint8_t>(s13);
        a.w2 = P<const std::uint8_t>(w2);
        a.s2 = P<const std::uint8_t>(s2);
        a.inter = reinterpret_cast<void*>(inter);
        a.down_part = P<float>(down_part);
        a.out = reinterpret_cast<void*>(out);
        a.out_stride = out_stride;
        a.out_fmt = out_fmt;
        a.I = I;
        a.H = H;
        a.limit = limit;
        a.situ_beta = situ_beta;
        a.situ_linear_beta = situ_linear_beta;
        a.model_bf16 = model_bf16;
        a.non_gated = non_gated;
        moe_mxfp4(a, S(stream));
      },
      "MXFP4 (E2M1 + E8M0/32) fused MoE decode: gate_up + clamped SwiGLU/SiTU-GLU/clamped-ReLU2 + routing weight, down + combine.",
      pybind11::arg("x"), pybind11::arg("x_stride"), pybind11::arg("x_bf16"), pybind11::arg("topk_ids"),
      pybind11::arg("topk_w"), pybind11::arg("expert_map"), pybind11::arg("T"), pybind11::arg("top_k"),
      pybind11::arg("w13"), pybind11::arg("s13"), pybind11::arg("w2"), pybind11::arg("s2"), pybind11::arg("inter"),
      pybind11::arg("out"), pybind11::arg("out_stride"), pybind11::arg("out_fmt"), pybind11::arg("I"),
      pybind11::arg("H"), pybind11::arg("limit"), pybind11::arg("model_bf16"), pybind11::arg("stream"),
      pybind11::arg("down_part") = 0, pybind11::arg("situ_beta") = 0.0f, pybind11::arg("situ_linear_beta") = 0.0f,
      pybind11::arg("non_gated") = false);
  m.def("gemv_skinny", [](std::uintptr_t x, std::int64_t x_stride, bool x_bf16, std::uintptr_t w, bool w_bf16, int M,
                          int N, int K, int splits, std::uintptr_t partial, std::uintptr_t out, std::int64_t out_stride,
                          bool out_bf16, std::uintptr_t stream, std::int64_t ldw) {
    gemv_skinny(reinterpret_cast<const void*>(x), x_stride, x_bf16, reinterpret_cast<const void*>(w), w_bf16, M, N, K,
                splits, P<float>(partial), reinterpret_cast<void*>(out), out_stride, out_bf16, S(stream), ldw);
  }, pybind11::arg("x"), pybind11::arg("x_stride"), pybind11::arg("x_bf16"), pybind11::arg("w"),
     pybind11::arg("w_bf16"), pybind11::arg("M"), pybind11::arg("N"), pybind11::arg("K"), pybind11::arg("splits"),
     pybind11::arg("partial"), pybind11::arg("out"), pybind11::arg("out_stride"), pybind11::arg("out_bf16"),
     pybind11::arg("stream"), pybind11::arg("ldw") = 0);
  m.def("mhc_seam", [](std::uintptr_t res, std::uintptr_t sub, std::uintptr_t post_prev, std::uintptr_t comb_prev,
                       std::uintptr_t res_out, std::uintptr_t fn, std::uintptr_t pre_mix, std::uintptr_t li_out,
                       std::uintptr_t part, std::uintptr_t hc_scale, std::uintptr_t hc_base, std::uintptr_t post_out,
                       std::uintptr_t comb_out, std::uintptr_t pre_out, std::uintptr_t norm_w, float rms_eps,
                       float pre_eps, float sk_eps, float post_mult, float norm_eps, int sk_iters, int T, int H, int C,
                       bool do_mix, std::uintptr_t stream, bool immediate) {
    MhcSeam a;
    a.res = P<const std::uint16_t>(res);
    a.sub = P<const std::uint16_t>(sub);
    a.post_prev = P<const float>(post_prev);
    a.comb_prev = P<const float>(comb_prev);
    a.res_out = P<std::uint16_t>(res_out);
    a.fn = P<const float>(fn);
    a.pre_mix = P<const float>(pre_mix);
    a.li_out = P<std::uint16_t>(li_out);
    a.part = P<float>(part);
    a.hc_scale = P<const float>(hc_scale);
    a.hc_base = P<const float>(hc_base);
    a.post_out = P<float>(post_out);
    a.comb_out = P<float>(comb_out);
    a.pre_out = P<float>(pre_out);
    a.norm_w = P<const std::uint16_t>(norm_w);
    a.rms_eps = rms_eps;
    a.pre_eps = pre_eps;
    a.sk_eps = sk_eps;
    a.post_mult = post_mult;
    a.norm_eps = norm_eps;
    a.sk_iters = sk_iters;
    a.T = T;
    a.H = H;
    a.C = C;
    a.do_mix = do_mix;
    a.immediate = immediate;
    mhc_seam(a, S(stream));
  }, pybind11::arg("res"), pybind11::arg("sub"), pybind11::arg("post_prev"), pybind11::arg("comb_prev"),
     pybind11::arg("res_out"), pybind11::arg("fn"), pybind11::arg("pre_mix"), pybind11::arg("li_out"),
     pybind11::arg("part"), pybind11::arg("hc_scale"), pybind11::arg("hc_base"), pybind11::arg("post_out"),
     pybind11::arg("comb_out"), pybind11::arg("pre_out"), pybind11::arg("norm_w"), pybind11::arg("rms_eps"),
     pybind11::arg("pre_eps"), pybind11::arg("sk_eps"), pybind11::arg("post_mult"), pybind11::arg("norm_eps"),
     pybind11::arg("sk_iters"), pybind11::arg("T"), pybind11::arg("H"), pybind11::arg("C"),
     pybind11::arg("do_mix"), pybind11::arg("stream"), pybind11::arg("immediate") = false);
  m.def("indexer_logits", [](std::uintptr_t q, std::uintptr_t cache, std::uintptr_t w, std::uintptr_t ctx,
                             bool ctx_per_row, std::uintptr_t bt, int bt_stride, int B, int next_n, int H, int D,
                             int block_size, std::int64_t block_bytes, int max_len, bool shuffled,
                             std::uintptr_t logits, std::uintptr_t stream) {
    indexer_logits(P<const std::uint8_t>(q), P<const std::uint8_t>(cache), P<const float>(w),
                   P<const std::int32_t>(ctx), ctx_per_row, P<const std::int32_t>(bt), bt_stride, B, next_n, H, D,
                   block_size, block_bytes, max_len, shuffled, P<float>(logits), S(stream));
  });
  m.def("swiglu_clamp", [](std::uintptr_t c1, std::uintptr_t inter, std::int64_t rows, int I, float limit, std::uintptr_t s) {
    swiglu_clamp(P<const std::uint16_t>(c1), P<std::uint16_t>(inter), rows, I, limit, S(s));
  });
  m.def("clamped_relu2", [](std::uintptr_t c1, std::uintptr_t inter, std::int64_t rows, int I, float limit, std::uintptr_t s) {
    clamped_relu2(P<const std::uint16_t>(c1), P<std::uint16_t>(inter), rows, I, limit, S(s));
  });
  m.def("moe_combine_bf16", [](std::uintptr_t c3, std::uintptr_t out, int T, int top_k, int H, std::uintptr_t s) {
    moe_combine_bf16(P<const std::uint16_t>(c3), P<std::uint16_t>(out), T, top_k, H, S(s));
  });
  m.def("mx_set_config", [](int gu_lpr, int gu_inf, int dn_lpr, int dn_inf, int dn_waves) {
    MxConfig c;
    c.gu_lpr = gu_lpr;
    c.gu_inf = gu_inf;
    c.dn_lpr = dn_lpr;
    c.dn_inf = dn_inf;
    c.dn_waves = dn_waves;
    mx_set_config(c);
  });
  m.def("mx_dequant", [](std::uintptr_t w, std::uintptr_t s, std::int64_t N, int K, std::uintptr_t out, bool bf16,
                         std::uintptr_t stream) {
    mx_dequant(P<const std::uint8_t>(w), P<const std::uint8_t>(s), N, K, P<std::uint16_t>(out), bf16, S(stream));
  });
  m.def("read_bw", [](std::uintptr_t p, std::uint64_t bytes, std::uintptr_t sink, int blocks, bool nt, std::uintptr_t stream) {
    read_bw(P<const std::uint8_t>(p), bytes, P<std::uint32_t>(sink), blocks, nt, S(stream));
  });
  m.def("sparse_mla_bf16", [](std::uintptr_t q, std::int64_t q_tok, std::int64_t q_head, std::uintptr_t kv,
                              std::int64_t kv_stride, int num_kv, std::uintptr_t indices, std::uintptr_t indptr,
                              std::uintptr_t sinks, float scale, int T, int H, int num_splits, std::uintptr_t out,
                              std::int64_t o_tok, std::int64_t o_head, std::uintptr_t lse, std::int64_t lse_tok,
                              std::uintptr_t part_o, std::uintptr_t part_m, std::uintptr_t part_l,
                              std::uintptr_t stream, int rope_dim) {
    SparseMla p;
    p.q = P<const std::uint16_t>(q);
    p.q_tok = q_tok;
    p.q_head = q_head;
    p.kv = P<const std::uint16_t>(kv);
    p.kv_stride = kv_stride;
    p.num_kv = num_kv;
    p.indices = P<const std::int32_t>(indices);
    p.indptr = P<const std::int32_t>(indptr);
    p.sinks = P<const float>(sinks);
    p.scale = scale;
    p.T = T;
    p.H = H;
    p.num_splits = num_splits;
    p.rope_dim = rope_dim;
    p.out = P<std::uint16_t>(out);
    p.o_tok = o_tok;
    p.o_head = o_head;
    p.lse = P<float>(lse);
    p.lse_tok = lse_tok;
    p.part_o = P<float>(part_o);
    p.part_m = P<float>(part_m);
    p.part_l = P<float>(part_l);
    sparse_mla_bf16(p, S(stream));
  }, pybind11::arg("q"), pybind11::arg("q_tok"), pybind11::arg("q_head"), pybind11::arg("kv"),
     pybind11::arg("kv_stride"), pybind11::arg("num_kv"), pybind11::arg("indices"), pybind11::arg("indptr"),
     pybind11::arg("sinks"), pybind11::arg("scale"), pybind11::arg("T"), pybind11::arg("H"),
     pybind11::arg("num_splits"), pybind11::arg("out"), pybind11::arg("o_tok"), pybind11::arg("o_head"),
     pybind11::arg("lse"), pybind11::arg("lse_tok"), pybind11::arg("part_o"), pybind11::arg("part_m"),
     pybind11::arg("part_l"), pybind11::arg("stream"), pybind11::arg("rope_dim") = 64);
  m.def("sparse_mqa_bf16", [](std::uintptr_t q, std::int64_t q_tok, std::int64_t q_head, std::uintptr_t kv,
                              std::int64_t kv_stride, int num_kv, std::uintptr_t indices, std::int64_t idx_tok,
                              std::uintptr_t topk_length, int index_topk, float scale, int T, int H,
                              std::uintptr_t out, std::int64_t o_tok, std::int64_t o_head,
                              std::uintptr_t max_logits, std::uintptr_t lse, std::int64_t lse_tok,
                              std::uintptr_t stream) {
    SparseMqa p;
    p.q = P<const std::uint16_t>(q);
    p.q_tok = q_tok;
    p.q_head = q_head;
    p.kv = P<const std::uint16_t>(kv);
    p.kv_stride = kv_stride;
    p.num_kv = num_kv;
    p.indices = P<const std::int32_t>(indices);
    p.idx_tok = idx_tok;
    p.topk_length = P<const std::int32_t>(topk_length);
    p.index_topk = index_topk;
    p.scale = scale;
    p.T = T;
    p.H = H;
    p.out = P<std::uint16_t>(out);
    p.o_tok = o_tok;
    p.o_head = o_head;
    p.max_logits = P<float>(max_logits);
    p.lse = P<float>(lse);
    p.lse_tok = lse_tok;
    sparse_mqa_bf16(p, S(stream));
  });
  m.def("qsa_sparse_gqa_bf16", [](std::uintptr_t q, std::int64_t q_row, std::int64_t q_head,
                                  std::uintptr_t kc, std::int64_t k_block, std::int64_t k_tok, std::int64_t k_head,
                                  std::uintptr_t vc, std::int64_t v_block, std::int64_t v_tok, std::int64_t v_head,
                                  std::uintptr_t indices, std::int64_t idx_row,
                                  std::uintptr_t block_table, std::int64_t bt_req,
                                  std::uintptr_t token_to_req,
                                  int T, int num_kv_heads, int group_size,
                                  int num_blocks, int page_size, int page_table_width, int num_reqs, int topk,
                                  int num_splits, float scale,
                                  std::uintptr_t out, std::int64_t o_row, std::int64_t o_head,
                                  std::uintptr_t part_o, std::uintptr_t part_m, std::uintptr_t part_l,
                                  std::uintptr_t stream) {
    QsaSparseGqa p;
    p.q = P<const std::uint16_t>(q);
    p.q_row = q_row;
    p.q_head = q_head;
    p.kc = P<const std::uint16_t>(kc);
    p.k_block = k_block;
    p.k_tok = k_tok;
    p.k_head = k_head;
    p.vc = P<const std::uint16_t>(vc);
    p.v_block = v_block;
    p.v_tok = v_tok;
    p.v_head = v_head;
    p.indices = P<const std::int32_t>(indices);
    p.idx_row = idx_row;
    p.block_table = P<const std::int32_t>(block_table);
    p.bt_req = bt_req;
    p.token_to_req = P<const std::int32_t>(token_to_req);
    p.T = T;
    p.num_kv_heads = num_kv_heads;
    p.group_size = group_size;
    p.num_blocks = num_blocks;
    p.page_size = page_size;
    p.page_table_width = page_table_width;
    p.num_reqs = num_reqs;
    p.topk = topk;
    p.num_splits = num_splits;
    p.scale = scale;
    p.out = P<std::uint16_t>(out);
    p.o_row = o_row;
    p.o_head = o_head;
    p.part_o = P<float>(part_o);
    p.part_m = P<float>(part_m);
    p.part_l = P<float>(part_l);
    qsa_sparse_gqa_bf16(p, S(stream));
  });
  m.def(
      "moe_w4a4_encode_mxfp4",
      [](std::uintptr_t W, std::uintptr_t S_ptr, std::uintptr_t w_codes, std::uintptr_t w_steps,
         int E, int N, int K_real, std::uintptr_t stream) {
        moe_w4a4_encode_mxfp4(P<const std::uint8_t>(W), P<const std::uint8_t>(S_ptr),
                              P<std::uint8_t>(w_codes), P<float>(w_steps), E, N, K_real, S(stream));
      },
      "Stream-encode MXFP4 expert weights to rotated IU4 fragment layout + block steps (Strix Engine).");
  m.def(
      "moe_w4a4_quantise_bf16",
      [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t codes, std::uintptr_t u_out,
         std::uintptr_t base_out, int rows, int K_real, std::uintptr_t stream) {
        moe_w4a4_quantise_bf16(P<const std::uint16_t>(x), x_stride, P<std::uint8_t>(codes),
                               P<std::uint32_t>(u_out), P<float>(base_out), rows, K_real, S(stream));
      },
      "Rotated block-128 Hadamard A4 quantization of BF16 rows (Strix Engine dense-iu4a4-rot-v1).");
  m.def(
      "moe_w4a4_mxfp4",
      [](std::uintptr_t a_codes, std::uintptr_t a_u, std::uintptr_t a_base,
         std::uintptr_t sorted_ids, std::uintptr_t expert_ids, std::uintptr_t ntp,
         int em_blocks, int num_valid, int a_div,
         std::uintptr_t w_codes, std::uintptr_t w_steps, std::uintptr_t topk_w,
         std::uintptr_t C, std::int64_t c_stride, int N, int K, int bm, std::uintptr_t stream) {
        MoeW4A4 p;
        p.a_codes = P<const std::uint8_t>(a_codes);
        p.a_u = P<const std::uint32_t>(a_u);
        p.a_base = P<const float>(a_base);
        p.sorted_ids = P<const std::int32_t>(sorted_ids);
        p.expert_ids = P<const std::int32_t>(expert_ids);
        p.ntp = P<const std::int32_t>(ntp);
        p.em_blocks = em_blocks;
        p.num_valid = num_valid;
        p.a_div = a_div;
        p.w_codes = P<const std::uint8_t>(w_codes);
        p.w_steps = P<const float>(w_steps);
        p.topk_w = P<const float>(topk_w);
        p.C = P<std::uint16_t>(C);
        p.c_stride = c_stride;
        p.N = N;
        p.K = K;
        p.bm = bm;
        moe_w4a4_mxfp4(p, S(stream));
      },
      "Rotated W4A4 (IU4 x IU4 WMMA) grouped MXFP4 MoE prefill (derived from Strix Engine / Kirei).");
  m.def(
      "w8_i8_wmma_bf16",
      [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t w, std::int64_t ldw, std::uintptr_t scale,
         std::uintptr_t bias, std::uintptr_t out, std::int64_t out_stride, int M, int N, int K, int cfg,
         std::uintptr_t stream) {
        w8_i8_wmma_bf16(P<const std::uint16_t>(x), x_stride, P<const std::uint8_t>(w), ldw, P<const float>(scale),
                        P<const std::uint16_t>(bias), P<std::uint16_t>(out), out_stride, M, N, K, cfg, S(stream));
      },
      "Single-pass RDNA 3.5 WMMA W8A16 (INT8 per-channel) for M = 1..32, bf16.",
      pybind11::arg("x"), pybind11::arg("x_stride"), pybind11::arg("w"), pybind11::arg("ldw"),
      pybind11::arg("scale"), pybind11::arg("bias"), pybind11::arg("out"), pybind11::arg("out_stride"),
      pybind11::arg("M"), pybind11::arg("N"), pybind11::arg("K"), pybind11::arg("cfg") = 0,
      pybind11::arg("stream") = 0);
  m.def(
      "w4_g128_wmma_bf16",
      [](std::uintptr_t x, std::int64_t x_stride, std::uintptr_t x_gsum, std::uintptr_t w, std::int64_t ldw,
         std::uintptr_t scales, std::uintptr_t zeros, int zmode, std::uintptr_t bias, std::uintptr_t out,
         std::int64_t out_stride, int M, int N, int K, int cfg, std::uintptr_t stream) {
        w4_g128_wmma_bf16(P<const std::uint16_t>(x), x_stride, P<float>(x_gsum), P<const std::uint8_t>(w), ldw,
                          P<const std::uint16_t>(scales), P<const std::uint8_t>(zeros), zmode,
                          P<const std::uint16_t>(bias), P<std::uint16_t>(out), out_stride, M, N, K, cfg, S(stream));
      },
      "Single-pass RDNA 3.5 WMMA W4A16 (INT4 g128) for M = 1..32, bf16.",
      pybind11::arg("x"), pybind11::arg("x_stride"), pybind11::arg("x_gsum"), pybind11::arg("w"),
      pybind11::arg("ldw"), pybind11::arg("scales"), pybind11::arg("zeros"), pybind11::arg("zmode"),
      pybind11::arg("bias"), pybind11::arg("out"), pybind11::arg("out_stride"), pybind11::arg("M"),
      pybind11::arg("N"), pybind11::arg("K"), pybind11::arg("cfg") = 0, pybind11::arg("stream") = 0);
}

}  // namespace strix_kernels
