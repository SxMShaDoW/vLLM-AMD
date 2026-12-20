# SPDX-License-Identifier: Apache-2.0
"""torch custom ops around the native kernels, so torch.compile treats them as opaque calls."""

from __future__ import annotations

import os

import torch
from torch.library import Library

from vllm.utils.torch_utils import direct_register_custom_op

from vllm_strix import _C

strix_lib = Library("strix", "FRAGMENT")

# Up to this many tokens the W4 GEMV streams the weights (several passes past 16 tokens);
# above it the weights are dequantised once and the GEMM goes to hipBLASLt.
GEMV_MAX_M = int(os.environ.get("VLLM_STRIX_W4_GEMV_MAX_M", "16"))
# MoE decode kernel up to this many tokens; larger batches use vLLM's Triton WNA16 path.
MOE_MAX_T = int(os.environ.get("VLLM_STRIX_MOE_MAX_T", "16"))


def _ptr(t: torch.Tensor | None) -> int:
    return 0 if t is None else t.data_ptr()


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


# ------------------------------------------------------------------------------------------
def _w4_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    zmode: int,
    group: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    K = x.shape[-1]
    N = w.shape[0]
    x2 = x.reshape(-1, K)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M = x2.shape[0]
    bf16 = x.dtype == torch.bfloat16
    if (
        bf16
        and 4 <= M <= 32
        and group == 128
        and K % 128 == 0
        and zmode in (0, 1, 2)
        and os.environ.get("VLLM_STRIX_DENSE_WMMA", "1") != "0"
    ):
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if x2.stride(0) % 8 != 0:
            x2 = x2.contiguous()
        x_gsum = torch.empty((M, K // 128), dtype=torch.float32, device=x.device)
        cfg = 0 if (N <= 3072 or K <= 2048) else 1
        _C.w4_g128_wmma_bf16(
            x2.data_ptr(), x2.stride(0), x_gsum.data_ptr(),
            w.data_ptr(), w.stride(0), scales.data_ptr(), _ptr(zeros), zmode,
            _ptr(bias), out.data_ptr(), N, M, N, K, cfg, _stream(),
        )
    elif M <= GEMV_MAX_M:
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if M > 0:
            x_f16 = bf16 and M >= 2
            xin = x2.to(torch.float16) if x_f16 else x2
            _C.w4_gemv(xin.data_ptr(), xin.stride(0), w.data_ptr(), scales.data_ptr(), _ptr(zeros), zmode, _ptr(bias),
                       out.data_ptr(), N, M, N, K, group, bf16, _stream(), w.stride(0), x_f16)
    else:
        wd = _get_w8_scratch(N, K, x.dtype, x.device)
        _C.w4_dequant(w.data_ptr(), scales.data_ptr(), _ptr(zeros), zmode, wd.data_ptr(), N, K, group, bf16, _stream(),
                      w.stride(0))
        out = torch.nn.functional.linear(x2, wd, bias)
    return out.reshape(x.shape[:-1] + (N,))


def _w4_linear_fake(x, w, scales, zeros, zmode, group, bias):
    return torch.empty(x.shape[:-1] + (w.shape[0],), dtype=x.dtype, device=x.device)


direct_register_custom_op("w4_linear", _w4_linear, fake_impl=_w4_linear_fake, target_lib=strix_lib)


def _w4_grouped_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    zmode: int,
    group: int,
) -> torch.Tensor:
    """Grouped W4 linear: x [T, G, K], w [G*R, K/2] -> [T, G*R]. Single kernel launch on decode."""
    T, G, K = x.shape
    R = w.shape[0] // G
    x = x.contiguous()
    bf16 = x.dtype == torch.bfloat16
    if T <= GEMV_MAX_M:
        out = torch.empty((T, G * R), dtype=x.dtype, device=x.device)
        if T > 0:
            x_f16 = bf16 and T >= 2
            xin = x.to(torch.float16) if x_f16 else x
            _C.w4_gemv(xin.data_ptr(), G * K, w.data_ptr(), scales.data_ptr(), _ptr(zeros), zmode, 0,
                       out.data_ptr(), G * R, T, R, K, group, bf16, _stream(), w.stride(0), x_f16, G)
        return out
    out = torch.empty((T, G, R), dtype=x.dtype, device=x.device)
    wd = _get_w8_scratch(R, K, x.dtype, x.device)
    for g in range(G):
        r0, r1 = g * R, (g + 1) * R
        _C.w4_dequant(w[r0:r1].data_ptr(), scales[r0:r1].data_ptr(),
                      _ptr(None if zeros is None else zeros[r0:r1]), zmode, wd.data_ptr(), R, K, group, bf16,
                      _stream(), w.stride(0))
        torch.mm(x[:, g], wd.t(), out=out[:, g])
    return out.view(T, G * R)


def _w4_grouped_linear_fake(x, w, scales, zeros, zmode, group):
    return torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)


direct_register_custom_op("w4_grouped_linear", _w4_grouped_linear, fake_impl=_w4_grouped_linear_fake, target_lib=strix_lib)


# ------------------------------------------------------------------------------------------
def _moe_w4(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    z13: torch.Tensor | None,
    w2: torch.Tensor,
    s2: torch.Tensor,
    z2: torch.Tensor | None,
    expert_map: torch.Tensor | None,
    zmode: int,
    group: int,
    act: int,
) -> torch.Tensor:
    T, H = x.shape
    top_k = topk_ids.shape[1]
    I = w2.shape[2] * 2
    x = x.contiguous()
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    ids = ids.contiguous()
    tw = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    tw = tw.contiguous()
    emap = None
    if expert_map is not None:
        emap = expert_map if expert_map.dtype == torch.int32 else expert_map.to(torch.int32)
    inter = torch.empty((T * top_k, I), dtype=x.dtype, device=x.device)
    pairs = T * top_k
    down_part = (
        torch.empty((pairs, H), dtype=torch.float32, device=x.device)
        if (2 <= T <= 12 and pairs <= 96)
        else None
    )
    out = torch.empty((T, H), dtype=x.dtype, device=x.device)
    if T == 0:
        return out
    _C.moe_w4(x.data_ptr(), x.stride(0), ids.data_ptr(), tw.data_ptr(), _ptr(emap), T, top_k, w13.data_ptr(),
              s13.data_ptr(), _ptr(z13), w2.data_ptr(), s2.data_ptr(), _ptr(z2), zmode, inter.data_ptr(),
              out.data_ptr(), H, I, H, group, act, x.dtype == torch.bfloat16, _stream(),
              down_part=_ptr(down_part))
    return out


def _moe_w4_fake(x, topk_weights, topk_ids, w13, s13, z13, w2, s2, z2, expert_map, zmode, group, act):
    return torch.empty_like(x)


direct_register_custom_op("moe_w4", _moe_w4, fake_impl=_moe_w4_fake, target_lib=strix_lib)


def _moe_w4_route(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
    w13: torch.Tensor,
    s13: torch.Tensor,
    z13: torch.Tensor | None,
    w2: torch.Tensor,
    s2: torch.Tensor,
    z2: torch.Tensor | None,
    expert_map: torch.Tensor | None,
    zmode: int,
    group: int,
    act: int,
) -> torch.Tensor:
    """moe_w4 with the softmax top-k routing done inside the gate_up kernel (no topk kernel)."""
    T, H = x.shape
    I = w2.shape[2] * 2
    E = router_logits.shape[-1]
    x = x.contiguous()
    lg = router_logits.contiguous()
    lg_f32 = lg.dtype == torch.float32
    if not lg_f32 and lg.dtype != x.dtype:
        lg = lg.float()
        lg_f32 = True
    emap = None
    if expert_map is not None:
        emap = expert_map if expert_map.dtype == torch.int32 else expert_map.to(torch.int32)
    inter = torch.empty((T * top_k, I), dtype=x.dtype, device=x.device)
    out = torch.empty((T, H), dtype=x.dtype, device=x.device)
    ids = torch.empty((T, top_k), dtype=torch.int32, device=x.device)
    tw = torch.empty((T, top_k), dtype=torch.float32, device=x.device)
    if T == 0:
        return out
    _C.moe_w4(x.data_ptr(), x.stride(0), 0, 0, _ptr(emap), T, top_k, w13.data_ptr(), s13.data_ptr(), _ptr(z13),
              w2.data_ptr(), s2.data_ptr(), _ptr(z2), zmode, inter.data_ptr(), out.data_ptr(), H, I, H, group, act,
              x.dtype == torch.bfloat16, _stream(), lg.data_ptr(), int(lg_f32), E, int(renormalize), ids.data_ptr(),
              tw.data_ptr())
    return out


def _moe_w4_route_fake(x, router_logits, top_k, renormalize, w13, s13, z13, w2, s2, z2, expert_map, zmode, group,
                       act):
    return torch.empty_like(x)


direct_register_custom_op("moe_w4_route", _moe_w4_route, fake_impl=_moe_w4_route_fake, target_lib=strix_lib)


# ------------------------------------------------------------------------------------------
W8_GEMV_MAX_M = int(os.environ.get("VLLM_STRIX_W8_GEMV_MAX_M", "16"))
_w8_scratch: dict[tuple[int, torch.dtype], torch.Tensor] = {}


def _get_w8_scratch(n: int, k: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    need = n * k
    key = (torch.cuda.current_stream(device).cuda_stream, dtype)
    buf = _w8_scratch.get(key)
    if buf is None or buf.device != device or buf.numel() < need:
        if torch.cuda.is_current_stream_capturing():
            return torch.empty((n, k), dtype=dtype, device=device)
        buf = torch.empty(need, dtype=dtype, device=device)
        _w8_scratch[key] = buf
    return buf[:need].view(n, k)


def _w8_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    fmt: int,
    scale: torch.Tensor,
    smode: int,
    bn: int,
    bk: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """y = x @ dequant(w).T (+ bias). w: [N, K] fp8 e4m3fn (fmt 0) or int8 (fmt 1); scale f32
    per-tensor (smode 0), per-channel (1) or [ceil(N/bn), ceil(K/bk)] blocks (2)."""
    K = x.shape[-1]
    N = w.shape[0]
    x2 = x.reshape(-1, K)
    if x2.stride(-1) != 1 or x2.stride(0) % 8 != 0:
        x2 = x2.contiguous()
    M = x2.shape[0]
    bf16 = x.dtype == torch.bfloat16
    if (
        bf16
        and fmt == 1
        and smode == 1
        and K % 32 == 0
        and ((9 <= M <= 32) if N > 3072 else (5 <= M <= 32))
        and os.environ.get("VLLM_STRIX_DENSE_WMMA", "1") != "0"
    ):
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        cfg = 1 if (N <= 3072 or M > 16) else 0
        _C.w8_i8_wmma_bf16(
            x2.data_ptr(), x2.stride(0), w.data_ptr(), w.stride(0),
            scale.data_ptr(), _ptr(bias), out.data_ptr(), N, M, N, K, cfg, _stream(),
        )
    elif M <= W8_GEMV_MAX_M:
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if M > 0:
            _C.w8_gemv(x2.data_ptr(), x2.stride(0), w.data_ptr(), fmt, scale.data_ptr(), smode, bn, bk, _ptr(bias),
                       out.data_ptr(), N, M, N, K, bf16, _stream(), w.stride(0))
    else:
        wd = _get_w8_scratch(N, K, x.dtype, x.device)
        _C.w8_dequant(w.data_ptr(), fmt, scale.data_ptr(), smode, bn, bk, wd.data_ptr(), N, K, bf16, _stream(), w.stride(0))
        out = torch.nn.functional.linear(x2, wd, bias)
    return out.reshape(x.shape[:-1] + (N,))


def _w8_linear_fake(x, w, fmt, scale, smode, bn, bk, bias):
    return torch.empty(x.shape[:-1] + (w.shape[0],), dtype=x.dtype, device=x.device)


direct_register_custom_op("w8_linear", _w8_linear, fake_impl=_w8_linear_fake, target_lib=strix_lib)


def _w8_grouped_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    fmt: int,
    scale: torch.Tensor,
    smode: int,
    bn: int,
    bk: int,
) -> torch.Tensor:
    """Grouped W8 linear: x [T, G, K], w [G*R, K] -> [T, G*R]. Single kernel launch on decode."""
    T, G, K = x.shape
    R = w.shape[0] // G
    x = x.contiguous()
    bf16 = x.dtype == torch.bfloat16
    if T <= W8_GEMV_MAX_M:
        out = torch.empty((T, G * R), dtype=x.dtype, device=x.device)
        if T > 0:
            _C.w8_gemv(x.data_ptr(), G * K, w.data_ptr(), fmt, scale.data_ptr(), smode, bn, bk, 0,
                       out.data_ptr(), G * R, T, R, K, bf16, _stream(), w.stride(0), G)
        return out
    out = torch.empty((T, G, R), dtype=x.dtype, device=x.device)
    wd = _get_w8_scratch(R, K, x.dtype, x.device)
    for g in range(G):
        r0, r1 = g * R, (g + 1) * R
        sg = scale if smode == 0 else (scale[r0:r1] if smode == 1 else scale[r0 // bn:r1 // bn])
        _C.w8_dequant(w[r0:r1].data_ptr(), fmt, sg.data_ptr(), smode, bn, bk, wd.data_ptr(), R, K, bf16,
                      _stream(), w.stride(0))
        torch.mm(x[:, g], wd.t(), out=out[:, g])
    return out.view(T, G * R)


def _w8_grouped_linear_fake(x, w, fmt, scale, smode, bn, bk):
    return torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)


direct_register_custom_op("w8_grouped_linear", _w8_grouped_linear, fake_impl=_w8_grouped_linear_fake, target_lib=strix_lib)


def _w8_affine_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    scales: torch.Tensor,
    qbiases: torch.Tensor,
    group: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """MLX 8-bit affine linear (w_u8 * scale + qbias, group=64) for decode GEMV + hipBLASLt prefill."""
    orig_shape = x.shape[:-1]
    K = x.shape[-1]
    M = x.numel() // K
    N = w.shape[0]
    x2d = x.reshape(M, K).contiguous()
    bf16 = x.dtype == torch.bfloat16
    ldw = w.stride(0)
    if M <= W8_GEMV_MAX_M:
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if M > 0:
            _C.w8_affine_gemv(
                x2d.data_ptr(), K, w.data_ptr(), scales.data_ptr(), qbiases.data_ptr(),
                _ptr(bias), out.data_ptr(), N, M, N, K, int(group), bf16, _stream(), ldw,
            )
        return out.reshape(*orig_shape, N)
    wd = _get_w8_scratch(N, K, x.dtype, x.device)
    _C.w8_affine_dequant(
        w.data_ptr(), scales.data_ptr(), qbiases.data_ptr(),
        wd.data_ptr(), N, K, int(group), bf16, _stream(), ldw,
    )
    out = torch.nn.functional.linear(x2d, wd, bias)
    return out.reshape(*orig_shape, N)


def _w8_affine_linear_fake(x, w, scales, qbiases, group, bias):
    return torch.empty((*x.shape[:-1], w.shape[0]), dtype=x.dtype, device=x.device)


direct_register_custom_op("w8_affine_linear", _w8_affine_linear, fake_impl=_w8_affine_linear_fake, target_lib=strix_lib)


def _w6_affine_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    scales: torch.Tensor,
    qbiases: torch.Tensor,
    group: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """MLX 6-bit affine linear (q * scale + qbias, group=64) for decode GEMV + hipBLASLt prefill."""
    orig_shape = x.shape[:-1]
    K = x.shape[-1]
    M = x.numel() // K
    N = w.shape[0]
    x2d = x.reshape(M, K).contiguous()
    bf16 = x.dtype == torch.bfloat16
    ldw = w.stride(0) * w.element_size()
    if M <= W8_GEMV_MAX_M:
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if M > 0:
            g = int(group)
            x_gsum = torch.empty((M, K // g), dtype=torch.float32, device=x.device) if M >= 2 else None
            _C.w6_affine_gemv(
                x2d.data_ptr(), K, w.data_ptr(), scales.data_ptr(), qbiases.data_ptr(),
                _ptr(bias), out.data_ptr(), N, M, N, K, g, bf16, _stream(), ldw, _ptr(x_gsum),
            )
        return out.reshape(*orig_shape, N)
    wd = _get_w8_scratch(N, K, x.dtype, x.device)
    _C.w6_affine_dequant(
        w.data_ptr(), scales.data_ptr(), qbiases.data_ptr(),
        wd.data_ptr(), N, K, int(group), bf16, _stream(), ldw,
    )
    out = torch.nn.functional.linear(x2d, wd, bias)
    return out.reshape(*orig_shape, N)


def _w6_affine_linear_fake(x, w, scales, qbiases, group, bias):
    return torch.empty((*x.shape[:-1], w.shape[0]), dtype=x.dtype, device=x.device)


direct_register_custom_op("w6_affine_linear", _w6_affine_linear, fake_impl=_w6_affine_linear_fake, target_lib=strix_lib)


def _w6_affine_embedding(
    input_ids: torch.Tensor,
    w: torch.Tensor,
    scales: torch.Tensor,
    qbiases: torch.Tensor,
    group: int,
    K: int,
) -> torch.Tensor:
    """Gather rows from packed MLX 6-bit affine embedding table and dequantize on GPU."""
    orig_shape = input_ids.shape
    flat = input_ids.reshape(-1)
    M = flat.numel()
    if M == 0:
        return torch.empty((*orig_shape, K), dtype=scales.dtype, device=w.device)
    w_sel = torch.nn.functional.embedding(flat, w).contiguous()
    s_sel = torch.nn.functional.embedding(flat, scales).contiguous()
    b_sel = torch.nn.functional.embedding(flat, qbiases).contiguous()
    out = torch.empty((M, K), dtype=scales.dtype, device=w.device)
    bf16 = scales.dtype == torch.bfloat16
    ldw = w_sel.stride(0) * w_sel.element_size()
    _C.w6_affine_dequant(
        w_sel.data_ptr(), s_sel.data_ptr(), b_sel.data_ptr(),
        out.data_ptr(), M, int(K), int(group), bf16, _stream(), ldw,
    )
    return out.reshape(*orig_shape, K)


def _w6_affine_embedding_fake(input_ids, w, scales, qbiases, group, K):
    return torch.empty((*input_ids.shape, int(K)), dtype=scales.dtype, device=w.device)


direct_register_custom_op(
    "w6_affine_embedding", _w6_affine_embedding, fake_impl=_w6_affine_embedding_fake, target_lib=strix_lib
)


# ------------------------------------------------------------------------------------------
def _moe_fp8(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    expert_map: torch.Tensor | None,
    bn: int,
    bk: int,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    T, H = x.shape
    top_k = topk_ids.shape[1]
    I = w2.shape[2]
    x = x.contiguous()
    ids = (topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)).contiguous()
    tw = (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()).contiguous()
    emap = None if expert_map is None else (expert_map if expert_map.dtype == torch.int32 else expert_map.to(torch.int32))
    inter = torch.empty((T * top_k, I), dtype=x.dtype, device=x.device)
    out = torch.empty((T, H), dtype=x.dtype, device=x.device)
    if T == 0:
        return out
    pairs = T * top_k
    down_part = torch.empty((pairs, H), dtype=torch.float32, device=x.device) if (2 <= T <= 8 and pairs <= 64) else None
    _C.moe_fp8(x.data_ptr(), x.stride(0), ids.data_ptr(), tw.data_ptr(), _ptr(emap), T, top_k, w13.data_ptr(),
               s13.data_ptr(), w2.data_ptr(), s2.data_ptr(), bn, bk, inter.data_ptr(), out.data_ptr(), H, I, H,
               x.dtype == torch.bfloat16, _stream(), float(swiglu_limit), _ptr(down_part))
    return out


def _moe_fp8_fake(x, topk_weights, topk_ids, w13, s13, w2, s2, expert_map, bn, bk, swiglu_limit=0.0):
    return torch.empty_like(x)


direct_register_custom_op("moe_fp8", _moe_fp8, fake_impl=_moe_fp8_fake, target_lib=strix_lib)


# ------------------------------------------------------------------------------------------
# Grouped MoE prefill: WMMA with in-register dequant (csrc/kernels/moe_wmma.hip).
MOE_WMMA_CFG = int(os.environ.get("VLLM_STRIX_MOE_WMMA_CFG", "-1"))
MOE_WMMA = os.environ.get("VLLM_STRIX_MOE_WMMA", "1") != "0"
MX_GU_CFG = int(os.environ.get("VLLM_STRIX_MX_GU_CFG", "1"))  # gate_up tile for MXFP4 (1 = 64x128x64)
MX_DN_CFG = int(os.environ.get("VLLM_STRIX_MX_DN_CFG", "0"))  # down tile for short-K MXFP4 (0 = 64x128x32)
MOE_SPLIT = os.environ.get("VLLM_STRIX_MOE_SPLIT", "0") == "1"  # neutral on uniform routes (17.10 vs 17.16 ms at 2K)


def moe_wmma_cfg(T: int, top_k: int, num_experts: int, kgran: int) -> int:
    """Tile config for a batch: kgran is the largest K step the quantisation groups allow (32 or 64)."""
    if MOE_WMMA_CFG >= 0:
        return MOE_WMMA_CFG
    tpe = T * top_k / max(1, num_experts)
    if kgran % 64 == 0:
        return 5 if tpe < 24 else (1 if tpe < 96 else 3)
    return 0  # K only a multiple of 32: 64x128x32 measured best for MXFP4 at 2K and 8K (12.6 TF vs 10.8 cfg 3)


# Opt-in rotated W4A4 (IU4xIU4 WMMA) MXFP4 MoE prefill (derived from Strix Engine / Kirei, Apache-2.0):
#   0 / off (default): exact BF16 WMMA (moe_wmma)
#   gate_up: W4A4 for gate_up + exact BF16 WMMA for down (matches Kirei #1548 L:down fallback)
#   1 / all: W4A4 for both gate_up and down
MOE_W4A4 = os.environ.get("VLLM_STRIX_MOE_W4A4", "0").strip().lower()
MOE_W4A4_MIN_T = int(os.environ.get("VLLM_STRIX_MOE_W4A4_MIN_T", "256"))
MOE_W4A4_CACHE = os.environ.get("VLLM_STRIX_MOE_W4A4_CACHE", "0") == "1"
_w4a4_w_scratch: dict[tuple[torch.device, int], torch.Tensor] = {}
_w4a4_w_cache: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _w4a4_get_weight_scratch(code_bytes: int, step_floats: int, device: torch.device):
    """Single reusable scratch buffer for rotated W4A4 expert codes + steps (avoids per-layer allocs)."""
    buf = _w4a4_w_scratch.get((device, 0))
    if buf is None or buf.numel() < code_bytes:
        buf = torch.empty((code_bytes,), dtype=torch.uint8, device=device)
        _w4a4_w_scratch[(device, 0)] = buf
    sbuf = _w4a4_w_scratch.get((device, 1))
    if sbuf is None or sbuf.numel() < step_floats:
        sbuf = torch.empty((step_floats,), dtype=torch.float32, device=device)
        _w4a4_w_scratch[(device, 1)] = sbuf
    return buf, sbuf


def _w4a4_quantise_bf16(x: torch.Tensor, s: int):
    rows, K_real = x.shape
    K_pad = ((K_real + 127) // 128) * 128
    codes = torch.empty((rows, K_pad // 2), dtype=torch.uint8, device=x.device)
    u_out = torch.empty((rows, K_pad // 128), dtype=torch.uint32, device=x.device)
    base = torch.empty((rows,), dtype=torch.float32, device=x.device)
    _C.moe_w4a4_quantise_bf16(x.data_ptr(), x.stride(0), codes.data_ptr(), u_out.data_ptr(),
                              base.data_ptr(), rows, K_real, s)
    return codes, u_out, base


def _w4a4_encode_weights(w: torch.Tensor, sc: torch.Tensor, E: int, N: int, K_real: int, s: int):
    K_pad = ((K_real + 127) // 128) * 128
    code_bytes = E * N * (K_pad // 2)
    step_floats = E * N * (K_pad // 128)
    if MOE_W4A4_CACHE:
        key = (w.data_ptr(), N, K_real)
        hit = _w4a4_w_cache.get(key)
        if hit is not None:
            return hit
        w_codes = torch.empty((code_bytes,), dtype=torch.uint8, device=w.device)
        w_steps = torch.empty((step_floats,), dtype=torch.float32, device=w.device)
        _C.moe_w4a4_encode_mxfp4(w.data_ptr(), sc.data_ptr(), w_codes.data_ptr(), w_steps.data_ptr(),
                                 E, N, K_real, s)
        _w4a4_w_cache[key] = (w_codes, w_steps)
        return w_codes, w_steps
    w_codes, w_steps = _w4a4_get_weight_scratch(code_bytes, step_floats, w.device)
    _C.moe_w4a4_encode_mxfp4(w.data_ptr(), sc.data_ptr(), w_codes.data_ptr(), w_steps.data_ptr(),
                             E, N, K_real, s)
    return w_codes, w_steps


def _moe_wmma(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    z13: torch.Tensor | None,
    w2: torch.Tensor,
    s2: torch.Tensor,
    z2: torch.Tensor | None,
    expert_map: torch.Tensor | None,
    global_num_experts: int,
    bfmt: int,
    zmode: int,
    group: int,
    bn: int,
    bk: int,
    cfg: int,
    w13_hi: torch.Tensor | None = None,
    w2_hi: torch.Tensor | None = None,
    w13_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    swiglu_limit: float = 0.0,
    situ_beta: float = 0.0,
    situ_linear_beta: float = 0.0,
    non_gated: bool = False,
) -> torch.Tensor:
    """bfmt 0: int4 NK4 (w13 [E][2I][H/2]); 1: fp8 block (w13 [E][2I][H]); 2: int8 per-channel;
    3: int3 NK3 (w13 = low plane [E][2I][H/4], w13_hi = high plane [E][2I][H/8], u8 zeros per group);
    4: int3 NK3 with a float bias per group (MLX affine, w13_bias / w2_bias), zeros unused.
    5: MXFP4 (E2M1 [E][N][K/2] + uint8 E8M0 [E][N][K/32], group 32); swiglu_limit > 0 clamps like DeepSeek.
    non_gated: w13 is [E][I][H/2] with clamped squared-ReLU (Mistral 5 NemoChonk).
    cfg: tile configuration (csrc/kernels/moe_wmma.hip), -1 = pick from the batch."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    T, H = x.shape
    top_k = topk_ids.shape[1]
    E = w13.shape[0]
    N13 = w13.shape[1]
    I = N13 if non_gated else (N13 // 2)
    if bfmt in (3, 4):  # w2 low plane [E][H][I/4]
        assert w13_hi is not None and w2_hi is not None
    if bfmt in (4, 7):
        assert w13_bias is not None and w2_bias is not None
    x = x.contiguous()
    bf16 = x.dtype == torch.bfloat16
    num_align = E if expert_map is None else global_num_experts
    kgran = group if bfmt in (0, 3, 4, 7) else (bk if bfmt == 1 else 64)
    if H % 64 or I % 64:
        kgran = 32
    nv = T * top_k
    s = _stream()
    bf16 = x.dtype == torch.bfloat16
    c1 = torch.empty((nv, N13), dtype=x.dtype, device=x.device)
    inter = c1 if non_gated else torch.empty((nv, I), dtype=x.dtype, device=x.device)
    tw = (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()).contiguous()
    c3 = torch.empty((nv, H), dtype=x.dtype, device=x.device)
    ids32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    ids32 = ids32.contiguous()
    use_split = cfg < 0 and MOE_WMMA_CFG < 0 and MOE_SPLIT and kgran % 64 == 0 and nv >= 96 * num_align
    tail_cfg = 5
    if use_split:
        # full 128-row tiles (cfg 3) + 32-row tails (cfg 5): no expert pays for a nearly empty 128-row tile
        emap = None if expert_map is None else (expert_map if expert_map.dtype == torch.int32 else expert_map.to(torch.int32))
        cap_tail = E * 64 + nv + 32
        cap_full = nv + E * 128
        s_full = torch.empty(cap_full, dtype=torch.int32, device=x.device)
        e_full = torch.empty(cap_full // 128 + 1, dtype=torch.int32, device=x.device)
        s_tail = torch.empty(cap_tail, dtype=torch.int32, device=x.device)
        e_tail = torch.empty(cap_tail // 32 + 1, dtype=torch.int32, device=x.device)
        ntps = torch.empty(2, dtype=torch.int32, device=x.device)
        _C.moe_align_split(ids32.data_ptr(), nv, E, _ptr(emap), s_full.data_ptr(), e_full.data_ptr(), ntps.data_ptr(),
                           s_tail.data_ptr(), e_tail.data_ptr(), ntps.data_ptr() + 4, cap_tail, cap_full, s)
        plans = ((s_full, e_full, ntps.data_ptr(), cap_full // 128, 3),
                 (s_tail, e_tail, ntps.data_ptr() + 4, cap_tail // 32, tail_cfg))
    else:
        if cfg < 0:
            cfg = moe_wmma_cfg(T, top_k, num_align, kgran)
        bm = _C.moe_wmma_bm(cfg)
        sorted_ids, expert_ids, ntp = moe_align_block_size(topk_ids, bm, num_align, expert_map)
        sorted_ids = sorted_ids.to(torch.int32) if sorted_ids.dtype != torch.int32 else sorted_ids
        expert_ids = expert_ids.to(torch.int32) if expert_ids.dtype != torch.int32 else expert_ids
        ntp = ntp.to(torch.int32) if ntp.dtype != torch.int32 else ntp
        plans = ((sorted_ids, expert_ids, ntp.data_ptr(), sorted_ids.numel() // bm, cfg),)
    w4a4_gu = (bfmt == 5 and bf16 and T >= MOE_W4A4_MIN_T and MOE_W4A4 in ("1", "all", "gate_up")
               and N13 % 16 == 0 and H % 32 == 0 and H <= 24576)
    w4a4_dn = (bfmt == 5 and bf16 and T >= MOE_W4A4_MIN_T and MOE_W4A4 in ("1", "all")
               and H % 16 == 0 and I % 32 == 0 and I <= 24576)
    if w4a4_gu:
        a_codes, a_u, a_base = _w4a4_quantise_bf16(x, s)
        w_codes, w_steps = _w4a4_encode_weights(w13, s13, E, N13, H, s)
        for sid, eid, ntp_ptr, blocks, c in plans:
            bm_p = _C.moe_wmma_bm(c)
            _C.moe_w4a4_mxfp4(a_codes.data_ptr(), a_u.data_ptr(), a_base.data_ptr(),
                              sid.data_ptr(), eid.data_ptr(), ntp_ptr, blocks, nv, top_k,
                              w_codes.data_ptr(), w_steps.data_ptr(), 0, c1.data_ptr(), c1.stride(0), N13, H, bm_p, s)
    else:
        for sid, eid, ntp_ptr, blocks, c in plans:
            # bfmt 5: gate_up's K = H (multiple of 64) can take the BK 64 tile with the same 64-row alignment
            cg = MX_GU_CFG if (bfmt == 5 and c == 0 and H % 64 == 0) else c
            _C.moe_wmma(x.data_ptr(), x.stride(0), sid.data_ptr(), eid.data_ptr(), ntp_ptr, blocks, nv, top_k,
                        w13.data_ptr(), s13.data_ptr(), _ptr(z13), bfmt, zmode, group, bn, bk, 0, c1.data_ptr(),
                        c1.stride(0), N13, H, bf16, cg, s, _ptr(w13_hi), _ptr(w13_bias))
    if non_gated:
        if bf16:
            _C.clamped_relu2(c1.data_ptr(), inter.data_ptr(), nv, I, swiglu_limit, s)
        else:
            clamped = (swiglu_limit * torch.tanh(c1.float() / swiglu_limit)).to(c1.dtype) if swiglu_limit > 0 else c1
            inter.copy_(torch.nn.functional.relu(clamped).square())
    elif situ_beta > 0:
        torch.ops._C.situ_and_mul(inter, c1, float(situ_beta), -1.0 if situ_linear_beta <= 0 else float(situ_linear_beta))
    elif swiglu_limit != 0 and bf16:  # >0: DeepSeek pre-SiLU clamp; <0: SwigluStep post-SiLU clamp
        _C.swiglu_clamp(c1.data_ptr(), inter.data_ptr(), nv, I, swiglu_limit, s)
    else:
        torch.ops._C.silu_and_mul(inter, c1)
    if w4a4_dn:
        h_codes, h_u, h_base = _w4a4_quantise_bf16(inter, s)
        w_codes, w_steps = _w4a4_encode_weights(w2, s2, E, H, I, s)
        for sid, eid, ntp_ptr, blocks, c in plans:
            bm_p = _C.moe_wmma_bm(c)
            _C.moe_w4a4_mxfp4(h_codes.data_ptr(), h_u.data_ptr(), h_base.data_ptr(),
                              sid.data_ptr(), eid.data_ptr(), ntp_ptr, blocks, nv, 1,
                              w_codes.data_ptr(), w_steps.data_ptr(), tw.data_ptr(), c3.data_ptr(), c3.stride(0), H, I, bm_p, s)
    else:
        for sid, eid, ntp_ptr, blocks, c in plans:
            # bfmt 5: short-K down_proj (I <= 1536, e.g. DS41 symmetric I=1152, LingSante I=384/640)
            # runs 1.03-1.53x faster on BK=32 (cfg 0) than BK=64 (cfg 1) with the same BM=64 alignment.
            cd = MX_DN_CFG if (bfmt == 5 and c == 1 and I <= 1536 and MOE_WMMA_CFG < 0) else c
            _C.moe_wmma(inter.data_ptr(), inter.stride(0), sid.data_ptr(), eid.data_ptr(), ntp_ptr, blocks, nv, 1,
                        w2.data_ptr(), s2.data_ptr(), _ptr(z2), bfmt, zmode, group, bn, bk, tw.data_ptr(), c3.data_ptr(),
                        c3.stride(0), H, I, bf16, cd, s, _ptr(w2_hi), _ptr(w2_bias))
    if bf16 and H % 8 == 0:
        out = torch.empty((T, H), dtype=x.dtype, device=x.device)
        _C.moe_combine_bf16(c3.data_ptr(), out.data_ptr(), T, top_k, H, s)
        return out
    return c3.view(T, top_k, H).sum(dim=1, dtype=torch.float32).to(x.dtype)


def _moe_wmma_fake(x, topk_weights, topk_ids, w13, s13, z13, w2, s2, z2, expert_map, global_num_experts, bfmt, zmode,
                   group, bn, bk, cfg, w13_hi=None, w2_hi=None, w13_bias=None, w2_bias=None, swiglu_limit=0.0,
                   situ_beta=0.0, situ_linear_beta=0.0, non_gated=False):
    return torch.empty_like(x)


direct_register_custom_op("moe_wmma", _moe_wmma, fake_impl=_moe_wmma_fake, target_lib=strix_lib)


# ------------------------------------------------------------------------------------------
# 3-bit (NK3) MoE decode (csrc/kernels/w3.hip).
def _moe_w3(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    lo13: torch.Tensor,
    hi13: torch.Tensor,
    s13: torch.Tensor,
    z13: torch.Tensor,
    lo2: torch.Tensor,
    hi2: torch.Tensor,
    s2: torch.Tensor,
    z2: torch.Tensor | None,
    expert_map: torch.Tensor | None,
    group: int,
    b13: torch.Tensor | None = None,
    b2: torch.Tensor | None = None,
) -> torch.Tensor:
    """z13/z2: u8 zero points (NK3), or None with b13/b2 float biases (MLX affine)."""
    T, H = x.shape
    top_k = topk_ids.shape[1]
    I = lo2.shape[2] * 4
    x = x.contiguous()
    ids = (topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)).contiguous()
    tw = (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()).contiguous()
    emap = None if expert_map is None else (expert_map if expert_map.dtype == torch.int32 else expert_map.to(torch.int32))
    inter = torch.empty((T * top_k, I), dtype=x.dtype, device=x.device)
    out = torch.empty((T, H), dtype=x.dtype, device=x.device)
    if T == 0:
        return out
    _C.moe_w3(x.data_ptr(), x.stride(0), ids.data_ptr(), tw.data_ptr(), _ptr(emap), T, top_k, lo13.data_ptr(),
              hi13.data_ptr(), s13.data_ptr(), _ptr(z13), lo2.data_ptr(), hi2.data_ptr(), s2.data_ptr(),
              _ptr(z2), inter.data_ptr(), out.data_ptr(), H, I, H, group, x.dtype == torch.bfloat16, _stream(),
              b13=_ptr(b13), b2=_ptr(b2))
    return out


def _moe_w3_fake(x, topk_weights, topk_ids, lo13, hi13, s13, z13, lo2, hi2, s2, z2, expert_map, group, b13=None,
                 b2=None):
    return torch.empty_like(x)


direct_register_custom_op("moe_w3", _moe_w3, fake_impl=_moe_w3_fake, target_lib=strix_lib)


# ---------------------------------------------------------------------------------------------
# MXFP4 routed experts (DeepSeek-V4.1): E2M1 weights [E][N][K/2] + E8M0 scales [E][N][K/32].
MX_MAX_T = int(os.environ.get("VLLM_STRIX_MX_MAX_T", "64"))
MX_WMMA = os.environ.get("VLLM_STRIX_MX_WMMA", "1") == "1"
MX_DEDUP = os.environ.get("VLLM_STRIX_MX_DEDUP", "1") == "1"


def _mx_dequant(w: torch.Tensor, s: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    N, K = w.shape[0], w.shape[1] * 2
    out = torch.empty((N, K), dtype=dtype, device=w.device)
    _C.mx_dequant(w.data_ptr(), s.data_ptr(), N, K, out.data_ptr(), dtype == torch.bfloat16, _stream())
    return out


def _moe_mxfp4(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    expert_map: torch.Tensor | None,
    limit: float,
    situ_beta: float = 0.0,
    situ_linear_beta: float = 0.0,
    non_gated: bool = False,
) -> torch.Tensor:
    T, H = x.shape
    top_k = topk_ids.shape[1]
    I = w2.shape[2] * 2
    x = x.contiguous()
    ids = (topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)).contiguous()
    tw = (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()).contiguous()
    emap = None
    if expert_map is not None:
        emap = expert_map if expert_map.dtype == torch.int32 else expert_map.to(torch.int32)
    bf = x.dtype == torch.bfloat16
    if T <= MX_MAX_T:
        out = torch.empty((T, H), dtype=x.dtype, device=x.device)
        if T == 0:
            return out
        inter = torch.empty((T * top_k, I), dtype=torch.float16, device=x.device)
        dp = (torch.empty((T * top_k, H), dtype=torch.float32, device=x.device)
              if (MX_DEDUP and 2 <= T <= 8 and T * top_k <= 128) else None)
        _C.moe_mxfp4(x.data_ptr(), x.stride(0), bf, ids.data_ptr(), tw.data_ptr(), _ptr(emap), T, top_k,
                     w13.data_ptr(), s13.data_ptr(), w2.data_ptr(), s2.data_ptr(), inter.data_ptr(), out.data_ptr(),
                     out.stride(0), 1 if bf else 0, I, H, limit, bf, _stream(), _ptr(dp), situ_beta, situ_linear_beta,
                     non_gated)
        return out
    if MX_WMMA:  # prefill: grouped WMMA GEMM, E2M1 widened in registers, E8M0 per 32 folded into f32
        return torch.ops.strix.moe_wmma(x, tw, ids, w13, s13, None, w2, s2, None, emap,
                                        w13.shape[0] if emap is None else emap.numel(), 5, 0, 32, 0, 0, -1,
                                        None, None, None, None, limit, situ_beta, situ_linear_beta, non_gated)
    # Reference fallback (VLLM_STRIX_MX_WMMA=0): per active expert, dequantise to the model dtype and run the
    # two GEMMs with the reference rounding points.
    out = torch.zeros((T, H), dtype=torch.float32, device=x.device)
    flat = ids.view(-1).long()
    if emap is not None:
        flat = torch.where(flat >= 0, emap.long()[flat.clamp_min(0)], flat)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat.clamp_min(0)[flat >= 0], minlength=w13.shape[0]).tolist()
    start = int((flat < 0).sum())
    for e, n in enumerate(counts):
        if n == 0:
            continue
        sel = order[start:start + n]
        start += n
        tok = sel // top_k
        gu = x[tok] @ _mx_dequant(w13[e], s13[e], x.dtype).t()
        if non_gated:
            clamped = (limit * torch.tanh(gu.float() / limit)).to(x.dtype) if limit > 0 else gu
            a = (torch.nn.functional.relu(clamped).square().float() * tw.view(-1)[sel].unsqueeze(1)).to(x.dtype)
        else:
            g = gu[:, :I].float()
            u = gu[:, I:].float()
            if situ_beta > 0:
                gf = situ_beta * torch.tanh(g / situ_beta) * torch.sigmoid(g)
                uf = situ_linear_beta * torch.tanh(u / situ_linear_beta) if situ_linear_beta > 0 else u
                a = (gf * uf * tw.view(-1)[sel].unsqueeze(1)).to(x.dtype)
            elif limit < 0:
                L = -limit
                a = (torch.nn.functional.silu(g).clamp(max=L) * u.clamp(-L, L) * tw.view(-1)[sel].unsqueeze(1)).to(x.dtype)
            else:
                if limit > 0:
                    u = u.clamp(-limit, limit)
                    g = g.clamp(max=limit)
                a = (torch.nn.functional.silu(g) * u * tw.view(-1)[sel].unsqueeze(1)).to(x.dtype)
        out.index_add_(0, tok, (a @ _mx_dequant(w2[e], s2[e], x.dtype).t()).float())
    return out.to(x.dtype)


def _moe_mxfp4_fake(x, topk_weights, topk_ids, w13, s13, w2, s2, expert_map, limit, situ_beta=0.0,
                    situ_linear_beta=0.0, non_gated=False):
    return torch.empty_like(x)


direct_register_custom_op("moe_mxfp4", _moe_mxfp4, fake_impl=_moe_mxfp4_fake, target_lib=strix_lib)


# ---------------------------------------------------------------------------------------------
# NVFP4 routed experts (Inkling 2, MiniMax-M3.1, Qwen4): E2M1 [E][N][K/2] + FP8-E4M3FN [E][N][K/16] + f32 [E].
# Dedup GEMV covers T <= 8 (BS=1 DFlash2/DSpark); for T > 8 (BS >= 2) moe_wmma is 1.25-4.35x faster.
NVFP4_MAX_T = int(os.environ.get("VLLM_STRIX_NVFP4_MAX_T", "8"))
NVFP4_WMMA = os.environ.get("VLLM_STRIX_NVFP4_WMMA", "1") == "1"
NVFP4_DEDUP = os.environ.get("VLLM_STRIX_NVFP4_DEDUP", "1") == "1"


def _nvfp4_dequant(
    w: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor | None,
    rows_per_expert: int,
    bf16: bool,
) -> torch.Tensor:
    N, K = w.shape[0], w.shape[1] * 2
    out = torch.empty((N, K), dtype=torch.bfloat16 if bf16 else torch.float16, device=w.device)
    gs_f32 = None if gs is None else (gs if gs.dtype == torch.float32 else gs.float()).contiguous()
    _C.nvfp4_dequant(w.contiguous().data_ptr(), s.contiguous().view(torch.uint8).data_ptr(), _ptr(gs_f32),
                     rows_per_expert, N, K, out.data_ptr(), bf16, _stream())
    return out


def _nvfp4_dequant_fake(w, s, gs, rows_per_expert, bf16):
    return torch.empty((w.shape[0], w.shape[1] * 2), dtype=torch.bfloat16 if bf16 else torch.float16, device=w.device)


direct_register_custom_op("nvfp4_dequant", _nvfp4_dequant, fake_impl=_nvfp4_dequant_fake, target_lib=strix_lib)


def _moe_nvfp4(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    gs13: torch.Tensor | None,
    w2: torch.Tensor,
    s2: torch.Tensor,
    gs2: torch.Tensor | None,
    expert_map: torch.Tensor | None,
    gate_cap: float,
    up_cap: float,
    interleaved_gu: bool,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    T, H = x.shape
    top_k = topk_ids.shape[1]
    I = w2.shape[2] * 2
    x = x.contiguous()
    ids = (topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)).contiguous()
    tw = (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()).contiguous()
    emap = None if expert_map is None else (expert_map if expert_map.dtype == torch.int32 else expert_map.to(torch.int32))
    gs13_f = None if gs13 is None else (gs13 if gs13.dtype == torch.float32 else gs13.float()).contiguous()
    gs2_f = None if gs2 is None else (gs2 if gs2.dtype == torch.float32 else gs2.float()).contiguous()
    s13_u8 = s13.view(torch.uint8)
    s2_u8 = s2.view(torch.uint8)
    bf = x.dtype == torch.bfloat16
    if T == 0:
        return torch.empty((0, H), dtype=x.dtype, device=x.device)
    if T <= NVFP4_MAX_T:
        out = torch.empty((T, H), dtype=x.dtype, device=x.device)
        xf16 = torch.empty((T, H), dtype=torch.float16, device=x.device) if bf else None
        inter = torch.empty((T * top_k, I), dtype=torch.float16, device=x.device)
        dp = (torch.empty((T * top_k, H), dtype=torch.float32, device=x.device)
              if (NVFP4_DEDUP and 2 <= T <= 8 and T * top_k <= 64) else None)
        _C.moe_nvfp4(x.data_ptr(), x.stride(0), bf, _ptr(xf16), ids.data_ptr(), tw.data_ptr(), _ptr(emap), T, top_k,
                     w13.data_ptr(), s13_u8.data_ptr(), _ptr(gs13_f), w2.data_ptr(), s2_u8.data_ptr(), _ptr(gs2_f),
                     inter.data_ptr(), _ptr(dp), out.data_ptr(), out.stride(0), 1 if bf else 0, I, H, gate_cap, up_cap,
                     interleaved_gu, bf, _stream(), float(swiglu_limit))
        return out
    if NVFP4_WMMA and bf:
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

        E = w13.shape[0]
        N13 = w13.shape[1]
        num_align = E if emap is None else emap.numel()
        kgran = 64 if (H % 64 == 0 and I % 64 == 0) else 32
        cfg = moe_wmma_cfg(T, top_k, num_align, kgran)
        bm = _C.moe_wmma_bm(cfg)
        sorted_ids, expert_ids, ntp = moe_align_block_size(ids, bm, num_align, emap)
        sorted_ids = sorted_ids.to(torch.int32) if sorted_ids.dtype != torch.int32 else sorted_ids
        expert_ids = expert_ids.to(torch.int32) if expert_ids.dtype != torch.int32 else expert_ids
        ntp = ntp.to(torch.int32) if ntp.dtype != torch.int32 else ntp
        nv = T * top_k
        blocks = sorted_ids.numel() // bm
        s = _stream()
        c1 = torch.empty((nv, N13), dtype=x.dtype, device=x.device)
        cg = MX_GU_CFG if (cfg == 0 and H % 64 == 0) else cfg
        _C.moe_wmma(x.data_ptr(), x.stride(0), sorted_ids.data_ptr(), expert_ids.data_ptr(), ntp.data_ptr(), blocks,
                    nv, top_k, w13.data_ptr(), s13_u8.data_ptr(), 0, 6, 0, 16, 0, 0, 0, c1.data_ptr(), c1.stride(0),
                    N13, H, True, cg, s, 0, _ptr(gs13_f))
        if not interleaved_gu and gate_cap == 0.0 and up_cap == 0.0:
            inter = torch.empty((nv, I), dtype=x.dtype, device=x.device)
            if swiglu_limit > 0.0:
                _C.swiglu_clamp(c1.data_ptr(), inter.data_ptr(), nv, I, float(swiglu_limit), s)
            else:
                torch.ops._C.silu_and_mul(inter, c1)
            tw_w2 = tw.data_ptr()
        else:
            g = (c1[:, 0::2] if interleaved_gu else c1[:, :I]).float()
            u = (c1[:, 1::2] if interleaved_gu else c1[:, I:]).float()
            if swiglu_limit > 0.0:
                g = g.clamp(max=swiglu_limit)
                u = u.clamp(-swiglu_limit, swiglu_limit)
                inter = ((torch.nn.functional.silu(g) * u) * tw.view(-1, 1)).to(x.dtype).contiguous()
            else:
                sig = torch.sigmoid(g)
                if gate_cap > 0.0:
                    g = gate_cap * torch.tanh(g / gate_cap)
                if up_cap > 0.0:
                    u = up_cap * torch.tanh(u / up_cap)
                inter = (((g * sig) * u) * tw.view(-1, 1)).to(x.dtype).contiguous()
            tw_w2 = 0
        c3 = torch.empty((nv, H), dtype=x.dtype, device=x.device)
        _C.moe_wmma(inter.data_ptr(), inter.stride(0), sorted_ids.data_ptr(), expert_ids.data_ptr(), ntp.data_ptr(),
                    blocks, nv, 1, w2.data_ptr(), s2_u8.data_ptr(), 0, 6, 0, 16, 0, 0, tw_w2, c3.data_ptr(),
                    c3.stride(0), H, I, True, cfg, s, 0, _ptr(gs2_f))
        if H % 8 == 0:
            out = torch.empty((T, H), dtype=x.dtype, device=x.device)
            _C.moe_combine_bf16(c3.data_ptr(), out.data_ptr(), T, top_k, H, s)
            return out
        return c3.view(T, top_k, H).sum(dim=1, dtype=torch.float32).to(x.dtype)
    # Reference fallback
    out = torch.zeros((T, H), dtype=torch.float32, device=x.device)
    flat = ids.view(-1).long()
    if emap is not None:
        flat = torch.where(flat >= 0, emap.long()[flat.clamp_min(0)], flat)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat.clamp_min(0)[flat >= 0], minlength=w13.shape[0]).tolist()
    start = int((flat < 0).sum())
    for e, n in enumerate(counts):
        if n == 0:
            continue
        sel = order[start:start + n]
        start += n
        tok = sel // top_k
        g13 = None if gs13_f is None else gs13_f[e:e + 1]
        g2 = None if gs2_f is None else gs2_f[e:e + 1]
        gu = x[tok] @ _nvfp4_dequant(w13[e], s13_u8[e], g13, 0, bf).t()
        g = (gu[:, 0::2] if interleaved_gu else gu[:, :I]).float()
        u = (gu[:, 1::2] if interleaved_gu else gu[:, I:]).float()
        if swiglu_limit > 0.0:
            g = g.clamp(max=swiglu_limit)
            u = u.clamp(-swiglu_limit, swiglu_limit)
            a = ((torch.nn.functional.silu(g) * u) * tw.view(-1)[sel].unsqueeze(1)).to(x.dtype)
        else:
            sig = torch.sigmoid(g)
            if gate_cap > 0.0:
                g = gate_cap * torch.tanh(g / gate_cap)
            if up_cap > 0.0:
                u = up_cap * torch.tanh(u / up_cap)
            a = (((g * sig) * u) * tw.view(-1)[sel].unsqueeze(1)).to(x.dtype)
        out.index_add_(0, tok, (a @ _nvfp4_dequant(w2[e], s2_u8[e], g2, 0, bf).t()).float())
    return out.to(x.dtype)


def _moe_nvfp4_fake(x, topk_weights, topk_ids, w13, s13, gs13, w2, s2, gs2, expert_map, gate_cap, up_cap,
                    interleaved_gu, swiglu_limit=0.0):
    return torch.empty_like(x)


direct_register_custom_op("moe_nvfp4", _moe_nvfp4, fake_impl=_moe_nvfp4_fake, target_lib=strix_lib)


# ---------------------------------------------------------------------------------------------
# Native lossless BF16 routed experts (Qwen4-35B-A3B BF16, etc.):
# Decode / DFlash2 verify (T <= BF16_MOE_MAX_T) uses 64/128-pair dedup v_dot2_f32_bf16;
# Prefill (T > BF16_MOE_MAX_T) uses moe_wmma bfmt=8 (direct 16-byte BF16 -> LDS -> WMMA).
BF16_MOE_MAX_T = int(os.environ.get("VLLM_STRIX_MOE_BF16_MAX_T", "16"))
BF16_MOE_DEDUP = os.environ.get("VLLM_STRIX_MOE_BF16_DEDUP", "1") == "1"
BF16_MOE_WMMA = os.environ.get("VLLM_STRIX_MOE_BF16_WMMA", "1") == "1"
BF16_MOE_GU_LPR = int(os.environ.get("VLLM_STRIX_MOE_BF16_GU_LPR", "0"))
BF16_MOE_DN_LPR = int(os.environ.get("VLLM_STRIX_MOE_BF16_DN_LPR", "0"))
BF16_MOE_WMMA_CFG = int(os.environ.get("VLLM_STRIX_MOE_BF16_WMMA_CFG", "-1"))


def _moe_bf16(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    expert_map: torch.Tensor | None,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    T, H = x.shape
    top_k = topk_ids.shape[1]
    I = w2.shape[2]
    if T == 0:
        return torch.empty((0, H), dtype=x.dtype, device=x.device)
    x = x.contiguous()
    ids = (topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)).contiguous()
    tw = (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()).contiguous()
    emap = None if expert_map is None else (expert_map if expert_map.dtype == torch.int32 else expert_map.to(torch.int32))
    if w13.stride(2) == 1 and w13.stride(0) == w13.shape[1] * w13.stride(1) and (w13.stride(1) & 7) == 0:
        w13_ld = int(w13.stride(1))
    else:
        w13 = w13.contiguous()
        w13_ld = H
    if w2.stride(2) == 1 and w2.stride(0) == w2.shape[1] * w2.stride(1) and (w2.stride(1) & 7) == 0:
        w2_ld = int(w2.stride(1))
    else:
        w2 = w2.contiguous()
        w2_ld = I

    if T <= BF16_MOE_MAX_T:
        out = torch.empty((T, H), dtype=x.dtype, device=x.device)
        inter = torch.empty((T * top_k, I), dtype=x.dtype, device=x.device)
        dp = (torch.empty((T * top_k, H), dtype=torch.float32, device=x.device)
              if (BF16_MOE_DEDUP and 2 <= T <= 16 and T * top_k <= 128) else None)
        _C.moe_bf16(
            x.data_ptr(), x.stride(0), ids.data_ptr(), tw.data_ptr(), _ptr(emap), T, top_k,
            w13.data_ptr(), w13_ld, w2.data_ptr(), w2_ld, inter.data_ptr(), _ptr(dp),
            out.data_ptr(), out.stride(0), I, H, _stream(), float(swiglu_limit),
            BF16_MOE_GU_LPR, BF16_MOE_DN_LPR,
        )
        return out
    if BF16_MOE_WMMA:
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

        E = w13.shape[0]
        N13 = w13.shape[1]
        num_align = E if emap is None else emap.numel()
        kgran = 64 if (H % 64 == 0 and I % 64 == 0) else 32
        if BF16_MOE_WMMA_CFG >= 0:
            cfg = BF16_MOE_WMMA_CFG
        elif T * top_k >= 8192:
            cfg = 2  # BM=128, BN=128, BK=32, WM=4: measured 297 ms/40L @ T=4096 (1.34x vs Triton)
        else:
            cfg = moe_wmma_cfg(T, top_k, num_align, kgran)
        bm = _C.moe_wmma_bm(cfg)
        sorted_ids, expert_ids, ntp = moe_align_block_size(ids, bm, num_align, emap)
        sorted_ids = sorted_ids.to(torch.int32) if sorted_ids.dtype != torch.int32 else sorted_ids
        expert_ids = expert_ids.to(torch.int32) if expert_ids.dtype != torch.int32 else expert_ids
        ntp = ntp.to(torch.int32) if ntp.dtype != torch.int32 else ntp
        nv = T * top_k
        blocks = sorted_ids.numel() // bm
        s = _stream()
        c1 = torch.empty((nv, N13), dtype=x.dtype, device=x.device)
        _C.moe_wmma(
            x.data_ptr(), x.stride(0), sorted_ids.data_ptr(), expert_ids.data_ptr(), ntp.data_ptr(), blocks,
            nv, top_k, w13.data_ptr(), 0, 0, 8, 0, 0, 0, 0, 0, c1.data_ptr(), c1.stride(0),
            N13, H, True, cfg, s, 0, 0, w13_ld,
        )
        inter = torch.empty((nv, I), dtype=x.dtype, device=x.device)
        if swiglu_limit > 0.0:
            _C.swiglu_clamp(c1.data_ptr(), inter.data_ptr(), nv, I, float(swiglu_limit), s)
        else:
            torch.ops._C.silu_and_mul(inter, c1)
        c3 = torch.empty((nv, H), dtype=x.dtype, device=x.device)
        _C.moe_wmma(
            inter.data_ptr(), inter.stride(0), sorted_ids.data_ptr(), expert_ids.data_ptr(), ntp.data_ptr(),
            blocks, nv, 1, w2.data_ptr(), 0, 0, 8, 0, 0, 0, 0, tw.data_ptr(), c3.data_ptr(),
            c3.stride(0), H, I, True, cfg, s, 0, 0, w2_ld,
        )
        if H % 8 == 0:
            out = torch.empty((T, H), dtype=x.dtype, device=x.device)
            _C.moe_combine_bf16(c3.data_ptr(), out.data_ptr(), T, top_k, H, s)
            return out
        return c3.view(T, top_k, H).sum(dim=1, dtype=torch.float32).to(x.dtype)
    # Reference fallback
    out = torch.zeros((T, H), dtype=torch.float32, device=x.device)
    flat = ids.view(-1).long()
    if emap is not None:
        flat = torch.where(flat >= 0, emap.long()[flat.clamp_min(0)], flat)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat.clamp_min(0)[flat >= 0], minlength=w13.shape[0]).tolist()
    start = int((flat < 0).sum())
    for e, n in enumerate(counts):
        if n == 0:
            continue
        sel = order[start:start + n]
        start += n
        tok = sel // top_k
        gu = x[tok] @ w13[e].t()
        g = gu[:, :I].float()
        u = gu[:, I:].float()
        if swiglu_limit > 0.0:
            g = g.clamp(max=swiglu_limit)
            u = u.clamp(-swiglu_limit, swiglu_limit)
        a = (torch.nn.functional.silu(g) * u).to(x.dtype)
        out.index_add_(0, tok, (a @ w2[e].t()).float() * tw.view(-1)[sel].unsqueeze(1))
    return out.to(x.dtype)


def _moe_bf16_fake(x, topk_weights, topk_ids, w13, w2, expert_map, swiglu_limit=0.0):
    return torch.empty_like(x)


direct_register_custom_op("moe_bf16", _moe_bf16, fake_impl=_moe_bf16_fake, target_lib=strix_lib)


# ---------------------------------------------------------------------------------------------
# Skinny GEMV (M <= 8): small wide projections hipBLASLt handles badly at decode on gfx1151
# (DeepSeek-V4.1 mHC hc_fn 24 x 20480 fp32, MoE router 384 x 5120).
SKINNY_MAX_M = 8


def _gemv_skinny(x: torch.Tensor, w: torch.Tensor, out_bf16: bool) -> torch.Tensor:
    M, K = x.shape
    N = w.shape[0]
    x = x if x.stride(-1) == 1 else x.contiguous()
    w = w if w.stride(-1) == 1 else w.contiguous()
    splits = max(1, min(K // 256, -(-160 // N)))
    partial = None if splits == 1 else torch.empty((splits, M, N), dtype=torch.float32, device=x.device)
    out = torch.empty((M, N), dtype=torch.bfloat16 if out_bf16 else torch.float32, device=x.device)
    if M > 0:
        _C.gemv_skinny(x.data_ptr(), x.stride(0), x.dtype == torch.bfloat16, w.data_ptr(), w.dtype == torch.bfloat16,
                       M, N, K, splits, 0 if partial is None else partial.data_ptr(), out.data_ptr(), out.stride(0),
                       out_bf16, _stream(), w.stride(0))
    return out


def _gemv_skinny_fake(x, w, out_bf16):
    return torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16 if out_bf16 else torch.float32, device=x.device)


direct_register_custom_op("gemv_skinny", _gemv_skinny, fake_impl=_gemv_skinny_fake, target_lib=strix_lib)


def _gate_linear(x: torch.Tensor, w: torch.Tensor, out_bf16: bool) -> torch.Tensor:
    """MoE router linear: vectorized strix::gemv_skinny for M <= 8, fast BF16/FP32 F.linear for prefill."""
    M = x.shape[0]
    if 0 < M <= SKINNY_MAX_M and w.dtype in (torch.bfloat16, torch.float32):
        xin = x.float() if (w.dtype == torch.float32 and x.dtype != torch.float32) else x
        if xin.dtype in (torch.bfloat16, torch.float32):
            return _gemv_skinny(xin, w, out_bf16)
    if (
        not out_bf16
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and os.environ.get("VLLM_STRIX_GATE_BF16_PREFILL", "1") == "0"
    ):
        return torch.mm(x, w.t(), out_dtype=torch.float32)
    xin = x.to(w.dtype) if x.dtype != w.dtype else x
    out = torch.nn.functional.linear(xin, w)
    want = torch.bfloat16 if out_bf16 else torch.float32
    return out if out.dtype == want else out.to(want)


def _gate_linear_fake(x, w, out_bf16):
    return torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16 if out_bf16 else torch.float32, device=x.device)


direct_register_custom_op("gate_linear", _gate_linear, fake_impl=_gate_linear_fake, target_lib=strix_lib)


# ---------------------------------------------------------------------------------------------
# Fused mHC seam (DeepSeek-V4.1, hc_mult 4): post-mix + hc_fn projections + Sinkhorn + collapse + RMSNorm.
MHC_MAX_T = int(os.environ.get("VLLM_STRIX_MHC_MAX_T", "16384"))  # >64 tokens: the LDS-staged multi-token kernel
_MHC_C = 40


def _f32(t):
    return None if t is None else (t if t.dtype == torch.float32 and t.is_contiguous() else t.float().contiguous())


def _mhc_seam(residual: torch.Tensor, sub: torch.Tensor | None, post_prev: torch.Tensor | None,
              comb_prev: torch.Tensor | None, fn: torch.Tensor, pre_mix: torch.Tensor | None, hc_scale: torch.Tensor,
              hc_base: torch.Tensor, norm_w: torch.Tensor | None, rms_eps: float, pre_eps: float, sk_eps: float,
              post_mult: float, norm_eps: float, sk_iters: int, do_mix: bool, immediate: bool = False
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T, HC, H = residual.shape
    dev = residual.device
    residual = residual.contiguous()
    sub = None if sub is None else sub.contiguous()
    res_out = torch.empty_like(residual) if sub is not None else torch.empty(0, dtype=residual.dtype, device=dev)
    li = torch.empty((T, H), dtype=residual.dtype, device=dev)
    post = torch.empty((T, HC), dtype=torch.float32, device=dev)
    comb = torch.empty((T, HC, HC), dtype=torch.float32, device=dev)
    pre = torch.empty((T, HC), dtype=torch.float32, device=dev)
    part = torch.empty((_MHC_C, T, 26), dtype=torch.float32, device=dev)
    if T > 0:
        pp, cp, pm = _f32(post_prev), _f32(comb_prev), _f32(pre_mix)
        _C.mhc_seam(residual.data_ptr(), _ptr(sub), _ptr(pp), _ptr(cp), _ptr(res_out) if sub is not None else 0,
                    fn.data_ptr(), _ptr(pm), li.data_ptr(), part.data_ptr(), hc_scale.data_ptr(), hc_base.data_ptr(),
                    post.data_ptr(), comb.data_ptr(), pre.data_ptr(), _ptr(norm_w), rms_eps, pre_eps, sk_eps,
                    post_mult, norm_eps, sk_iters, T, H, _MHC_C, do_mix, _stream(), immediate)
    return res_out, post, comb, li, pre


def _mhc_seam_fake(residual, sub, post_prev, comb_prev, fn, pre_mix, hc_scale, hc_base, norm_w, rms_eps, pre_eps,
                   sk_eps, post_mult, norm_eps, sk_iters, do_mix, immediate=False):
    T, HC, H = residual.shape
    e = lambda *s, dt=torch.float32: torch.empty(s, dtype=dt, device=residual.device)  # noqa: E731
    return (torch.empty_like(residual) if sub is not None else e(0, dt=residual.dtype), e(T, HC), e(T, HC, HC),
            e(T, H, dt=residual.dtype), e(T, HC))


direct_register_custom_op("mhc_seam", _mhc_seam, fake_impl=_mhc_seam_fake, target_lib=strix_lib)


# ---------------------------------------------------------------------------------------------
# DeepSeek-V4.1 indexer: paged FP8 MQA logits (decode / spec verify), graph-capturable.
def _indexer_logits(q_fp8: torch.Tensor, kv_cache: torch.Tensor, weights: torch.Tensor, context_lens: torch.Tensor,
                    block_tables: torch.Tensor, max_model_len: int, shuffled: bool) -> torch.Tensor:
    B, next_n, H, D = q_fp8.shape
    nb, block_size = kv_cache.shape[0], kv_cache.shape[1]
    # vLLM pads each cache block to its page alignment (indexer K: 64 x 132 B rows -> 8640 B blocks), so the
    # block stride is the tensor's, not block_size * row bytes; rows inside a block are packed.
    assert kv_cache[0].is_contiguous(), "strix indexer_logits: rows inside a cache block must be packed"
    q = q_fp8.contiguous().view(torch.uint8)
    w = (weights if weights.dtype == torch.float32 else weights.float()).contiguous()
    ctx = context_lens.to(torch.int32).contiguous()
    per_row = ctx.dim() > 1 and ctx.shape[-1] == next_n and next_n > 1
    bt = block_tables.to(torch.int32)
    logits = torch.empty((B * next_n, max_model_len), dtype=torch.float32, device=q_fp8.device)
    if B > 0:
        _C.indexer_logits(q.data_ptr(), kv_cache.data_ptr(), w.data_ptr(), ctx.data_ptr(), per_row, bt.data_ptr(),
                          bt.stride(0), B, next_n, H, D, block_size, kv_cache.stride(0) * kv_cache.element_size(),
                          max_model_len, shuffled, logits.data_ptr(), _stream())
    return logits


def _indexer_logits_fake(q_fp8, kv_cache, weights, context_lens, block_tables, max_model_len, shuffled):
    B, next_n = q_fp8.shape[:2]
    return torch.empty((B * next_n, max_model_len), dtype=torch.float32, device=q_fp8.device)


direct_register_custom_op("indexer_logits", _indexer_logits, fake_impl=_indexer_logits_fake, target_lib=strix_lib)


# ---------------------------------------------------------------------------------------------
# Ragged sparse MLA (NOPE=512, ROPE=0 or 64, BF16, native sinks) with gfx1151 WMMA (sparse_mla.hip).
def _sparse_mla_bf16(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    scale: float,
    sinks: torch.Tensor | None = None,
    num_splits: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, H, D = q.shape
    assert D in (512, 576) and q.dtype == torch.bfloat16 and kv_cache.dtype == torch.bfloat16
    rope_dim = D - 512
    kv_flat = kv_cache.reshape(-1, D)
    assert kv_flat.stride(1) == 1
    q = q if q.stride(2) == 1 else q.contiguous()
    indices = (paged_kv_indices if (paged_kv_indices.dtype == torch.int32 and paged_kv_indices.is_contiguous())
               else paged_kv_indices.to(torch.int32).contiguous())
    indptr = (paged_kv_indptr if (paged_kv_indptr.dtype == torch.int32 and paged_kv_indptr.is_contiguous())
              else paged_kv_indptr.to(torch.int32).contiguous())
    sinks_f = None if sinks is None else (sinks if (sinks.dtype == torch.float32 and sinks.is_contiguous())
                                          else sinks.float().contiguous())
    out = torch.empty((T, H, 512), dtype=torch.bfloat16, device=q.device)
    lse = torch.empty((T, H), dtype=torch.float32, device=q.device)
    if T == 0:
        return out, lse
    if num_splits <= 0:
        hblocks = (H + 15) // 16
        num_splits = 1 if T * hblocks >= 64 else min(16, max(1, 64 // max(1, T * hblocks)))
    if num_splits > 1:
        part_o = torch.empty((T, num_splits, H, 512), dtype=torch.float32, device=q.device)
        part_m = torch.empty((T, num_splits, H), dtype=torch.float32, device=q.device)
        part_l = torch.empty((T, num_splits, H), dtype=torch.float32, device=q.device)
    else:
        part_o = part_m = part_l = None
    _C.sparse_mla_bf16(
        q.data_ptr(), q.stride(0), q.stride(1),
        kv_flat.data_ptr(), kv_flat.stride(0), kv_flat.shape[0],
        indices.data_ptr(), indptr.data_ptr(), _ptr(sinks_f),
        float(scale), T, H, num_splits,
        out.data_ptr(), out.stride(0), out.stride(1),
        lse.data_ptr(), lse.stride(0),
        _ptr(part_o), _ptr(part_m), _ptr(part_l),
        _stream(), rope_dim,
    )
    return out, lse


def _sparse_mla_bf16_fake(q, kv_cache, paged_kv_indices, paged_kv_indptr, scale, sinks=None, num_splits=0):
    T, H, _ = q.shape
    return (torch.empty((T, H, 512), dtype=torch.bfloat16, device=q.device),
            torch.empty((T, H), dtype=torch.float32, device=q.device))


direct_register_custom_op("sparse_mla_bf16", _sparse_mla_bf16, fake_impl=_sparse_mla_bf16_fake, target_lib=strix_lib)


def _sparse_mla_bf16_out(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    scale: float,
    out: torch.Tensor,
    sinks: torch.Tensor | None = None,
    num_splits: int = 0,
) -> None:
    """Zero-copy variant of sparse_mla_bf16 writing directly into pre-allocated `out` (no LSE)."""
    T, H, D = q.shape
    assert D in (512, 576) and q.dtype == torch.bfloat16 and kv_cache.dtype == torch.bfloat16
    assert out.dtype == torch.bfloat16 and out.shape == (T, H, 512) and out.stride(2) == 1
    rope_dim = D - 512
    kv_flat = kv_cache.reshape(-1, D)
    assert kv_flat.stride(1) == 1
    if T == 0:
        return
    q = q if q.stride(2) == 1 else q.contiguous()
    indices = (paged_kv_indices if (paged_kv_indices.dtype == torch.int32 and paged_kv_indices.is_contiguous())
               else paged_kv_indices.to(torch.int32).contiguous())
    indptr = (paged_kv_indptr if (paged_kv_indptr.dtype == torch.int32 and paged_kv_indptr.is_contiguous())
              else paged_kv_indptr.to(torch.int32).contiguous())
    sinks_f = None if sinks is None else (sinks if (sinks.dtype == torch.float32 and sinks.is_contiguous())
                                          else sinks.float().contiguous())
    if num_splits <= 0:
        hblocks = (H + 15) // 16
        num_splits = 1 if T * hblocks >= 64 else min(16, max(1, 64 // max(1, T * hblocks)))
    if num_splits > 1:
        part_o = torch.empty((T, num_splits, H, 512), dtype=torch.float32, device=q.device)
        part_m = torch.empty((T, num_splits, H), dtype=torch.float32, device=q.device)
        part_l = torch.empty((T, num_splits, H), dtype=torch.float32, device=q.device)
    else:
        part_o = part_m = part_l = None
    _C.sparse_mla_bf16(
        q.data_ptr(), q.stride(0), q.stride(1),
        kv_flat.data_ptr(), kv_flat.stride(0), kv_flat.shape[0],
        indices.data_ptr(), indptr.data_ptr(), _ptr(sinks_f),
        float(scale), T, H, num_splits,
        out.data_ptr(), out.stride(0), out.stride(1),
        0, 0,
        _ptr(part_o), _ptr(part_m), _ptr(part_l),
        _stream(), rope_dim,
    )


def _sparse_mla_bf16_out_fake(q, kv_cache, paged_kv_indices, paged_kv_indptr, scale, out, sinks=None, num_splits=0):
    return None


direct_register_custom_op(
    "sparse_mla_bf16_out",
    _sparse_mla_bf16_out,
    mutates_args=["out"],
    fake_impl=_sparse_mla_bf16_out_fake,
    target_lib=strix_lib,
)


# ---------------------------------------------------------------------------------------------
# Paged sparse GQA (HEAD_DIM=256, GROUP_SIZE<=16, BF16) with gfx1151 WMMA (qsa_gqa.hip).
def _qsa_sparse_gqa_bf16(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    num_splits: int = 0,
) -> None:
    T, H, D = q.shape
    if T == 0:
        return
    num_blocks, page_size, num_kv_heads, _ = k_cache.shape
    group_size = H // num_kv_heads
    num_reqs, page_table_width = block_table.shape
    topk = logical_indices.shape[1]
    if num_splits <= 0:
        base_progs = T * num_kv_heads
        num_splits = 1 if base_progs >= 80 else min(16, max(1, 80 // max(1, base_progs)))
        num_tiles = (topk + 15) // 16
        if num_tiles < num_splits:
            num_splits = max(1, num_tiles)
    if num_splits > 1:
        part_o = torch.empty((T, num_splits, H, 256), dtype=torch.float32, device=q.device)
        part_m = torch.empty((T, num_splits, H), dtype=torch.float32, device=q.device)
        part_l = torch.empty((T, num_splits, H), dtype=torch.float32, device=q.device)
    else:
        part_o = part_m = part_l = None
    _C.qsa_sparse_gqa_bf16(
        q.data_ptr(), q.stride(0), q.stride(1),
        k_cache.data_ptr(), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.data_ptr(), v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        logical_indices.data_ptr(), logical_indices.stride(0),
        block_table.data_ptr(), block_table.stride(0),
        token_to_req.data_ptr(),
        T, num_kv_heads, group_size,
        num_blocks, page_size, page_table_width, num_reqs, topk,
        num_splits, float(D**-0.5),
        out.data_ptr(), out.stride(0), out.stride(1),
        _ptr(part_o), _ptr(part_m), _ptr(part_l),
        _stream(),
    )


def _qsa_sparse_gqa_bf16_fake(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out, num_splits=0):
    return None


direct_register_custom_op("qsa_sparse_gqa_bf16", _qsa_sparse_gqa_bf16, mutates_args=["out"],
                          fake_impl=_qsa_sparse_gqa_bf16_fake, target_lib=strix_lib)


# ---------------------------------------------------------------------------------------------
# DeepSeek-V4.1 Engram row reader (K7): graph-capturable GPU <-> host mmap lookup + E4M3/E8M0 dequant.
_ENGRAM_READERS: list = []


def register_engram_reader(reader) -> int:
    rid = len(_ENGRAM_READERS)
    _ENGRAM_READERS.append(reader)
    return rid


def _engram_lookup(reader_id: int, table: int, indices: torch.Tensor, head_start: int,
                   out: torch.Tensor) -> None:
    T = indices.shape[0]
    if T == 0:
        return
    ids = indices if (indices.dtype == torch.int64 and indices.stride(-1) == 1) else indices.to(torch.int64).contiguous()
    assert out.dtype == torch.bfloat16 and out.stride(-1) == 1 and out.stride(1) == 256, (out.dtype, out.stride())
    _ENGRAM_READERS[reader_id].lookup(table, ids.data_ptr(), ids.stride(0), T, head_start,
                                      out.data_ptr(), out.stride(0), _stream())


def _engram_lookup_fake(reader_id: int, table: int, indices: torch.Tensor, head_start: int,
                        out: torch.Tensor) -> None:
    return None


direct_register_custom_op("engram_lookup", _engram_lookup, mutates_args=["out"],
                          fake_impl=_engram_lookup_fake, target_lib=strix_lib)


def _engram_publish(reader_id: int, table: int, indices: torch.Tensor, head_start: int, stage: torch.Tensor) -> None:
    """First half of engram_lookup: post the request (stage = the rows the matching engram_wait fills; declared
    mutated so graph capture keeps publish ordered before the wait)."""
    T = indices.shape[0]
    if T == 0:
        return
    ids = indices if (indices.dtype == torch.int64 and indices.stride(-1) == 1) else indices.to(torch.int64).contiguous()
    _ENGRAM_READERS[reader_id].publish(table, ids.data_ptr(), ids.stride(0), T, head_start, _stream())


def _engram_publish_fake(reader_id, table, indices, head_start, stage) -> None:
    return None


direct_register_custom_op("engram_publish", _engram_publish, mutates_args=["stage"],
                          fake_impl=_engram_publish_fake, target_lib=strix_lib)


def _engram_wait(reader_id: int, table: int, T: int, out: torch.Tensor) -> None:
    if T == 0:
        return
    assert out.dtype == torch.bfloat16 and out.stride(-1) == 1 and out.stride(1) == 256, (out.dtype, out.stride())
    _ENGRAM_READERS[reader_id].wait(table, T, out.data_ptr(), out.stride(0), _stream())


def _engram_wait_fake(reader_id, table, T, out) -> None:
    return None


direct_register_custom_op("engram_wait", _engram_wait, mutates_args=["out"],
                          fake_impl=_engram_wait_fake, target_lib=strix_lib)


# ------------------------------------------------------------------------------------------
# Pipelined RowParallelLinear + USB4 all-reduce for prefill overlap (M >= MIN_M, eager only).
# On decode or graph capture, runs normal single GEMM + all-reduce with zero extra overhead.
# On prefill (e.g. 4K-8K chunks), splits M into 4 micro-slices so slice i's USB4 all-reduce
# runs asynchronously on a dedicated comm stream (single-block wait, zero CU hogging) while
# slice i+1 computes its GEMM on the main stream (bit-exact, works with ROCM_SEGMENTED_ATTN).
_PIPE_COMM_STREAM: torch.cuda.Stream | None = None
_PIPE_MIN_M = int(os.environ.get("VLLM_STRIX_PREFILL_AR_PIPE_MIN_M", "2048"))
_PIPE_CHUNKS = int(os.environ.get("VLLM_STRIX_PREFILL_AR_PIPE_CHUNKS", "4"))
_PIPE_DTYPES = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}


def _pipe_ar_bf16_weight(x2: torch.Tensor, w_bf16: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor | None:
    """If prefill USB4 AR pipelining applies, execute 4-chunk overlapped GEMM+AR; else None."""
    global _PIPE_COMM_STREAM
    M = x2.shape[0]
    if M < _PIPE_MIN_M or _PIPE_CHUNKS < 2 or torch.cuda.is_current_stream_capturing():
        return None
    dt = _PIPE_DTYPES.get(x2.dtype)
    if dt is None:
        return None
    from vllm.distributed.parallel_state import get_tp_group

    tp = get_tp_group()
    comm = getattr(tp, "device_communicator", None)
    ch = getattr(comm, "_usb4", None)
    if ch is None:
        return None
    cur = torch.cuda.current_stream(x2.device)
    if _PIPE_COMM_STREAM is None:
        _PIPE_COMM_STREAM = torch.cuda.Stream(device=x2.device)
    cstream = _PIPE_COMM_STREAM
    # Ensure comm stream sees any prior collective that ran on another stream.
    prev = getattr(comm, "_last_stream", None)
    if prev is not None and prev.cuda_stream != cur.cuda_stream:
        cur.wait_stream(prev)
    N = w_bf16.shape[0]
    out = torch.empty((M, N), dtype=x2.dtype, device=x2.device)
    out.record_stream(cstream)
    chunks = _PIPE_CHUNKS
    step = (M + chunks - 1) // chunks
    keep_alive: list[torch.Tensor] = []
    for c in range(chunks):
        r0 = c * step
        if r0 >= M:
            break
        r1 = min(M, r0 + step)
        yc = torch.nn.functional.linear(x2[r0:r1], w_bf16, bias).contiguous()
        ev = torch.cuda.Event()
        ev.record(cur)
        cstream.wait_event(ev)
        yc.record_stream(cstream)
        keep_alive.append(yc)
        ch.all_reduce(
            out[r0:r1].data_ptr(), yc.data_ptr(), yc.numel(), dt, cstream.cuda_stream, True
        )
    cur.wait_stream(cstream)
    comm._last_stream = cur
    del keep_alive
    return out


def _row_bf16_ar(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    K = x.shape[-1]
    N = w.shape[0]
    x2 = x.reshape(-1, K)
    piped = _pipe_ar_bf16_weight(x2, w, bias)
    if piped is not None:
        return piped.reshape(x.shape[:-1] + (N,))
    from vllm.distributed import tensor_model_parallel_all_reduce

    y = torch.nn.functional.linear(x2, w, bias)
    return tensor_model_parallel_all_reduce(y).reshape(x.shape[:-1] + (N,))


def _row_bf16_ar_fake(x, w, bias):
    return torch.empty(x.shape[:-1] + (w.shape[0],), dtype=x.dtype, device=x.device)


direct_register_custom_op("row_bf16_ar", _row_bf16_ar, fake_impl=_row_bf16_ar_fake, target_lib=strix_lib)


def _row_w8_ar(
    x: torch.Tensor, w: torch.Tensor, fmt: int, scale: torch.Tensor, smode: int, bn: int, bk: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    K = x.shape[-1]
    N = w.shape[0]
    x2 = x.reshape(-1, K)
    if x2.shape[0] >= _PIPE_MIN_M and not torch.cuda.is_current_stream_capturing():
        bf16 = x.dtype == torch.bfloat16
        wd = _get_w8_scratch(N, K, x.dtype, x.device)
        _C.w8_dequant(w.data_ptr(), fmt, scale.data_ptr(), smode, bn, bk, wd.data_ptr(), N, K, bf16, _stream(), w.stride(0))
        piped = _pipe_ar_bf16_weight(x2, wd, bias)
        if piped is not None:
            return piped.reshape(x.shape[:-1] + (N,))
    from vllm.distributed import tensor_model_parallel_all_reduce

    y = _w8_linear(x, w, fmt, scale, smode, bn, bk, bias)
    return tensor_model_parallel_all_reduce(y)


def _row_w8_ar_fake(x, w, fmt, scale, smode, bn, bk, bias):
    return torch.empty(x.shape[:-1] + (w.shape[0],), dtype=x.dtype, device=x.device)


direct_register_custom_op("row_w8_ar", _row_w8_ar, fake_impl=_row_w8_ar_fake, target_lib=strix_lib)


def _row_w4_ar(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor | None, zmode: int, group: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    K = x.shape[-1]
    N = w.shape[0]
    x2 = x.reshape(-1, K)
    if x2.shape[0] >= _PIPE_MIN_M and not torch.cuda.is_current_stream_capturing():
        bf16 = x.dtype == torch.bfloat16
        wd = _get_w8_scratch(N, K, x.dtype, x.device)
        _C.w4_dequant(w.data_ptr(), scales.data_ptr(), _ptr(zeros), zmode, wd.data_ptr(), N, K, group, bf16, _stream(), w.stride(0))
        piped = _pipe_ar_bf16_weight(x2, wd, bias)
        if piped is not None:
            return piped.reshape(x.shape[:-1] + (N,))
    from vllm.distributed import tensor_model_parallel_all_reduce

    y = _w4_linear(x, w, scales, zeros, zmode, group, bias)
    return tensor_model_parallel_all_reduce(y)


def _row_w4_ar_fake(x, w, scales, zeros, zmode, group, bias):
    return torch.empty(x.shape[:-1] + (w.shape[0],), dtype=x.dtype, device=x.device)


direct_register_custom_op("row_w4_ar", _row_w4_ar, fake_impl=_row_w4_ar_fake, target_lib=strix_lib)


def sparse_mqa_bf16_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Native gfx1151 WMMA top-k sparse MQA (HEAD_DIM=256, BF16 Q and [K(256)|V(256)] KV)."""
    s_q, h_q, d = q.shape
    assert d == 256 and q.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16
    assert kv.shape[1] == 1 and kv.shape[2] == 512 and indices.shape[1] == 1
    if out is None:
        out = torch.empty((s_q, h_q, 256), dtype=q.dtype, device=q.device)
    max_logits = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    lse = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    if s_q == 0:
        return out, max_logits, lse
    tl = None
    if topk_length is not None:
        tl = topk_length if (topk_length.dtype == torch.int32 and topk_length.is_contiguous()) else topk_length.to(torch.int32).contiguous()
    idx = indices if (indices.dtype == torch.int32 and indices.stride(-1) == 1) else indices.to(torch.int32).contiguous()
    _C.sparse_mqa_bf16(
        q.data_ptr(), q.stride(0), q.stride(1),
        kv.data_ptr(), kv.stride(0), kv.shape[0],
        idx.data_ptr(), idx.stride(0),
        _ptr(tl), idx.shape[2],
        float(sm_scale), s_q, h_q,
        out.data_ptr(), out.stride(0), out.stride(1),
        max_logits.data_ptr(), lse.data_ptr(), lse.stride(0),
        _stream(),
    )
    return out, max_logits, lse
