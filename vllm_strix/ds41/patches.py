# SPDX-License-Identifier: Apache-2.0
"""Small fixes to vLLM 0.34's DeepSeek-V4.1 ROCm path on gfx1151 (RDNA 3.5).

1. Decode inverse RoPE. On architectures other than gfx942/gfx950, vLLM's sparse MLA decode runs an
   untuned Triton kernel that returns before the fused inverse-RoPE epilogue, yet
   rocm_sparse_attn_decode still reports every decode row as rotated, so the 64 RoPE dims of each
   decode token's attention output reach wo_a unrotated (wrong output, also in DSpark drafts). The
   wrapper drops the fused-RoPE request there; the caller's standalone pass then covers those rows.

2. Indexer gate. SparseAttnIndexer.forward_hip raises unless aiter is enabled for CDNA, RDNA-aiter
   is enabled, or the GPU is gfx950, although the op it would call (rocm_aiter_sparse_attn_indexer:
   local Triton/C++ insert, MQA logits with a torch fallback, _C top-k) is registered on gfx1151.
   The patched method calls that op directly (same arguments as vLLM's forward_hip).
"""
from __future__ import annotations

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.strix.ds41")


def patch_decode_inv_rope() -> None:
    """Fix decode inverse-RoPE on gfx1151 (non-CDNA), with opt-in split-K sparse MLA decode.

    On architectures other than gfx942/gfx950, vLLM's _rocm_sparse_attn_decode_ragged_triton
    returns early via a single-pass kernel that skips fused inverse-RoPE, yet
    rocm_sparse_attn_decode still reports every decode row as rotated. By default
    (VLLM_STRIX_DS41_SPLITK=0), clear inv_rope_positions so the caller's 1.6 us standalone
    inverse-RoPE covers those rows cleanly (fastest across short/SWA-only and mixed decode
    where single-pass averages 84 us). Set VLLM_STRIX_DS41_SPLITK=1 to opt into pure-Triton
    split-K + fused inverse-RoPE (tuned for 80 WGs on gfx1151, 1.6-2.25x faster on standalone
    full SWA=128+TopK=512 sparse layers).
    """
    import os

    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    if getattr(ops, "_ON_GFX942", False) or getattr(ops, "_ON_GFX950", False):
        return

    if os.environ.get("VLLM_STRIX_DS41_SPLITK", "0") == "1":
        orig_ragged = ops._rocm_sparse_attn_decode_ragged_triton
        if getattr(orig_ragged, "_strix_splitk", False):
            return

        def _rocm_sparse_attn_decode_ragged_triton_splitk(
            q,
            main_cache,
            main_indices,
            main_indptr,
            scale,
            attn_sink,
            nope_head_dim,
            rope_head_dim,
            extra_cache=None,
            extra_indices=None,
            extra_indptr=None,
            out=None,
            extra_cache_nan_free=False,
            adaptive_splits=False,
            inv_rope_positions=None,
            inv_rope_cos_sin_cache=None,
            out_mxfp8=None,
        ):
            if out_mxfp8 is not None or extra_cache_nan_free:
                return orig_ragged(
                    q, main_cache, main_indices, main_indptr, scale, attn_sink,
                    nope_head_dim, rope_head_dim, extra_cache=extra_cache,
                    extra_indices=extra_indices, extra_indptr=extra_indptr, out=out,
                    extra_cache_nan_free=extra_cache_nan_free,
                    adaptive_splits=adaptive_splits,
                    inv_rope_positions=inv_rope_positions,
                    inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
                    out_mxfp8=out_mxfp8,
                )
            import triton
            from vllm.platforms import current_platform

            main_indices = ops._as_int32_contiguous_1d(main_indices)
            main_indptr = ops._as_int32_contiguous_1d(main_indptr)
            has_attn_sink = attn_sink is not None
            if attn_sink is None:
                attn_sink = torch.empty(1, device=q.device, dtype=torch.float32)
            else:
                attn_sink = attn_sink.contiguous()
            num_queries, num_heads, head_dim = q.shape
            has_extra = (
                extra_cache is not None
                and extra_indices is not None
                and extra_indptr is not None
            )
            if has_extra:
                extra_indices = ops._as_int32_contiguous_1d(extra_indices)
                extra_indptr = ops._as_int32_contiguous_1d(extra_indptr)
            else:
                out_res = orig_ragged(
                    q, main_cache, main_indices, main_indptr, scale, attn_sink,
                    nope_head_dim, rope_head_dim, out=out,
                )
                if inv_rope_positions is not None:
                    ops.rocm_inverse_rope_rows_(
                        out_res, inv_rope_positions, inv_rope_cos_sin_cache, rope_head_dim
                    )
                return out_res
            if out is None:
                out = torch.empty_like(q, dtype=torch.bfloat16)

            block_h = 16
            block_k = 32
            heads_blocks = triton.cdiv(num_heads, block_h)
            nope_block = triton.next_power_of_2(nope_head_dim)
            comb_dim = nope_head_dim + rope_head_dim
            is_fnuz = current_platform.is_fp8_fnuz()

            inv_q = 1.0 / max(1, num_queries)
            avg_main_len = main_indices.numel() * inv_q
            avg_extra_len = (extra_indices.numel() * inv_q) if has_extra else 0.0
            # On RDNA 3.5 (gfx1151), multi_processor_count reports WGPs (20), each containing
            # 2 CUs (40 CUs total) that each run 2+ 4-warp workgroups concurrently (~80 WGs).
            # Stock _decode_num_splits targets 1 WG per reported WGP, which under-splits T=5
            # speculative verify to s=2 (466 us vs 209 us at s=8). Target 4 * WGP = 80 WGs
            # with power-of-2 splits (even division + zero SPLITS_PAD waste), capped by available
            # K blocks so very short prompts do not over-split.
            base = max(1, num_queries * heads_blocks)
            target_wgs = max(1, ops._decode_cu_count() * 4)
            max_by_cu = max(1, min(16, target_wgs // base))
            total_k_blocks = max(
                1,
                int((avg_main_len + block_k - 1) // block_k)
                + (int((avg_extra_len + block_k - 1) // block_k) if has_extra else 0),
            )
            limit = min(max_by_cu, total_k_blocks)
            num_splits = 1 << (limit.bit_length() - 1)

            part_m = torch.empty((num_queries, num_splits, num_heads), dtype=torch.float32, device=q.device)
            part_l = torch.empty_like(part_m)
            part_acc = torch.empty((num_queries, num_splits, num_heads, comb_dim), dtype=torch.float32, device=q.device)

            ops._sparse_attn_decode_partial_kernel[(num_queries, num_splits, heads_blocks)](
                q, main_cache, main_indices, main_indptr,
                extra_cache, extra_indices, extra_indptr,
                part_m, part_l, part_acc,
                q.stride(0), q.stride(1),
                main_cache.stride(0), extra_cache.stride(0),
                part_m.stride(0), part_m.stride(1),
                part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
                main_cache.shape[0] * main_cache.shape[1],
                extra_cache.shape[0] * extra_cache.shape[1],
                main_cache.shape[1], extra_cache.shape[1],
                scale, num_heads,
                HAS_EXTRA=has_extra, NOPE_DIM=nope_head_dim, NOPE_BLOCK=nope_block,
                ROPE_DIM=rope_head_dim, IS_FNUZ_MAIN=is_fnuz, IS_FNUZ_EXTRA=False,
                BLOCK_H=block_h, BLOCK_K=block_k, NUM_SPLITS=num_splits,
                NUM_STAGES=1, num_warps=4,
            )

            fuse_inv_rope = inv_rope_positions is not None
            ops._sparse_attn_decode_reduce_kernel[(num_queries, num_heads)](
                part_m, part_l, part_acc, attn_sink, out,
                inv_rope_positions, inv_rope_cos_sin_cache, None,
                out.stride(0), out.stride(1), 0, head_dim // 32,
                part_m.stride(0), part_m.stride(1),
                part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
                inv_rope_cos_sin_cache.stride(0) if inv_rope_cos_sin_cache is not None else 0,
                num_heads,
                HAS_ATTN_SINK=has_attn_sink, ADAPTIVE_SPLITS=False,
                COMB_DIM=comb_dim, BLOCK_H=1, NUM_SPLITS=num_splits,
                SPLITS_PAD=triton.next_power_of_2(num_splits),
                FUSE_INV_ROPE=fuse_inv_rope, NOPE=nope_head_dim,
                HALF=rope_head_dim // 2, QUANT_OUT=False, num_warps=4,
            )
            return out

        _rocm_sparse_attn_decode_ragged_triton_splitk._strix_splitk = True
        ops._rocm_sparse_attn_decode_ragged_triton = _rocm_sparse_attn_decode_ragged_triton_splitk
        logger.info("strix ds41: enabled split-K + fused inverse-RoPE sparse MLA decode on gfx1151")
        return

    orig = ops.rocm_sparse_attn_decode
    if getattr(orig, "_strix", False):
        return

    def rocm_sparse_attn_decode(*args, **kwargs):
        if kwargs.get("output_mxfp8") is None:
            kwargs["inv_rope_positions"] = None
            kwargs["inv_rope_cos_sin_cache"] = None
        return orig(*args, **kwargs)

    rocm_sparse_attn_decode._strix = True
    ops.rocm_sparse_attn_decode = rocm_sparse_attn_decode
    import importlib

    for mod in ("vllm.models.deepseek_v41.amd.rocm", "vllm.models.deepseek_v4.amd.rocm"):
        try:
            m = importlib.import_module(mod)
        except Exception as e:
            logger.debug("strix ds41: %s not patched (%s)", mod, e)
            continue
        if getattr(m, "rocm_sparse_attn_decode", None) is orig:
            m.rocm_sparse_attn_decode = rocm_sparse_attn_decode


def patch_indexer() -> None:
    from vllm.model_executor.layers import sparse_attn_indexer as sai
    from vllm.platforms.rocm import on_gfx950

    if on_gfx950() or getattr(sai.SparseAttnIndexer.forward_hip, "_strix", False):
        return
    from vllm.utils.torch_utils import _encode_layer_name

    import os

    stub = os.environ.get("VLLM_STRIX_DS41_INDEXER_STUB", "0") == "1"  # speed experiments only: no compressed keys

    def forward_hip(self, hidden_states, q_quant, k, weights):
        if stub:
            self.topk_indices_buffer[: hidden_states.shape[0]].fill_(-1)
            return self.topk_indices_buffer
        assert not self.use_fp4_cache, "strix ds41: FP4 indexer cache not supported"
        assert isinstance(q_quant, torch.Tensor)
        return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
            hidden_states, _encode_layer_name(self.k_cache.prefix), self.k_cache.kv_cache, q_quant, k, weights,
            self.quant_block_size, self.scale_fmt, self.topk_tokens, self.head_dim, self.max_model_len,
            self.max_total_seq_len, self.topk_indices_buffer, skip_k_cache_insert=self.skip_k_cache_insert,
            compress_ratio=self.compress_ratio, candidate_blocks=self.candidate_blocks,
            candidate_block_size=self.candidate_block_size, candidate_write=self.candidate_write)

    forward_hip._strix = True
    sai.SparseAttnIndexer.forward_hip = forward_hip


def patch_indexer_logits() -> None:
    """Paged FP8 MQA logits for the indexer's decode/verify path on gfx1151 (strix::indexer_logits): replaces
    vLLM's torch fallback, which syncs with the host per sequence and breaks CUDA-graph capture."""
    import os

    if os.environ.get("VLLM_STRIX_DS41_INDEXER", "1") != "1":
        return
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    if getattr(ops, "_ON_GFX942", False) or getattr(ops, "_ON_GFX950", False):
        return
    orig = ops.rocm_fp8_paged_mqa_logits
    if getattr(orig, "_strix", False):
        return
    import vllm_strix.ops  # noqa: F401

    _CHECK = os.environ.get("VLLM_STRIX_DS41_INDEXER_CHECK", "0") == "1"

    def rocm_fp8_paged_mqa_logits(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, schedule_metadata,
                                  max_model_len, *, compress_ratio=1, **layout_kw):
        # vLLM > 0.34 passes cache_layout ("NORMAL" = block-flat rows, else the shuffled 16x16 layout)
        cache_layout = layout_kw.get("cache_layout")
        if ops._indexer_k_is_c4a_block_flat(compress_ratio) or q_fp8.shape[-1] > 128 or q_fp8.shape[2] > 64:
            return orig(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, schedule_metadata, max_model_len,
                        compress_ratio=compress_ratio, **layout_kw)
        shuffled = (cache_layout != "NORMAL") if cache_layout is not None else ops.indexer_k_cache_is_shuffled(
            kv_cache_fp8.shape[1])
        out = torch.ops.strix.indexer_logits(q_fp8, kv_cache_fp8, weights, context_lens, block_tables,
                                             max_model_len, shuffled)
        if _CHECK and not torch.cuda.is_current_stream_capturing():  # debug: compare with vLLM's reference
            ref = ops.fp8_paged_mqa_logits_torch(q_fp8, kv_cache_fp8, weights, context_lens, block_tables,
                                                 max_model_len, shuffled=shuffled)
            fin = torch.isfinite(ref)
            mism = int((fin != torch.isfinite(out)).sum())
            d = float((out[fin] - ref[fin]).abs().max()) if bool(fin.any()) else 0.0
            k = min(512, int(fin.sum(-1).min()))
            ov = 1.0
            if k > 0:
                a, b = out.topk(k, -1).indices.sort(-1).values, ref.topk(k, -1).indices.sort(-1).values
                ov = float((a == b).float().mean())
            logger.warning("strix ds41 indexer check: rows=%d next_n=%d ctx=%s max|diff|=%.3g mask_mismatch=%d "
                           "top%d_overlap=%.4f", out.shape[0], q_fp8.shape[1], context_lens.flatten()[:4].tolist(),
                           d, mism, k, ov)
        return out

    rocm_fp8_paged_mqa_logits._strix = True
    ops.rocm_fp8_paged_mqa_logits = rocm_fp8_paged_mqa_logits

    # Prefill indexer logits: vLLM's torch fallback materializes [H, M, N] fp32 (28+ GiB at 12K ctx,
    # 136+ GiB at 64K ctx), which OOM-kills amd-halo on long prompts, and tiled PyTorch matmul+elementwise
    # passes thrash ~19 GB/layer of HBM traffic (~54 ms/layer at 8K, ~215 ms/layer at 32K).
    # Use a fused Triton BF16-WMMA kernel that keeps [H, BN] scores in registers (zero [H, M, N] memory
    # traffic + in-kernel causal tile skipping -> 12-15x faster) while reusing one flat output buffer
    # across prefill chunks so varying (M, N) sizes do not fragment GTT up to 256K+.
    orig_prefill = ops.rocm_fp8_mqa_logits
    if not getattr(orig_prefill, "_strix", False):
        import triton
        import triton.language as tl

        @triton.jit(
            do_not_specialize=[
                "M",
                "N",
                "stride_qm",
                "stride_qh",
                "stride_kn",
                "stride_wm",
                "stride_om",
            ]
        )
        def _mqa_logits_bf16_kernel(
            Q, K, S, W, KS, KE, OUT,
            stride_qm, stride_qh,
            stride_kn,
            stride_wm,
            stride_om,
            M, N,
            H: tl.constexpr, H_PAD: tl.constexpr, D: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            m0 = pid_m * BM
            n0 = pid_n * BN

            offs_m = m0 + tl.arange(0, BM)
            offs_n = n0 + tl.arange(0, BN)
            m_mask = offs_m < M
            n_mask = offs_n < N

            ks = tl.load(KS + offs_m, mask=m_mask, other=N)
            ke = tl.load(KE + offs_m, mask=m_mask, other=0)
            max_ke = tl.max(ke, axis=0)
            min_ks = tl.min(ks, axis=0)
            if (n0 >= max_ke) | (n0 + BN <= min_ks):
                neg_inf = tl.full((BM, BN), float("-inf"), dtype=tl.float32)
                tl.store(OUT + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :], neg_inf,
                         mask=m_mask[:, None] & n_mask[None, :])
                return

            offs_d = tl.arange(0, D)
            offs_h = tl.arange(0, H_PAD)
            h_mask = offs_h < H

            k_tile = tl.load(K + offs_n[:, None].to(tl.int64) * stride_kn + offs_d[None, :],
                             mask=n_mask[:, None], other=0.0)
            k_t = tl.trans(k_tile)  # [D, BN]
            s_tile = tl.load(S + offs_n, mask=n_mask, other=0.0)  # [BN]

            for mi in range(BM):
                m = m0 + mi
                if m < M:
                    m64 = tl.cast(m, tl.int64)
                    ks_i = tl.load(KS + m)
                    ke_i = tl.load(KE + m)
                    if (n0 >= ke_i) | (n0 + BN <= ks_i):
                        neg = tl.full((BN,), float("-inf"), dtype=tl.float32)
                        tl.store(OUT + m64 * stride_om + offs_n, neg, mask=n_mask)
                    else:
                        q_m = tl.load(Q + m64 * stride_qm + offs_h[:, None].to(tl.int64) * stride_qh + offs_d[None, :],
                                      mask=h_mask[:, None], other=0.0)  # [H_PAD, D] bf16
                        w_m = tl.load(W + m64 * stride_wm + offs_h, mask=h_mask, other=0.0)  # [H_PAD] fp32
                        scores = tl.dot(q_m, k_t, out_dtype=tl.float32)  # [H_PAD, BN]
                        scores = tl.maximum(scores * s_tile[None, :], 0.0)
                        acc = tl.sum(scores * w_m[:, None], axis=0)  # [BN]
                        valid = (offs_n >= ks_i) & (offs_n < ke_i)
                        acc = tl.where(valid, acc, float("-inf"))
                        tl.store(OUT + m64 * stride_om + offs_n, acc, mask=n_mask)

        _logits_buf: list[torch.Tensor | None] = [None]
        _use_triton_mqa = os.environ.get("VLLM_STRIX_DS41_MQA_TRITON", "1") == "1"

        def _fp8_mqa_logits_tiled(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke):
            k_fp8, scale = kv
            M, H, D = q.shape
            N = k_fp8.shape[0]
            device = q.device
            need = M * N
            if need == 0:
                return torch.empty((M, N), dtype=torch.float32, device=device)
            buf = _logits_buf[0]
            if buf is None or buf.device != device or buf.numel() < need:
                buf = torch.empty(need, dtype=torch.float32, device=device)
                _logits_buf[0] = buf
            out = buf[:need].view(M, N)
            q_bf16 = q.to(torch.bfloat16).contiguous()
            s_flat = scale.reshape(-1).contiguous()
            if _use_triton_mqa and H <= 64 and D <= 128 and (D & (D - 1)) == 0 and D >= 16:
                k_bf16 = k_fp8.to(torch.bfloat16).contiguous()
                w = weights.contiguous()
                bm = 16
                bn = 128 if H <= 32 else 64
                h_pad = max(16, triton.next_power_of_2(H))
                grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
                _mqa_logits_bf16_kernel[grid](
                    q_bf16, k_bf16, s_flat, w, cu_seqlen_ks, cu_seqlen_ke, out,
                    q_bf16.stride(0), q_bf16.stride(1),
                    k_bf16.stride(0),
                    w.stride(0),
                    out.stride(0),
                    M, N,
                    H=H, H_PAD=h_pad, D=D,
                    BM=bm, BN=bn, num_warps=4,
                )
                return out
            bm, bn = 64, 4096
            for ns in range(0, N, bn):
                ne = min(ns + bn, N)
                kn_t = k_fp8[ns:ne].to(torch.bfloat16).t().contiguous()
                sn = s_flat[ns:ne]
                cols = torch.arange(ns, ne, device=device)[None, :]
                for ms in range(0, M, bm):
                    me = min(ms + bm, M)
                    qm = q_bf16[ms:me].transpose(0, 1)  # [H, bm, D]
                    wm = weights[ms:me].transpose(0, 1).unsqueeze(-1)  # [H, bm, 1]
                    score = torch.matmul(qm, kn_t).float()
                    score.mul_(sn)
                    score.relu_()
                    score.mul_(wm)
                    tile = score.sum(dim=0)
                    ks_m = cu_seqlen_ks[ms:me, None]
                    ke_m = cu_seqlen_ke[ms:me, None]
                    tile.masked_fill_((cols < ks_m) | (cols >= ke_m), float("-inf"))
                    out[ms:me, ns:ne] = tile
            return out

        _fp8_mqa_logits_tiled._strix = True
        ops.fp8_mqa_logits_torch = _fp8_mqa_logits_tiled
        ops.rocm_fp8_mqa_logits = _fp8_mqa_logits_tiled


def patch_prefill_chunk_size() -> None:
    """Cap DeepseekV4Attention.PREFILL_CHUNK_SIZE on non-CDNA GPUs (gfx1151).

    Stock PREFILL_CHUNK_SIZE=4 reserves a (4, M, 512) bf16 gather workspace (~1.08 GiB at 256K)
    even when max_num_seqs <= 2. Capping to 1 cuts that workspace 4x with identical outputs.
    """
    import os

    from vllm.platforms import current_platform
    if not current_platform.is_rocm():
        return
    from vllm.platforms.rocm import get_cdna_version
    if get_cdna_version() in (3, 4):
        return
    chunk = int(os.environ.get("VLLM_STRIX_DS41_PREFILL_CHUNK", "1"))
    if chunk <= 0:
        return
    from vllm.models.deepseek_v41 import attention as a
    if getattr(a.DeepseekV4Attention, "PREFILL_CHUNK_SIZE", 4) > chunk:
        a.DeepseekV4Attention.PREFILL_CHUNK_SIZE = chunk
        logger.info("strix ds41: capped DeepseekV4Attention.PREFILL_CHUNK_SIZE to %d", chunk)


def patch_decoder_replay() -> None:
    """Keep vLLM's DeepSeek-V4.1 "decoder SWA bounded replay" off where its attention side is off.

    For long eager prefills, DeepseekV4Model replays layers after the last KV-source layer (21-39) on each
    request's last sliding-window tokens only. The attention layers disable their half of it on ROCm GPUs that
    are not CDNA3/4 ("relies on the AITER sparse-MLA and Triton gather paths clamping to replay_start"), but
    the model-level replay stays on, so on gfx1151 those layers read sliding-window KV rows that were never
    written. Result: prompts longer than decoder_replay_trim_threshold (768) were corrupted (a 1.3K-token
    needle test answered with wrong digits, 15K tokens could not read the last line). VLLM_STRIX_DS41_REPLAY=1
    forces the stock behaviour; VLLM_STRIX_DS41_REPLAY=2 also turns the attention side on (sliding-window KV
    spec with bounded replay, so prefix-cache hits replay the window too), i.e. the CDNA3/4 behaviour.
    """
    import os

    mode = os.environ.get("VLLM_STRIX_DS41_REPLAY", "0")
    if mode == "2":
        from vllm.models.deepseek_v41 import attention as a

        acls = a.DeepseekV4Attention
        if not getattr(acls.__init__, "_strix", False):
            orig_init = acls.__init__

            def __init__(self, *args, **kwargs):
                orig_init(self, *args, **kwargs)
                from vllm.config import get_current_vllm_config

                if get_current_vllm_config().cache_config.swa_bounded_replay:
                    self.swa_cache_layer.bounded_replay = True

            __init__._strix = True
            acls.__init__ = __init__
        logger.warning_once("strix ds41: decoder SWA bounded replay ON with attention-side replay (mode 2)")
    if mode in ("1", "2"):
        return
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return
    from vllm.platforms.rocm import get_cdna_version

    if get_cdna_version() in (3, 4):
        return
    from vllm.models.deepseek_v41.amd import model as m

    cls = m.DeepseekV4Model
    if getattr(cls._decoder_replay_supported, "_strix", False):
        return

    def _decoder_replay_supported(self, vllm_config, cut):
        logger.warning_once("strix ds41: decoder SWA bounded replay disabled (sliding-window gathers on this GPU "
                            "do not clamp to replay_start; replay would read unwritten KV rows)")
        return False

    _decoder_replay_supported._strix = True
    cls._decoder_replay_supported = _decoder_replay_supported


def patch_reasoning_effort_aliases() -> None:
    """Accept OpenAI-style reasoning_effort values and calmer low tiers for DeepSeek-V4.1.

    vLLM's stock V4.1 renderer maps low=50, high=75, xhigh=75, max=100 (and rejects
    minimal/medium with HTTP 400). Even low=50 frequently triggers 10K-30K token
    thinking loops in agent harnesses. Provide a smooth 1-100 ladder:
    minimal=15, low=30, medium=50, high=75, xhigh=75, max=100.
    """
    from vllm.tokenizers import deepseek_v41_encoding as enc

    m = enc.REASONING_EFFORT_MAPPINGS
    m["minimal"] = 15
    m["low"] = 30
    m["medium"] = 50


def patch_sparse_prefill() -> None:
    """Route ragged BF16 sparse MLA prefill on gfx1151 to native WMMA HIP (strix::sparse_mla_bf16_out).

    Stock vLLM falls back to an untuned Triton kernel (_sparse_attn_prefill_ragged_kernel) on non-CDNA
    GPUs (~50.7 ms/layer at T=4096, kv=640; ~14.0 ms/layer SWA-only). Our 8-wave partitioned RDNA 3.5
    WMMA kernel (csrc/kernels/sparse_mla.hip) has zero register spills and runs 2.75-3.80x faster
    (18.1 ms sparse / 4.0 ms SWA-only, cos=1.0000000, zero-copy into caller `out`).
    Opt out with VLLM_STRIX_DS41_SPARSE_PREFILL_HIP=0.
    """
    import os

    if os.environ.get("VLLM_STRIX_DS41_SPARSE_PREFILL_HIP", "1") == "0":
        return
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    if getattr(ops, "_ON_GFX942", False) or getattr(ops, "_ON_GFX950", False):
        return
    orig = ops._rocm_sparse_attn_prefill_ragged_triton
    if getattr(orig, "_strix_hip", False):
        return
    import vllm_strix.ops  # noqa: F401

    def _rocm_sparse_attn_prefill_ragged_hip(
        q,
        kv,
        indices,
        indptr,
        scale,
        attn_sink,
        nope_head_dim,
        rope_head_dim,
        out=None,
        is_mxfp4=False,
    ):
        if (
            not is_mxfp4
            and q.ndim == 3
            and kv.ndim == 2
            and q.dtype == torch.bfloat16
            and kv.dtype == torch.bfloat16
            and q.shape[-1] in (512, 576)
            and kv.shape[-1] == q.shape[-1]
            and kv.stride(1) == 1
            and (out is None or (out.dtype == torch.bfloat16 and out.shape[-1] == 512 and out.stride(2) == 1))
        ):
            if out is None:
                out = torch.empty((q.shape[0], q.shape[1], 512), dtype=torch.bfloat16, device=q.device)
            torch.ops.strix.sparse_mla_bf16_out(
                q, kv, indices, indptr, float(scale), out, attn_sink, 0
            )
            return out
        return orig(
            q=q,
            kv=kv,
            indices=indices,
            indptr=indptr,
            scale=scale,
            attn_sink=attn_sink,
            nope_head_dim=nope_head_dim,
            rope_head_dim=rope_head_dim,
            out=out,
            is_mxfp4=is_mxfp4,
        )

    _rocm_sparse_attn_prefill_ragged_hip._strix_hip = True
    ops._rocm_sparse_attn_prefill_ragged_triton = _rocm_sparse_attn_prefill_ragged_hip
    logger.info_once("strix ds41: enabled native gfx1151 WMMA HIP sparse MLA prefill (strix::sparse_mla_bf16_out)")


def patch_inverse_rope() -> None:
    """Fast bit-exact in-place inverse GPT-J RoPE on gfx1151 (skips copying unchanged NoPE dims).

    Stock _inverse_rope_gptj_kernel reads and rewrites all 448 unchanged NoPE dims even when called
    in-place on BF16 outputs (4.8 ms/layer at T=4096, H=32). Rotating only the 64 RoPE dims with
    coalesced 128-bit vector loads runs 7.3x faster (0.66 ms/layer) with max|diff|=0 (bit-exact).
    Opt out with VLLM_STRIX_DS41_FAST_IROPE=0.
    """
    import os

    if os.environ.get("VLLM_STRIX_DS41_FAST_IROPE", "1") == "0":
        return
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    if getattr(ops, "_ON_GFX942", False) or getattr(ops, "_ON_GFX950", False):
        return
    orig = ops._fused_inverse_rope_gptj
    if getattr(orig, "_strix_fast", False):
        return

    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["num_tokens", "num_heads", "s_t", "s_h", "cs_stride"])
    def _inverse_rope_inplace_vec_kernel(
        out_ptr,
        pos_ptr,
        cos_sin_ptr,
        s_t,
        s_h,
        cs_stride,
        num_tokens,
        num_heads,
        NOPE: tl.constexpr,
        HALF: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        t = tl.program_id(0)
        hb = tl.program_id(1)
        pos = tl.load(pos_ptr + t).to(tl.int64)
        k = tl.arange(0, HALF)
        cos = tl.load(cos_sin_ptr + pos * cs_stride + k).to(tl.float32)
        sin = tl.load(cos_sin_ptr + pos * cs_stride + HALF + k).to(tl.float32)
        h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        hmask = h < num_heads
        d = tl.arange(0, 2 * HALF)
        base = t.to(tl.int64) * s_t + h[:, None].to(tl.int64) * s_h + NOPE
        vals = tl.load(out_ptr + base + d[None, :], mask=hmask[:, None], other=0.0).to(tl.float32)
        even, odd = tl.split(tl.reshape(vals, (BLOCK_H, HALF, 2)))
        out_even = even * cos[None, :] + odd * sin[None, :]
        out_odd = odd * cos[None, :] - even * sin[None, :]
        rot = tl.reshape(tl.join(out_even, out_odd), (BLOCK_H, 2 * HALF))
        tl.store(out_ptr + base + d[None, :], rot.to(tl.bfloat16), mask=hmask[:, None])

    def _fused_inverse_rope_gptj_fast(o, positions, cos_sin_cache, rope_head_dim, out=None):
        if (
            out is o
            and o.ndim == 3
            and o.dtype == torch.bfloat16
            and o.stride(2) == 1
            and rope_head_dim > 0
            and (rope_head_dim & (rope_head_dim - 1)) == 0
            and cos_sin_cache.shape[-1] == rope_head_dim
            and cos_sin_cache.stride(-1) == 1
        ):
            num_tokens, num_heads, head_dim = o.shape
            if num_tokens == 0:
                return out
            block_h = 8 if num_heads >= 8 else triton.next_power_of_2(num_heads)
            num_warps = 2 if block_h <= 8 else 4
            _inverse_rope_inplace_vec_kernel[(num_tokens, triton.cdiv(num_heads, block_h))](
                o,
                positions,
                cos_sin_cache,
                o.stride(0),
                o.stride(1),
                cos_sin_cache.stride(0),
                num_tokens,
                num_heads,
                NOPE=head_dim - rope_head_dim,
                HALF=rope_head_dim // 2,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
            return out
        return orig(o, positions, cos_sin_cache, rope_head_dim, out=out)

    _fused_inverse_rope_gptj_fast._strix_fast = True
    ops._fused_inverse_rope_gptj = _fused_inverse_rope_gptj_fast
    logger.info_once("strix ds41: enabled fast RoPE-only in-place inverse RoPE")
