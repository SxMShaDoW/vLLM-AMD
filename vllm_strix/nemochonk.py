# SPDX-License-Identifier: Apache-2.0
"""ROCm/gfx1151 acceleration for Mistral 5 (NemoChonk-Nano-95B & Flash).

Controlled by environment variables:
  VLLM_STRIX_NEMOCHONK: 1 (default) | 0 (disable all Mistral 5 strix hooks for stock baseline)
  VLLM_STRIX_NEMOCHONK_SPARSE_MQA_HIP: 1 (default: native gfx1151 WMMA sparse MQA prefill, ~10x faster) | 0
  VLLM_STRIX_NEMOCHONK_DRAFT_LMHEAD: w4 (default: separate 192 MiB W4 lm_head on MTP only -> 0 target KLD)
                                     | w8 | shared (reuse target lm_head)
  VLLM_STRIX_NEMOCHONK_LOCAL_ARGMAX: 1 (default: 8-byte TP-sharded local argmax on MTP) | 0
  VLLM_STRIX_NEMOCHONK_DENSE_W8: 0 (default: 100% BF16 GDP/latent)
                                 | w8 (online per-channel INT8 on BF16 GDP + latent projections)
                                 | w4 (online INT4 g128 on GDP wqkv_gate + W8 on o_proj/latent)
                                 | gptq:<dir> (calibrated GPTQ INT4 on GDP wqkv_gate + W8 on o_proj/latent)
  VLLM_STRIX_LMHEAD_W8: 1 (INT8 target lm_head) | 0 (BF16 target lm_head)
  VLLM_STRIX_PREFILL_AR_PIPE: 1 (default: 4-chunk prefill GEMM + USB4 AR overlap on RowParallelLinear) | 0
  VLLM_STRIX_W8_PAD: 1 (default: +128B row padding on K%4096==0 FP8 weights) | 0
"""
from __future__ import annotations

import os
from functools import wraps

import torch
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod
from vllm.model_executor.utils import set_weight_attrs

import vllm_strix.ops  # noqa: F401  (torch.ops.strix.moe_mxfp4, w8_linear, row_*_ar)

logger = init_logger("vllm.strix.nemochonk")


class StrixNemoChonkMoEMethod(FusedMoEMethodBase):
    """Non-gated MXFP4 (E2M1 + E8M0/32) routed experts with clamped squared-ReLU on gfx1151.

    Decode (T <= 8): fused single-pass / dedup HIP GEMV (mxfp4.hip: moe_mx_up_relu2[_dedup] + moe_mx_down[_dedup]).
    Prefill (T > 8): grouped RDNA 3.5 WMMA / W4A4 MXFP4 GEMM (moe_wmma.hip / moe_w4a4.hip + clamped_relu2).
    """

    def __init__(self, moe):
        super().__init__(moe)
        self.limit = 0.0

    def maybe_roundup_sizes(self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config):
        return hidden_size, intermediate_size_per_partition

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        tp = get_tensor_model_parallel_world_size()
        rank = get_tensor_model_parallel_rank()
        inter_full = intermediate_size_per_partition * tp
        lo = rank * intermediate_size_per_partition
        hi = lo + intermediate_size_per_partition
        I, H, E = intermediate_size_per_partition, hidden_size, num_experts
        assert I % 32 == 0 and H % 256 == 0, (I, H)
        extra_weight_attrs.pop("weight_loader", None)
        loader = self._make_loader(lo, hi, inter_full)
        for name, shape in (
            ("w13_weight", (E, I, H // 2)),
            ("w13_weight_scale", (E, I, H // 32)),
            ("w2_weight", (E, H, I // 2)),
            ("w2_weight_scale", (E, H, I // 32)),
        ):
            p = torch.nn.Parameter(torch.zeros(shape, dtype=torch.uint8), requires_grad=False)
            layer.register_parameter(name, p)
            set_weight_attrs(p, extra_weight_attrs)
            set_weight_attrs(p, {"weight_loader": loader})
        layer.params_dtype = params_dtype
        logger.info_once(
            "strix nemochonk MoE: E=%d H=%d I=%d/rank (non-gated MXFP4 clamped-ReLU2 HIP decode + WMMA prefill)",
            E, H, I,
        )

    @staticmethod
    def _make_loader(lo: int, hi: int, inter_full: int):
        I = hi - lo

        def loader(param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
            w = loaded_weight
            if w.dtype in (torch.int8, torch.float8_e8m0fnu):
                w = w.view(torch.uint8)
            scale = "scale" in weight_name
            if shard_id == "w1":
                if w.shape[0] == inter_full and I != inter_full:
                    w = w[lo:hi]
                assert w.shape[0] == I, (weight_name, tuple(w.shape), I)
                param.data[expert_id].copy_(w)
            elif shard_id == "w2":
                per = 32 if scale else 2
                if w.shape[1] * per == inter_full and I != inter_full:
                    w = w[:, lo // per : hi // per]
                assert w.shape[1] * per == I, (weight_name, tuple(w.shape), I)
                param.data[expert_id].copy_(w)
            else:
                raise ValueError(f"unexpected shard id {shard_id} for {weight_name}")
            return True if return_success else None

        return loader

    def get_fused_moe_quant_config(self, layer):
        return None

    def process_weights_after_loading(self, layer) -> None:
        lim = getattr(self.moe, "activation_clamped_relu2_limit", None)
        if lim is None:
            lim = getattr(layer, "activation_clamped_relu2_limit", None)
        self.limit = float(lim) if lim else 0.0
        if getattr(layer, "apply_router_weight_on_input", False):
            raise NotImplementedError("strix nemochonk MoE: router weight on input")

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        return torch.ops.strix.moe_mxfp4(
            x,
            topk_weights,
            topk_ids,
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
            layer.expert_map,
            self.limit,
            0.0,
            0.0,
            True,
        )


class StrixNemoChonkMxfp8LinearMethod(ModelOptLinearMethod):
    """Exact W8A16 MXFP8 (FP8-E4M3 + 1x32 E8M0 scales) linear for Mistral 5 on gfx1151."""

    def process_weights_after_loading(self, layer) -> None:
        w, s = layer.weight.data, layer.weight_scale.data
        assert w.dtype == torch.float8_e4m3fn and s.dtype == torch.uint8, (w.dtype, s.dtype)
        N, K = w.shape
        assert s.shape == (N, K // 32), (tuple(s.shape), N, K)
        bn = 1
        if N % 32 == 0:
            blk = s.view(N // 32, 32, K // 32)
            if bool((blk == blk[:, :1]).all()):
                s, bn = blk[:, 0], 32
        layer.strix_s = torch.ldexp(
            torch.ones(s.shape, dtype=torch.float32, device=s.device),
            s.to(torch.int32) - 127,
        ).contiguous()
        layer.strix_bn = bn
        layer.weight_scale = None
        layer._input_quant_key = None
        if os.environ.get("VLLM_STRIX_W8_PAD", "1") == "1" and K % 2048 == 0:
            padded = torch.empty((N, K + 128), dtype=w.dtype, device=w.device)
            padded[:, :K].copy_(w)
            layer.weight = torch.nn.Parameter(padded[:, :K], requires_grad=False)
        logger.info_once(
            "strix nemochonk MXFP8: exact W8A16 strix::w8_linear (bn=%d, bk=32, pad=%s)",
            bn, os.environ.get("VLLM_STRIX_W8_PAD", "1"),
        )

    def apply(self, layer, x, bias=None):
        return torch.ops.strix.w8_linear(x, layer.weight, 0, layer.strix_s, 2, layer.strix_bn, 32, bias)


def _wrap_row_parallel_pipe_m5(mod: torch.nn.Module) -> bool:
    """Attach 4-chunk prefill GEMM + USB4 AR overlap to a Mistral 5 RowParallelLinear."""
    from vllm.model_executor.layers.linear import RowParallelLinear, UnquantizedLinearMethod

    if not isinstance(mod, RowParallelLinear):
        return False
    if not (mod.reduce_results and mod.tp_size > 1 and mod.input_is_parallel and mod.bias is None):
        return False
    if getattr(mod, "_strix_ar_pipe", False):
        return False
    orig_forward = mod.forward

    def _piped_forward(input_):
        if hasattr(mod, "strix_w4"):
            out = torch.ops.strix.row_w4_ar(input_, mod.strix_w4, mod.strix_s4, mod.strix_z4, 2, 128, None)
        elif hasattr(mod, "strix_w"):
            out = torch.ops.strix.row_w8_ar(input_, mod.strix_w.view(torch.uint8), 1, mod.strix_s, 1, 1, 1, None)
        elif isinstance(mod.quant_method, StrixNemoChonkMxfp8LinearMethod) and hasattr(mod, "strix_s"):
            out = torch.ops.strix.row_w8_ar(input_, mod.weight, 0, mod.strix_s, 2, mod.strix_bn, 32, None)
        elif type(mod.quant_method) is UnquantizedLinearMethod:
            out = torch.ops.strix.row_bf16_ar(input_, mod.weight, None)
        else:
            return orig_forward(input_)
        if not mod.return_bias:
            return out
        return out, None

    mod.forward = _piped_forward
    mod._strix_ar_pipe = True
    return True


def _patch_sparse_mqa_prefill() -> None:
    if os.environ.get("VLLM_STRIX_NEMOCHONK_SPARSE_MQA_HIP", "1") == "0":
        return
    try:
        from vllm.models.mistral.mistral5.nvidia import sparse_mqa as smqa
        from vllm.models.mistral.mistral5.nvidia import sparse_mqa_triton as smqa_t
    except Exception:
        return
    orig_fwd = smqa_t.triton_sparse_mqa_fwd
    if getattr(orig_fwd, "_strix_hip", False):
        return

    @wraps(orig_fwd)
    def _strix_sparse_mqa_bf16_fwd(
        q, kv, indices, sm_scale, attn_sink=None, topk_length=None, out=None, num_splits=None
    ):
        if (
            attn_sink is None
            and q.ndim == 3
            and q.shape[0] >= 16
            and q.shape[2] == 256
            and q.dtype == torch.bfloat16
            and kv.dtype == torch.bfloat16
            and kv.shape[1] == 1
            and kv.shape[2] == 512
            and indices.shape[1] == 1
            and (num_splits is None or num_splits <= 1)
        ):
            return vllm_strix.ops.sparse_mqa_bf16_fwd(q, kv, indices, sm_scale, topk_length, out)
        return orig_fwd(q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits)

    _strix_sparse_mqa_bf16_fwd._strix_hip = True  # type: ignore[attr-defined]
    smqa_t.triton_sparse_mqa_fwd = _strix_sparse_mqa_bf16_fwd
    smqa.triton_sparse_mqa_fwd = _strix_sparse_mqa_bf16_fwd
    logger.info("vllm-strix: enabled native gfx1151 WMMA HIP sparse MQA prefill (strix::sparse_mqa_bf16)")


class _StrixDraftLMHead(torch.nn.Module):
    """Lightweight quantized copy of target lm_head exclusively for Mistral5MTP (0 target KLD)."""

    def __init__(self, target_head: torch.nn.Module, mode: str):
        super().__init__()
        for attr in (
            "num_embeddings",
            "embedding_dim",
            "org_vocab_size",
            "num_embeddings_per_partition",
            "num_embeddings_padded",
            "shard_indices",
            "vocab_start_index",
            "vocab_end_index",
            "padding_size",
            "tp_size",
            "tp_rank",
            "bias",
        ):
            if hasattr(target_head, attr):
                setattr(self, attr, getattr(target_head, attr))
        self.bias = getattr(target_head, "bias", None)

        # Extract BF16 shard weights from target_head (whether BF16 or already INT8).
        if hasattr(target_head, "strix_w") and hasattr(target_head, "strix_s"):
            # Reconstruct chunked BF16 from StrixInt8LMHeadMethod without doubling peak VRAM.
            sw = target_head.strix_w
            ss = target_head.strix_s
            N, K = sw.shape
            dev = sw.device
            if mode == "w4":
                from vllm_strix.ds41 import dense4

                pw, pz, ps = [], [], []
                for r0 in range(0, N, 512):
                    r1 = min(N, r0 + 512)
                    W = sw[r0:r1].float() * ss[r0:r1, None]
                    a, b, c = dense4.quantize_rows(W)
                    del W
                    pw.append(a)
                    pz.append(b)
                    ps.append(c)
                self.strix_w4 = torch.cat(pw).contiguous()
                self.strix_z4 = torch.cat(pz).contiguous()
                self.strix_s4 = torch.cat(ps).bfloat16().contiguous()
                self._mode = "w4"
            else:
                self.strix_w = sw
                self.strix_s = ss
                self._mode = "w8"
        else:
            w = target_head.weight.data
            if mode == "w4":
                from vllm_strix.glimmer import _quantize_bf16_to_w4

                w4, z4, s4 = _quantize_bf16_to_w4(w)
                self.strix_w4 = w4.contiguous()
                self.strix_z4 = z4.contiguous()
                self.strix_s4 = s4.contiguous()
                self._mode = "w4"
            else:
                N, K = w.shape
                s = w.float().abs().amax(dim=1).clamp(min=1e-12) / 127.0
                q = torch.round(w.float() / s[:, None]).clamp(-127, 127).to(torch.int8)
                self.strix_w = q.contiguous()
                self.strix_s = s.contiguous()
                self._mode = "w8"
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        self.quant_method = self

    def apply(self, layer, x, bias=None):
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        if self._mode == "w4":
            return torch.ops.strix.w4_linear(x, self.strix_w4, self.strix_s4, self.strix_z4, 2, 128, bias)
        return torch.ops.strix.w8_linear(x, self.strix_w.view(torch.uint8), 1, self.strix_s, 1, 1, 1, bias)


def _patch_logits_processor_strix_head() -> None:
    """Allow strix W8/W4 lm_head and fast exact BF16->FP32 gemv_skinny when head_dtype == float32."""
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    orig_apply = LogitsProcessor._apply_head
    if getattr(orig_apply, "_strix_m5_head_dtype", False):
        return

    @wraps(orig_apply)
    def _apply_head_strix(self, lm_head, hidden_states, embedding_bias):
        if hasattr(lm_head, "strix_w") or hasattr(lm_head, "strix_w4"):
            logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)
            if self.head_dtype is not None and logits.dtype != self.head_dtype:
                logits = logits.to(self.head_dtype)
            return logits
        if (
            self.head_dtype == torch.float32
            and embedding_bias is None
            and hidden_states.dtype == torch.bfloat16
            and getattr(lm_head, "weight", None) is not None
            and lm_head.weight.dtype == torch.bfloat16
            and lm_head.weight.ndim == 2
            and lm_head.weight.shape[1] % 8 == 0
        ):
            flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            if 0 < flat.shape[0] <= 8:
                out = torch.ops.strix.gemv_skinny(flat, lm_head.weight, False)
                return out.reshape(*hidden_states.shape[:-1], -1)
        return orig_apply(self, lm_head, hidden_states, embedding_bias)

    _apply_head_strix._strix_m5_head_dtype = True  # type: ignore[attr-defined]
    LogitsProcessor._apply_head = _apply_head_strix


def _patch_gate_linear_skinny() -> None:
    """Keep checkpoint-native BF16 GateLinear weights on gfx1151 and route decode to strix::gate_linear."""
    try:
        from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    except Exception:
        return
    keep_bf16 = os.environ.get("VLLM_STRIX_NEMOCHONK_GATE_BF16", "1") == "1"
    if keep_bf16 and not getattr(GateLinear.__init__, "_strix_m5_gate_init", False):
        orig_init = GateLinear.__init__

        @wraps(orig_init)
        def _gate_init_strix(self, *args, **kwargs):
            # Mistral 5 checkpoints store gate.weight in BF16; on ROCm stock GateLinear upcasts
            # it to FP32 only because Hopper/Blackwell ll_bf16_gemm is unavailable. Keep native
            # BF16 on Mistral 5 since strix::gate_linear accumulates in exact FP32 (v_dot2_f32_bf16).
            if kwargs.get("force_fp32_compute", False) and kwargs.get("params_dtype") is None:
                from vllm.config import get_current_vllm_config_or_none

                vc = get_current_vllm_config_or_none()
                archs = (vc.model_config.architectures or []) if (vc and vc.model_config) else []
                if any("Mistral5" in a for a in archs):
                    kwargs = dict(kwargs)
                    kwargs["params_dtype"] = torch.bfloat16
                    kwargs["force_fp32_compute"] = False
            orig_init(self, *args, **kwargs)

        _gate_init_strix._strix_m5_gate_init = True  # type: ignore[attr-defined]
        GateLinear.__init__ = _gate_init_strix

    if getattr(GateLinear.forward, "_strix_m5_gate", False):
        return
    orig_fwd = GateLinear.forward

    @wraps(orig_fwd)
    def _gate_fwd_strix(self, x: torch.Tensor):
        if (
            x.dim() == 2
            and x.dtype in (torch.bfloat16, torch.float32)
            and self.weight.dtype in (torch.bfloat16, torch.float32)
            and getattr(self, "is_unquantized", True)
            and getattr(self, "bias", None) is None
        ):
            want_bf16 = self.out_dtype == torch.bfloat16 or (
                self.out_dtype is None and self.weight.dtype == torch.bfloat16
            )
            out = torch.ops.strix.gate_linear(x, self.weight, want_bf16)
            return self._return(out) if hasattr(self, "_return") else (out, None)
        return orig_fwd(self, x)

    _gate_fwd_strix._strix_m5_gate = True  # type: ignore[attr-defined]
    GateLinear.forward = _gate_fwd_strix
    logger.info(
        "vllm-strix: enabled vectorized GateLinear decode GEMV (strix::gate_linear, native_bf16=%s, 0 KLD)",
        keep_bf16,
    )


def _patch_mtp_draft_head_and_argmax() -> None:
    _patch_logits_processor_strix_head()
    draft_mode = os.environ.get("VLLM_STRIX_NEMOCHONK_DRAFT_LMHEAD", "w4").strip().lower()
    use_local_argmax = os.environ.get("VLLM_STRIX_NEMOCHONK_LOCAL_ARGMAX", "1") == "1"
    if draft_mode in ("shared", "off", "0", "") and not use_local_argmax:
        return
    try:
        from vllm.distributed import get_tp_group
        from vllm.models.mistral.mistral5.nvidia.mtp import Mistral5MTP
        from vllm.v1.worker.gpu.spec_decode.eagle import speculator as eagle_spec
        from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils
        from vllm.v1.worker.gpu.spec_decode import speculator as base_spec
    except Exception as e:
        logger.debug("strix nemochonk: MTP hook skipped (%s)", e)
        return

    # 1. Dedicated fast W4/W8 draft lm_head on Mistral5MTP (zero target KLD)
    if draft_mode in ("w4", "w8") and not getattr(eagle_utils.load_eagle_model, "_strix_m5_head", False):
        orig_load = eagle_utils.load_eagle_model

        @wraps(orig_load)
        def _load_eagle_m5(target_model, vllm_config):
            eagle_model = orig_load(target_model, vllm_config)
            if type(eagle_model).__name__ == "Mistral5MTP":
                target_head = getattr(eagle_model, "lm_head", None)
                if target_head is not None and (hasattr(target_head, "weight") or hasattr(target_head, "strix_w")):
                    eagle_model.lm_head = _StrixDraftLMHead(target_head, draft_mode)
                    if getattr(eagle_model, "logits_processor", None) is not None:
                        eagle_model.logits_processor.head_dtype = None
                    logger.info(
                        "strix nemochonk MTP: attached dedicated %s draft lm_head (0 target KLD)",
                        draft_mode.upper(),
                    )
            return eagle_model

        _load_eagle_m5._strix_m5_head = True  # type: ignore[attr-defined]
        eagle_utils.load_eagle_model = _load_eagle_m5
        eagle_spec.load_eagle_model = _load_eagle_m5

    # 2. TP-sharded local argmax for Mistral5MTP greedy draft sampling (8 B vs 512 KiB all_gather)
    if use_local_argmax and not hasattr(Mistral5MTP, "get_top_tokens"):
        def _get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

        Mistral5MTP.get_top_tokens = _get_top_tokens  # type: ignore[attr-defined]

        orig_sample = base_spec.DraftModelSpeculator.sample_draft
        if not getattr(orig_sample, "_strix_m5_argmax", False):
            @wraps(orig_sample)
            def _sample_draft_m5(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step, draft_logits, spec_step_idx=0, num_steps=1):
                if (
                    draft_logits is None
                    and getattr(self, "acceptance_estimator", None) is None
                    and type(getattr(self, "model", None)).__name__ == "Mistral5MTP"
                    and getattr(getattr(self.model, "lm_head", None), "tp_size", 1) > 1
                ):
                    return self.model.get_top_tokens(hidden_states)
                return orig_sample(
                    self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds,
                    draft_step, draft_logits, spec_step_idx, num_steps,
                )

            _sample_draft_m5._strix_m5_argmax = True  # type: ignore[attr-defined]
            base_spec.DraftModelSpeculator.sample_draft = _sample_draft_m5
            logger.info("strix nemochonk MTP: enabled TP-sharded local argmax (8 B/req vs 512 KiB all_gather)")


def _patch_causal_lm_dense_and_pipe() -> None:
    dense_opt = os.environ.get("VLLM_STRIX_NEMOCHONK_DENSE_W8", "0").strip()
    use_pipe = os.environ.get("VLLM_STRIX_PREFILL_AR_PIPE", "1") == "1"
    if dense_opt in ("0", "off", "") and not use_pipe:
        return
    try:
        from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
        from vllm.models.mistral.mistral5.nvidia import model as m5_model
        from vllm_strix.quant.w8 import StrixOnlineInt8LinearMethod
    except Exception as e:
        logger.debug("strix nemochonk: dense/pipe hook skipped (%s)", e)
        return

    cls_lm = m5_model.Mistral5ForCausalLM
    if getattr(cls_lm, "_strix_m5_dense", False):
        return
    orig_init = cls_lm.__init__

    @wraps(orig_init)
    def _m5_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        dlow = dense_opt.lower()
        gptq_dir = dense_opt.split(":", 1)[1].strip() if (dlow.startswith("gptq:") or dlow.startswith("q4km:")) else None
        StrixOnlineInt4LinearMethod = None
        if dlow in ("w4",) or gptq_dir is not None:
            from vllm_strix.glimmer import _make_linear_methods

            StrixOnlineInt4LinearMethod, _, _ = _make_linear_methods()

        n_w8 = n_w4 = n_pipe = 0
        for name, mod in self.named_modules():
            if not isinstance(mod, LinearBase):
                continue
            low = name.lower()
            qm = getattr(mod, "quant_method", None)
            if dlow not in ("0", "off", "") and type(qm) is UnquantizedLinearMethod:
                w = getattr(mod, "weight", None)
                # Only quantize large BF16 GDP (wqkv_gate, o_proj) and latent MoE down/up projections.
                is_gdp_qkv = low.endswith(".wqkv_gate")
                is_gdp_o = low.endswith(".self_attn.o_proj")
                is_latent = low.endswith(".routed_expert_down_proj") or low.endswith(".routed_expert_up_proj")
                if w is not None and w.ndim == 2 and w.dtype == torch.bfloat16:
                    if is_gdp_qkv and (dlow == "w4" or gptq_dir is not None) and w.shape[1] % 128 == 0:
                        mod.quant_method = StrixOnlineInt4LinearMethod(gptq_dir=gptq_dir)
                        n_w4 += 1
                    elif (is_gdp_qkv or is_gdp_o or is_latent) and w.shape[1] % 32 == 0:
                        mod.quant_method = StrixOnlineInt8LinearMethod()
                        n_w8 += 1
            if use_pipe and (
                low.endswith(".o_proj")
                or low.endswith(".shared_experts.w2")
                or low.endswith(".mlp.w2")
            ):
                if _wrap_row_parallel_pipe_m5(mod):
                    n_pipe += 1
        logger.info(
            "strix nemochonk dense/pipe: dense_opt=%s -> %d W8, %d W4 (gptq=%s), prefill_ar_pipe=%d",
            dense_opt, n_w8, n_w4, gptq_dir or "none", n_pipe,
        )

    cls_lm.__init__ = _m5_init
    cls_lm._strix_m5_dense = True


def _patch_compile_cache_key() -> None:
    try:
        from vllm.compilation import caching as vcache
    except ImportError:
        return
    orig = getattr(vcache, "aot_compile_hash_factors", None)
    if orig is None or getattr(orig, "_strix_nemochonk_key", False):
        return

    @wraps(orig)
    def _aot_factors_with_nemochonk(vllm_config):
        factors = list(orig(vllm_config))
        arch = ""
        try:
            archs = vllm_config.model_config.architectures or []
            arch = ",".join(archs)
        except Exception:
            pass
        if "Mistral5" in arch:
            factors.append(f"strix_nemochonk={os.environ.get('VLLM_STRIX_NEMOCHONK', '1')}")
            factors.append(f"strix_nemochonk_lmhead={os.environ.get('VLLM_STRIX_LMHEAD_W8', '1')}")
            factors.append(f"strix_nemochonk_draft_lmhead={os.environ.get('VLLM_STRIX_NEMOCHONK_DRAFT_LMHEAD', 'w4')}")
            factors.append(f"strix_nemochonk_dense_w8={os.environ.get('VLLM_STRIX_NEMOCHONK_DENSE_W8', '0')}")
            factors.append(f"strix_nemochonk_pipe={os.environ.get('VLLM_STRIX_PREFILL_AR_PIPE', '1')}")
            factors.append(f"strix_nemochonk_mqa_hip={os.environ.get('VLLM_STRIX_NEMOCHONK_SPARSE_MQA_HIP', '1')}")
            factors.append(f"strix_nemochonk_w8_pad={os.environ.get('VLLM_STRIX_W8_PAD', '1')}")
            factors.append("strix_nemochonk_gate_skinny=1")
            factors.append(f"strix_nemochonk_gate_bf16={os.environ.get('VLLM_STRIX_NEMOCHONK_GATE_BF16', '1')}")
            factors.append("strix_nemochonk_pad2048=1")
        return factors

    _aot_factors_with_nemochonk._strix_nemochonk_key = True
    vcache.aot_compile_hash_factors = _aot_factors_with_nemochonk


def register() -> None:
    _patch_compile_cache_key()
    if os.environ.get("VLLM_STRIX_NEMOCHONK", "1") == "0":
        return
    try:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
        from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Static
        from vllm.models.mistral.mistral5 import quant_config as m5_qc
    except Exception as e:
        logger.debug("strix nemochonk: not patched (%s)", e)
        return

    cfg_cls = m5_qc.Mistral5QuantConfig
    if not getattr(cfg_cls, "_strix_nemochonk", False):
        orig = cfg_cls.get_quant_method

        def get_quant_method(self, layer, prefix):
            if isinstance(layer, RoutedExperts):
                moe_cfg = layer.moe_config
                if getattr(moe_cfg, "w13_num_shards", 2) == 1:
                    return StrixNemoChonkMoEMethod(moe_cfg)
            method = orig(self, layer, prefix)
            from vllm_strix.quant.w8 import maybe_lm_head

            method = maybe_lm_head(layer, method)
            if (
                type(method).__name__ == "ModelOptLinearMethod"
                and getattr(method, "spec", None) is not None
                and method.spec.weight == kMxfp8Static
            ):
                method.__class__ = StrixNemoChonkMxfp8LinearMethod
            return method

        cfg_cls.get_quant_method = get_quant_method
        cfg_cls._strix_nemochonk = True

    _patch_gate_linear_skinny()
    _patch_sparse_mqa_prefill()
    _patch_mtp_draft_head_and_argmax()
    _patch_causal_lm_dense_and_pipe()
    logger.info("vllm-strix: registered Mistral 5 (NemoChonk) gfx1151 full acceleration")
