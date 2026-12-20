# SPDX-License-Identifier: Apache-2.0
"""ROCm/gfx1151 optimizations for Qwen4Exp (Qwen3.8-Flash-Next).

1. Route QSA paged sparse GQA (head_dim=256, group_size<=16, BF16) to the native
   8-wave RDNA 3.5 WMMA HIP kernel ``strix::qsa_sparse_gqa_bf16`` (4-6x faster than
   Triton on 4K prefill chunks, zero VGPR spills).
2. Enable ``StrixInt8LMHeadMethod`` on ``Qwen4ExpForConditionalGeneration`` and
   ``Qwen4ExpMTP`` when ``VLLM_STRIX_LMHEAD_W8=1`` (default), since Qwen4Exp constructs
   ``ParallelLMHead`` without passing ``quant_config``.
"""

from __future__ import annotations

import os
from functools import wraps

import torch
from vllm.logger import init_logger

logger = init_logger("vllm.strix.qwen38")


def _patch_qsa_attention() -> None:
    if os.environ.get("VLLM_STRIX_QSA_WMMA", "1") == "0":
        return
    try:
        import vllm.models.qwen4_exp.amd.ops.qsa as qsa_ops
    except ImportError:
        return
    if getattr(qsa_ops, "_strix_qsa_wmma", False):
        return

    orig = qsa_ops.qsa_sparse_paged_attention

    @wraps(orig)
    def qsa_sparse_paged_attention(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        logical_indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            q.is_cuda
            and q.dtype == torch.bfloat16
            and k_cache.dtype == torch.bfloat16
            and v_cache.dtype == torch.bfloat16
            and q.ndim == 3
            and q.shape[2] == 256
            and q.shape[1] % k_cache.shape[2] == 0
            and (q.shape[1] // k_cache.shape[2]) <= 16
        ):
            if out is None:
                out = torch.empty_like(q)
            if q.shape[0] > 0:
                torch.ops.strix.qsa_sparse_gqa_bf16(
                    q, k_cache, v_cache, logical_indices, block_table, token_to_req, out, 0
                )
            return out
        return orig(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out)

    qsa_ops.qsa_sparse_paged_attention = qsa_sparse_paged_attention
    qsa_ops._strix_qsa_wmma = True
    logger.info("vllm-strix: Qwen4Exp QSA sparse paged attention routed to strix::qsa_sparse_gqa_bf16")


def _patch_lm_head() -> None:
    if os.environ.get("VLLM_STRIX_LMHEAD_W8", "1") != "1":
        return
    try:
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            UnquantizedEmbeddingMethod,
        )
        from vllm.models.qwen4_exp.amd import model as q4_model
        from vllm.models.qwen4_exp.amd import mtp as q4_mtp
        from vllm_strix.quant.w8 import StrixInt8LMHeadMethod
    except ImportError:
        return

    def _wrap_init(cls):
        if getattr(cls, "_strix_lmhead_w8", False):
            return
        orig_init = cls.__init__

        @wraps(orig_init)
        def init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            head = getattr(self, "lm_head", None)
            if (
                isinstance(head, ParallelLMHead)
                and type(getattr(head, "quant_method", None)) is UnquantizedEmbeddingMethod
            ):
                head.quant_method = StrixInt8LMHeadMethod()
                logger.info("vllm-strix: enabled StrixInt8LMHeadMethod on %s.lm_head", cls.__name__)

        cls.__init__ = init
        cls._strix_lmhead_w8 = True

    for cls in (
        getattr(q4_model, "Qwen4ExpForConditionalGeneration", None),
        getattr(q4_model, "Qwen4ExpForCausalLM", None),
        getattr(q4_mtp, "Qwen4ExpMTP", None),
    ):
        if cls is not None:
            _wrap_init(cls)


def _patch_qsa_ring_capacity() -> None:
    """Ensure QSARawKeyCache ring capacity divides vLLM's Mamba-aligned attention block size.

    For MTP k=5 with compress_ratio=4, span=9 rounds to 12, which does not divide the
    64-aligned attention block size (1664). Rounding capacity up to the smallest multiple
    of compress_ratio that divides block_size (16) satisfies both CircularBufferSpec
    and every kernel reading state_cache.shape[1].
    """
    try:
        from vllm.models.qwen4_exp.common import qsa_indexer as qi
        from vllm.utils.math_utils import round_up
        from vllm.v1.kv_cache_interface import CircularBufferSpec
    except ImportError:
        return

    cls = qi.QSARawKeyCache
    if getattr(cls, "_strix_ring_cap", False) or not hasattr(cls, "get_kv_cache_spec"):
        return
    orig = cls.get_kv_cache_spec

    @wraps(orig)
    def get_kv_cache_spec(self, vllm_config):
        span = self.compress_ratio + vllm_config.num_speculative_tokens
        capacity = round_up(span, self.compress_ratio)
        bs = self.cache_config.block_size
        if bs % capacity == 0:
            return orig(self, vllm_config)
        # Pick the smallest multiple of compress_ratio >= capacity that divides block_size.
        cap = capacity
        while cap <= bs and bs % cap != 0:
            cap += self.compress_ratio
        if cap > bs:
            return orig(self, vllm_config)
        logger.info(
            "vllm-strix: widened QSA ring capacity %d -> %d to divide attention block_size %d",
            capacity, cap, bs,
        )
        return CircularBufferSpec(
            block_size=cap,
            num_kv_heads=1,
            head_size=self.head_size,
            head_size_v=0,
            dtype=self.dtype,
        )

    cls.get_kv_cache_spec = get_kv_cache_spec
    cls._strix_ring_cap = True


def _patch_qwen4_moe_alias() -> None:
    """Alias official Qwen4 (`qwen4_moe` / `Qwen4Moe*`) onto vLLM's `qwen4_exp` AMD backend."""
    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        from transformers.models.qwen4_exp.configuration_qwen4_exp import (
            Qwen4ExpConfig,
            Qwen4ExpTextConfig,
            Qwen4ExpVisionConfig,
        )
    except ImportError:
        return

    def _normalize_qwen4_cfg(cfg):
        mt = getattr(cfg, "model_type", None)
        archs = list(getattr(cfg, "architectures", None) or [])
        if mt in ("qwen4_moe", "qwen4_moe_text") or any(
            isinstance(a, str) and a.startswith("Qwen4Moe") for a in archs
        ):
            if mt == "qwen4_moe":
                cfg.model_type = "qwen4_exp"
            elif mt == "qwen4_moe_text":
                cfg.model_type = "qwen4_exp_text"
            if archs:
                cfg.architectures = [
                    a.replace("Qwen4Moe", "Qwen4Exp") if isinstance(a, str) else a
                    for a in archs
                ]
            tc = getattr(cfg, "text_config", None)
            if tc is not None and getattr(tc, "model_type", None) == "qwen4_moe_text":
                tc.model_type = "qwen4_exp_text"
            vc = getattr(cfg, "vision_config", None)
            if vc is not None and getattr(vc, "model_type", None) == "qwen4_moe_vision":
                vc.model_type = "qwen4_exp_vision"
        return cfg

    class _Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
        def __init__(self, *args, **kwargs):
            kwargs["model_type"] = "qwen4_exp_vision"
            super().__init__(*args, **kwargs)
            self.model_type = "qwen4_exp_vision"

    class _Qwen4MoeTextConfig(Qwen4ExpTextConfig):
        def __init__(self, *args, **kwargs):
            kwargs["model_type"] = "qwen4_exp_text"
            super().__init__(*args, **kwargs)
            self.model_type = "qwen4_exp_text"

    class _Qwen4MoeConfig(Qwen4ExpConfig):
        def __init__(self, *args, **kwargs):
            kwargs["model_type"] = "qwen4_exp"
            if isinstance(kwargs.get("text_config"), dict):
                tc = dict(kwargs["text_config"])
                if tc.get("model_type") == "qwen4_moe_text":
                    tc["model_type"] = "qwen4_exp_text"
                kwargs["text_config"] = tc
            if isinstance(kwargs.get("vision_config"), dict):
                vc = dict(kwargs["vision_config"])
                if vc.get("model_type") == "qwen4_moe_vision":
                    vc["model_type"] = "qwen4_exp_vision"
                kwargs["vision_config"] = vc
            if isinstance(kwargs.get("architectures"), list):
                kwargs["architectures"] = [
                    a.replace("Qwen4Moe", "Qwen4Exp") if isinstance(a, str) else a
                    for a in kwargs["architectures"]
                ]
            super().__init__(*args, **kwargs)
            _normalize_qwen4_cfg(self)

    for alias, cls in (
        ("qwen4_moe", _Qwen4MoeConfig),
        ("qwen4_moe_text", _Qwen4MoeTextConfig),
        ("qwen4_moe_vision", _Qwen4MoeVisionConfig),
    ):
        try:
            CONFIG_MAPPING.register(alias, cls, exist_ok=True)
        except Exception:
            pass

    try:
        import vllm.transformers_utils.config as vcfg
    except ImportError:
        return

    if not getattr(vcfg.get_config, "_strix_qwen4_alias", False):
        orig_get_config = vcfg.get_config

        @wraps(orig_get_config)
        def _get_config_with_qwen4(*args, **kwargs):
            # Ensure qwen4_moe -> qwen4_exp normalization runs BEFORE any hf_config_override
            # (e.g. SpeculativeConfig MTP conversion).
            override = kwargs.get("hf_config_override")
            if override is not None:
                def _wrapped_override(cfg):
                    return override(_normalize_qwen4_cfg(cfg))
                kwargs = dict(kwargs)
                kwargs["hf_config_override"] = _wrapped_override
            cfg = orig_get_config(*args, **kwargs)
            return _normalize_qwen4_cfg(cfg)

        _get_config_with_qwen4._strix_qwen4_alias = True
        vcfg.get_config = _get_config_with_qwen4
        for mod_name in ("vllm.config.model", "vllm.tokenizers.registry"):
            try:
                import sys

                mod = sys.modules.get(mod_name)
                if mod is not None and getattr(mod, "get_config", None) is orig_get_config:
                    mod.get_config = _get_config_with_qwen4
            except Exception:
                pass
        logger.info("vllm-strix: registered qwen4_moe -> qwen4_exp config/model alias")

    try:
        from vllm.model_executor.models.registry import ModelRegistry

        for alias, target in (
            ("Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration"),
            ("Qwen4MoeForCausalLM", "Qwen4ExpForCausalLM"),
            ("Qwen4MoeMTP", "Qwen4ExpMTP"),
        ):
            if alias not in ModelRegistry.get_supported_archs():
                ModelRegistry.register_model(alias, f"vllm.models.qwen4_exp:{target}")
    except Exception:
        pass


def _patch_modelopt_nvfp4_moe() -> None:
    """Wire ModelOptNvFp4FusedMoE (e.g. RadixArk/Qwen4-35B-A3B-NVFP4) to strix::moe_nvfp4 on gfx1151."""
    try:
        from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
        from vllm.model_executor.layers.fused_moe.config import (
            FUSED_MOE_UNQUANTIZED_CONFIG,
        )
        from vllm.model_executor.layers.quantization import modelopt as mo
        from vllm.model_executor.utils import retire_parameter
    except ImportError as exc:
        logger.warning("vllm-strix: _patch_modelopt_nvfp4_moe import failed: %s", exc)
        return

    cls = getattr(mo, "ModelOptNvFp4FusedMoE", None)
    if cls is None or getattr(cls, "_strix_nvfp4", False):
        return

    import vllm_strix.ops  # noqa: F401

    def _safe_direct_scale(gs: torch.Tensor, name: str) -> torch.Tensor:
        gs_f = gs.float()
        bad = (~torch.isfinite(gs_f)) | (gs_f.abs() <= 1e-12)
        if bool(bad.any()):
            logger.warning_once(
                "strix modelopt nvfp4: %s has non-finite/zero scales; clamping to 1.0",
                name,
            )
            gs_f = torch.where(bad, torch.ones_like(gs_f), gs_f)
        return gs_f.contiguous()

    def _nvfp4_init(self, quant_config, moe_config, scale_encoding=None):
        FusedMoEMethodBase.__init__(self, moe_config)
        self.quant_config = quant_config
        self.use_a16 = True
        self.uses_input_scales = False
        self.per_token_activation = False
        self.nvfp4_backend = None
        self.use_global_sf = False
        self.csf_scales = False
        self.moe_kernel = None

    def _nvfp4_process_weights(self, layer) -> None:
        s13 = layer.w13_weight_scale.data
        gs13_raw = layer.w13_weight_scale_2.data
        if self.moe.is_act_and_mul and gs13_raw.ndim >= 2 and gs13_raw.shape[-1] == 2:
            gs1 = gs13_raw[:, 0].float()
            gs3 = gs13_raw[:, 1].float()
            valid = (
                torch.isfinite(gs1)
                & torch.isfinite(gs3)
                & (gs1.abs() > 1e-12)
                & (gs3.abs() > 1e-12)
            )
            if bool(valid.all()) and not torch.allclose(gs1, gs3):
                # ModelOpt weight_scale_2 is direct multiplicative (w = q * s * gs).
                # Normalize to max(|gs1|, |gs3|) so |gs_i / gs_common| <= 1.0 (zero FP8 overflow).
                I = s13.shape[1] // 2
                gs_common = torch.maximum(gs1.abs(), gs3.abs()).clamp_min(1e-12)
                r1 = (gs1 / gs_common).unsqueeze(-1).unsqueeze(-1)
                r3 = (gs3 / gs_common).unsqueeze(-1).unsqueeze(-1)
                s13_f = s13.float()
                s13_f[:, :I, :] *= r1
                s13_f[:, I:, :] *= r3
                s13 = s13_f.to(torch.float8_e4m3fn)
                gs13_use = gs_common
                logger.info_once(
                    "strix modelopt nvfp4: rescaled distinct gate/up weight_scale_2 into w13_weight_scale"
                )
            else:
                gs13_use = gs1
        else:
            gs13_use = gs13_raw.reshape(-1).float()

        layer.strix_w13 = layer.w13_weight.data.contiguous()
        layer.strix_s13 = s13.view(torch.uint8).contiguous()
        layer.strix_gs13 = _safe_direct_scale(gs13_use, "w13_weight_scale_2")
        layer.strix_w2 = layer.w2_weight.data.contiguous()
        layer.strix_s2 = layer.w2_weight_scale.data.view(torch.uint8).contiguous()
        layer.strix_gs2 = _safe_direct_scale(
            layer.w2_weight_scale_2.data.reshape(-1), "w2_weight_scale_2"
        )
        for unused in ("w13_input_scale", "w2_input_scale"):
            if hasattr(layer, unused):
                retire_parameter(layer, unused)
        self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    def _nvfp4_get_quant_config(self, layer):
        return FUSED_MOE_UNQUANTIZED_CONFIG

    def _nvfp4_apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if getattr(layer, "apply_router_weight_on_input", False):
            raise NotImplementedError(
                "strix modelopt nvfp4: apply_router_weight_on_input is not supported"
            )
        limit = float(
            getattr(layer, "swiglu_limit", None)
            or getattr(self.moe, "swiglu_limit", 0.0)
            or 0.0
        )
        return torch.ops.strix.moe_nvfp4(
            x,
            topk_weights,
            topk_ids,
            layer.strix_w13,
            layer.strix_s13,
            layer.strix_gs13,
            layer.strix_w2,
            layer.strix_s2,
            layer.strix_gs2,
            layer.expert_map,
            0.0,
            0.0,
            False,
            limit,
        )

    cls.__init__ = _nvfp4_init
    cls.process_weights_after_loading = _nvfp4_process_weights
    cls.get_fused_moe_quant_config = _nvfp4_get_quant_config
    cls.apply = _nvfp4_apply
    cls._strix_nvfp4 = True
    logger.info("vllm-strix: wired ModelOptNvFp4FusedMoE -> strix::moe_nvfp4")


def _patch_unquantized_bf16_moe() -> None:
    """Wire UnquantizedFusedMoEMethod (e.g. Qwen4-35B-A3B BF16) to strix::moe_bf16 on gfx1151."""
    if os.environ.get("VLLM_STRIX_MOE_BF16", "1") == "0":
        return
    try:
        from vllm.model_executor.layers.fused_moe import UnquantizedFusedMoEMethod
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    except ImportError as exc:
        logger.warning("vllm-strix: _patch_unquantized_bf16_moe import failed: %s", exc)
        return

    if getattr(UnquantizedFusedMoEMethod, "_strix_bf16", False):
        return

    import vllm_strix.ops  # noqa: F401

    orig_process = UnquantizedFusedMoEMethod.process_weights_after_loading
    orig_apply = UnquantizedFusedMoEMethod.apply
    pad_mode = os.environ.get("VLLM_STRIX_MOE_BF16_PAD", "1").strip().lower()
    w2_pad_elems = int(os.environ.get("VLLM_STRIX_MOE_BF16_W2_PAD", "0"))

    def _bf16_process(self, layer) -> None:
        w13 = getattr(layer, "w13_weight", None)
        w2 = getattr(layer, "w2_weight", None)
        act = getattr(layer, "activation", MoEActivation.SILU)
        ok = (
            w13 is not None
            and w2 is not None
            and w13.dtype == torch.bfloat16
            and w2.dtype == torch.bfloat16
            and not self.moe.has_bias
            and self.moe.is_act_and_mul
            and act in (MoEActivation.SILU, "silu")
            and w13.shape[-1] % 32 == 0
            and w2.shape[-1] % 32 == 0
            and not getattr(layer, "apply_router_weight_on_input", False)
        )
        if not ok:
            layer._strix_moe_bf16 = False
            return orig_process(self, layer)

        # Avoid stock Triton padding/shuffling; optionally apply our tuned +128 B (+64 bf16) pad on w13
        # when H % 2048 == 0 to eliminate 4 KiB DRAM/MALL channel aliasing on gfx1151.
        if pad_mode != "0" and w13.shape[-1] % 2048 == 0 and w13.stride(-2) == w13.shape[-1]:
            E, N13, H = w13.shape
            padded = torch.empty((E, N13, H + 64), dtype=w13.dtype, device=w13.device)
            padded[:, :, :H].copy_(w13.data)
            layer.w13_weight = torch.nn.Parameter(padded[:, :, :H], requires_grad=False)
            del w13
        if w2_pad_elems > 0 and (w2_pad_elems & 7) == 0 and w2.stride(-2) == w2.shape[-1]:
            E, H, I = w2.shape
            padded2 = torch.empty((E, H, I + w2_pad_elems), dtype=w2.dtype, device=w2.device)
            padded2[:, :, :I].copy_(w2.data)
            layer.w2_weight = torch.nn.Parameter(padded2[:, :, :I], requires_grad=False)
            del w2
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        layer._strix_moe_bf16 = True
        logger.info_once(
            "vllm-strix: wired UnquantizedFusedMoEMethod -> strix::moe_bf16 (w13_ld=%d, w2_ld=%d)",
            int(layer.w13_weight.stride(-2)),
            int(layer.w2_weight.stride(-2)),
        )

    def _bf16_apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            getattr(layer, "_strix_moe_bf16", False)
            and x.dtype == torch.bfloat16
        ):
            limit = float(
                getattr(layer, "swiglu_limit", None)
                or getattr(self.moe, "swiglu_limit", 0.0)
                or 0.0
            )
            return torch.ops.strix.moe_bf16(
                x,
                topk_weights,
                topk_ids,
                layer.w13_weight,
                layer.w2_weight,
                layer.expert_map,
                limit,
            )
        return orig_apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)

    UnquantizedFusedMoEMethod.process_weights_after_loading = _bf16_process
    UnquantizedFusedMoEMethod.apply = _bf16_apply
    UnquantizedFusedMoEMethod._strix_bf16 = True
    logger.info("vllm-strix: enabled UnquantizedFusedMoEMethod -> strix::moe_bf16 hook")


def _patch_qwen4_dflash2_aux() -> None:
    """Enable DFlash / DFlash2 speculative decoding on Qwen4Exp (Qwen4-35B-A3B).

    1. Allow `dflash` speculative method in `Qwen4ExpForConditionalGenerationConfig`.
    2. Implement `SupportsEagle3` auxiliary hidden-state extraction on `Qwen4ExpModel` /
       `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration`, collapsing the 4-stream
       hyper-connection state `[T, hc_count * H]` -> `[T, H]` (default: mean across streams,
       configurable via `VLLM_STRIX_QWEN4_AUX_MODE=mean|sum|s0|mix`).
    """
    try:
        from itertools import islice

        from vllm.distributed import get_pp_group
        from vllm.model_executor.models import config as model_cfg_mod
        from vllm.models.common.ops.sequence_parallel import sp_all_gather
        from vllm.models.qwen4_exp.amd import model as q4_model
        from vllm.models.qwen4_exp.amd.ops.hc import grouped_gemma_rmsnorm
        from vllm.models.qwen4_exp.amd.ops.sequence_parallel import sp_shard
        from vllm.sequence import IntermediateTensors
    except ImportError:
        return

    cfg_cls = getattr(model_cfg_mod, "Qwen4ExpForConditionalGenerationConfig", None)
    if cfg_cls is not None and not getattr(cfg_cls, "_strix_dflash", False):
        orig_verify = cfg_cls.verify_and_update_config

        @staticmethod
        def _verify_with_dflash(vllm_config):
            spec = vllm_config.speculative_config
            if spec is not None and getattr(spec, "method", None) in ("dflash", "dflash2"):
                vllm_config.speculative_config = None
                try:
                    return orig_verify(vllm_config)
                finally:
                    vllm_config.speculative_config = spec
            return orig_verify(vllm_config)

        cfg_cls.verify_and_update_config = _verify_with_dflash
        cfg_cls._strix_dflash = True

    m_cls = getattr(q4_model, "Qwen4ExpModel", None)
    lm_cls = getattr(q4_model, "Qwen4ExpForCausalLM", None)
    cg_cls = getattr(q4_model, "Qwen4ExpForConditionalGeneration", None)
    if m_cls is None or getattr(m_cls, "_strix_aux_hidden", False):
        return

    orig_m_init = m_cls.__init__

    @wraps(orig_m_init)
    def _m_init(self, *args, **kwargs):
        orig_m_init(self, *args, **kwargs)
        self.aux_hidden_state_layers = ()

    def _m_forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ):
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if self.use_hc_sequence_parallel:
                hidden_states = sp_shard(hidden_states)
            hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        full_num_tokens = positions.shape[-1]
        aux_layers = getattr(self, "aux_hidden_state_layers", ())
        aux_mode = os.environ.get("VLLM_STRIX_QWEN4_AUX_MODE", "norm_mean")
        if aux_mode.startswith("file:"):
            try:
                with open(aux_mode[5:]) as _f:
                    aux_mode = _f.read().strip() or "mean"
            except OSError:
                aux_mode = "mean"
        aux_hidden_states: list[torch.Tensor] = []

        block_output = None
        injection = None
        last_layer = None
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            want_aux = False
            if aux_layers:
                if aux_mode.startswith("pre_"):
                    want_aux = (layer_idx + 1) in aux_layers
                else:
                    want_aux = layer_idx in aux_layers
            if want_aux:
                mode_key = aux_mode[4:] if aux_mode.startswith("pre_") else aux_mode
                if mode_key == "mlp_out" and block_output is not None:
                    aux_h = block_output
                    if self.use_hc_sequence_parallel:
                        aux_h = sp_all_gather(aux_h)[:full_num_tokens]
                else:
                    if block_output is not None and injection is not None:
                        hidden_states = layer.attn_hyper_connection.combine(
                            hidden_states, block_output, injection
                        )
                        block_output = None
                        injection = None
                    if mode_key == "mix":
                        _, aux_h, _ = layer.attn_hyper_connection.mix(hidden_states)
                        if self.use_hc_sequence_parallel:
                            aux_h = sp_all_gather(aux_h)[:full_num_tokens]
                    elif mode_key == "final_mix" and self.hyper_connection_mixer is not None:
                        _, aux_h, _ = self.hyper_connection_mixer.mix(hidden_states)
                        if self.use_hc_sequence_parallel:
                            aux_h = sp_all_gather(aux_h)[:full_num_tokens]
                    elif mode_key == "norm_mean":
                        xn = grouped_gemma_rmsnorm(
                            hidden_states,
                            layer.attn_hyper_connection.hc_norm.weight,
                            self.config.rms_norm_eps,
                            self.config.hc_count,
                        )
                        if self.use_hc_sequence_parallel:
                            xn = sp_all_gather(xn)[:full_num_tokens]
                        aux_h = xn.unflatten(
                            -1, (self.config.hc_count, self.config.hidden_size)
                        ).mean(dim=-2)
                    else:
                        h_aux = hidden_states
                        if self.use_hc_sequence_parallel:
                            h_aux = sp_all_gather(h_aux)[:full_num_tokens]
                        if mode_key == "sum":
                            aux_h = h_aux.unflatten(
                                -1, (self.config.hc_count, self.config.hidden_size)
                            ).sum(dim=-2)
                        elif mode_key in ("s0", "s1", "s2", "s3"):
                            si = int(mode_key[1])
                            H = self.config.hidden_size
                            aux_h = h_aux[:, si * H : (si + 1) * H].contiguous()
                        else:
                            aux_h = h_aux.unflatten(
                                -1, (self.config.hc_count, self.config.hidden_size)
                            ).mean(dim=-2)
                aux_hidden_states.append(aux_h)

            last_layer = layer
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                if self.use_hc_sequence_parallel:
                    deepstack_embed = sp_shard(deepstack_embed)
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed

        if not get_pp_group().is_last_rank:
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors({"hidden_states": hidden_states})

        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if self.use_hc_sequence_parallel:
            if self._mtp_hidden_buffer is not None:
                hidden_size = self.config.hidden_size
                packed_hidden_states = torch.cat(
                    [sample_hidden_states, multi_hidden], dim=-1
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)[
                    :full_num_tokens
                ]
                sample_hidden_states, multi_hidden = packed_hidden_states.split(
                    [hidden_size, self.config.hc_count * hidden_size], dim=-1
                )
                sample_hidden_states = sample_hidden_states.contiguous()
            else:
                sample_hidden_states = sp_all_gather(sample_hidden_states)[
                    :full_num_tokens
                ]
        if self._mtp_hidden_buffer is not None:
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if aux_hidden_states:
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states

    m_cls.__init__ = _m_init
    m_cls.forward = _m_forward
    m_cls._strix_aux_hidden = True

    if lm_cls is not None:
        lm_cls.supports_eagle3 = True
        lm_cls.has_own_lm_head = False
        lm_cls.has_own_embed_tokens = False
        lm_cls.set_aux_hidden_state_layers = lambda self, layers: setattr(
            self.model, "aux_hidden_state_layers", tuple(layers)
        )
        lm_cls.get_eagle3_default_aux_hidden_state_layers = lambda self: (
            2,
            len(self.model.layers) // 2,
            len(self.model.layers) - 3,
        )

    if cg_cls is not None:
        cg_cls.supports_eagle3 = True
        cg_cls.has_own_lm_head = False
        cg_cls.has_own_embed_tokens = False
        cg_cls.set_aux_hidden_state_layers = lambda self, layers: setattr(
            self.language_model.model, "aux_hidden_state_layers", tuple(layers)
        )
        cg_cls.get_eagle3_default_aux_hidden_state_layers = lambda self: (
            2,
            len(self.language_model.model.layers) // 2,
            len(self.language_model.model.layers) - 3,
        )

    logger.info("vllm-strix: enabled DFlash2 / SupportsEagle3 aux hidden states on Qwen4Exp")


def _patch_qwen4_dense_w8() -> None:
    """Optimize large BF16 dense linears in Qwen4 + DFlash2 for gfx1151 decode.

    Controlled by `VLLM_STRIX_QWEN4_DENSE_W8`:
      - `0` (default): **100% bit-exact BF16** with +128 B row-stride padding on `K % 2048 == 0`
        weights (eliminates 4 KiB DRAM/MALL bank aliasing: ~187 -> 215+ GB/s) and
        `strix::gemv_skinny` on skinny-wide `N <= 512, K >= 4096` HC down projections at `M <= 8`.
      - `attn`: online per-channel symmetric INT8 (`StrixOnlineInt8LinearMethod`, +128 B pad) on
        target GDN/QSA projections only, keeping Hyper-Connections & DFlash2 in exact padded BF16
        (preserves full DFlash2 acceptance while halving GDN/QSA weight bandwidth).
      - `1`: online per-channel symmetric INT8 on all large target + DFlash2 dense linears.
    """
    mode = os.environ.get("VLLM_STRIX_QWEN4_DENSE_W8", "0").strip().lower()
    if mode == "off":
        return
    try:
        import torch.nn.functional as F
        from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
        from vllm.model_executor.models import qwen3_dflash2 as q3_df2
        from vllm.models.qwen4_exp.amd import model as q4_model
        import vllm_strix.ops as strix_ops
        from vllm_strix.quant.w8 import StrixOnlineInt8LinearMethod
    except ImportError as exc:
        logger.warning("vllm-strix: _patch_qwen4_dense_w8 import failed: %s", exc)
        return

    class _StrixPaddedBf16LinearMethod(UnquantizedLinearMethod):
        """Bit-exact BF16 linear with +128 B row padding for K % 2048 == 0 and skinny GEMV for HC down."""

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            super().process_weights_after_loading(layer)
            w = layer.weight.data
            if w.ndim == 2 and w.dtype == torch.bfloat16 and w.shape[1] % 2048 == 0:
                N, K = w.shape
                padded = torch.empty((N, K + 64), dtype=w.dtype, device=w.device)
                padded[:, :K].copy_(w)
                layer.weight = torch.nn.Parameter(padded[:, :K], requires_grad=False)
                layer._strix_skinny_ok = (N <= 512 and K >= 4096)
            else:
                layer._strix_skinny_ok = False

        def apply(self, layer, x, bias=None):
            if (
                bias is None
                and getattr(layer, "_strix_skinny_ok", False)
                and x.ndim == 2
                and x.dtype == torch.bfloat16
                and 1 <= x.shape[0] <= strix_ops.SKINNY_MAX_M
            ):
                return torch.ops.strix.gemv_skinny(x, layer.weight, True)
            return F.linear(x, layer.weight, bias)

    min_elems = int(os.environ.get("VLLM_STRIX_QWEN4_DENSE_W8_MIN_ELEMS", "2000000"))
    skip_hc = os.environ.get("VLLM_STRIX_QWEN4_DENSE_W8_SKIP_HC", "0") == "1"

    def _convert_linears(root, *, is_dflash: bool = False) -> tuple[int, int]:
        n_w8 = 0
        n_bf = 0
        for name, mod in root.named_modules():
            if not isinstance(mod, LinearBase):
                continue
            if type(getattr(mod, "quant_method", None)) is not UnquantizedLinearMethod:
                continue
            low = name.lower()
            if any(k in low for k in ("visual", "vision", "merger", "indexer", "ple", "conv")):
                continue
            if is_dflash and "qkv_proj" in low:
                # DFlash2 stacks k/v slices directly from layer.self_attn.qkv_proj.weight.
                continue
            if low.endswith(".gate") or ".mlp.gate" in low or "shared_expert_gate" in low:
                continue
            w = getattr(mod, "weight", None)
            if w is None or w.ndim != 2 or w.shape[1] % 16 != 0 or w.numel() < min_elems:
                continue
            use_w8 = False
            if mode == "1":
                use_w8 = not (skip_hc and "hyper_connection" in low)
            elif mode == "attn":
                use_w8 = (not is_dflash) and ("linear_attn" in low or "self_attn" in low)
            if use_w8:
                mod.quant_method = StrixOnlineInt8LinearMethod()
                n_w8 += 1
            elif w.dtype == torch.bfloat16 and w.shape[1] % 2048 == 0:
                mod.quant_method = _StrixPaddedBf16LinearMethod()
                n_bf += 1
        return n_w8, n_bf

    def _wrap_init(cls, *, is_dflash: bool = False):
        if cls is None or getattr(cls, "_strix_dense_w8", False):
            return
        orig_init = cls.__init__

        @wraps(orig_init)
        def init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            if is_dflash and os.environ.get("VLLM_STRIX_GLIMMER_OPT", "off").strip().lower() not in ("", "off"):
                return
            n_w8, n_bf = _convert_linears(self, is_dflash=is_dflash)
            if n_w8 or n_bf:
                logger.info(
                    "vllm-strix: Qwen4 dense opt in %s -> %d INT8 + %d padded-BF16 linears (mode=%s)",
                    cls.__name__,
                    n_w8,
                    n_bf,
                    mode,
                )

        cls.__init__ = init
        cls._strix_dense_w8 = True

    for cls, is_df in (
        (getattr(q4_model, "Qwen4ExpForConditionalGeneration", None), False),
        (getattr(q4_model, "Qwen4ExpForCausalLM", None), False),
        (getattr(q3_df2, "DFlash2Qwen3ForCausalLM", None), True),
    ):
        _wrap_init(cls, is_dflash=is_df)


def _patch_qwen4_compile_cache_key() -> None:
    """Include Qwen4 strix env knobs in vLLM's AOT compile cache key so toggling
    `VLLM_STRIX_QWEN4_DENSE_W8` or `VLLM_STRIX_QWEN4_AUX_MODE` never replays a stale graph.
    """
    try:
        from vllm.compilation import caching as vcache
    except ImportError:
        return
    orig = getattr(vcache, "aot_compile_hash_factors", None)
    if orig is None or getattr(orig, "_strix_qwen4_key", False):
        return

    @wraps(orig)
    def _aot_factors_with_strix(vllm_config):
        factors = list(orig(vllm_config))
        aux = os.environ.get("VLLM_STRIX_QWEN4_AUX_MODE", "norm_mean")
        w8 = os.environ.get("VLLM_STRIX_QWEN4_DENSE_W8", "0")
        mbf = os.environ.get("VLLM_STRIX_MOE_BF16", "1")
        factors.append(f"strix_qwen4_aux={aux}")
        factors.append(f"strix_qwen4_dense_w8_v2={w8}")
        factors.append(f"strix_moe_bf16={mbf}")
        return factors

    _aot_factors_with_strix._strix_qwen4_key = True
    vcache.aot_compile_hash_factors = _aot_factors_with_strix


def _normalize_qwen4_chat_template(tpl: str | None) -> str | None:
    """Map OpenAI-standard reasoning_effort aliases (medium/minimal/none/max) onto Qwen4's
    native (xhigh/high/low/off) set so clients like Hermes work out of the box without editing
    chat_template.jinja on disk.
    """
    if not isinstance(tpl, str):
        return tpl
    needle = "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
    if needle not in tpl or "reasoning_effort == 'medium'" in tpl:
        return tpl
    alias_block = (
        "{%- if reasoning_effort == 'medium' -%}\n"
        "    {%- set reasoning_effort = 'high' -%}\n"
        "{%- elif reasoning_effort == 'minimal' -%}\n"
        "    {%- set reasoning_effort = 'low' -%}\n"
        "{%- elif reasoning_effort == 'none' -%}\n"
        "    {%- set reasoning_effort = 'off' -%}\n"
        "{%- elif reasoning_effort == 'max' -%}\n"
        "    {%- set reasoning_effort = 'xhigh' -%}\n"
        "{%- endif -%}\n"
    )
    return tpl.replace(needle, alias_block + needle, 1)


def _patch_qwen4_chat_template_efforts() -> None:
    try:
        from vllm.renderers import hf as vhf
    except ImportError:
        return
    orig = getattr(vhf, "resolve_chat_template", None)
    if orig is None or getattr(orig, "_strix_qwen4_efforts", False):
        return

    @wraps(orig)
    def _resolve_with_qwen4_efforts(*args, **kwargs):
        return _normalize_qwen4_chat_template(orig(*args, **kwargs))

    _resolve_with_qwen4_efforts._strix_qwen4_efforts = True
    vhf.resolve_chat_template = _resolve_with_qwen4_efforts
    logger.info("vllm-strix: enabled Qwen4 chat_template reasoning_effort alias normalization")


def register() -> None:
    if os.environ.get("VLLM_STRIX_QWEN38", "1") == "0":
        return
    _patch_qwen4_moe_alias()
    _patch_modelopt_nvfp4_moe()
    _patch_unquantized_bf16_moe()
    _patch_qwen4_dflash2_aux()
    _patch_qsa_attention()
    _patch_lm_head()
    _patch_qsa_ring_capacity()
    _patch_qwen4_dense_w8()
    _patch_qwen4_compile_cache_key()
    _patch_qwen4_chat_template_efforts()
