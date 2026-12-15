# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash on gfx1151 (vllm-strix). register() patches vLLM's V4.1 path where it is
CDNA-only, wrong or slow on RDNA 3.5; see docs in each module. VLLM_STRIX_DS41=0 turns all of it off."""
import os

from vllm.logger import init_logger

logger = init_logger("vllm.strix.ds41")


def _wo_a_fp8() -> bool:
    from vllm_strix.ds41 import wo_a

    return wo_a.ENABLED


def register() -> None:
    if os.environ.get("VLLM_STRIX_DS41", "1") == "0":
        return
    try:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
        from vllm.models.deepseek_v41 import quant_config as qc
    except Exception as e:  # vLLM without V4.1
        logger.debug("strix ds41: not patched (%s)", e)
        return
    # E8M0 scales (DeepSeek MX formats) for safetensors' bytes loader (--safetensors-load-strategy eager)
    import torch
    import safetensors.torch as st

    st._TYPES.setdefault("F8_E8M0", torch.float8_e8m0fnu)
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Static

    cfg_cls = qc.DeepseekV4FP8Config
    if getattr(cfg_cls, "_strix_ds41", False):
        return
    orig = cfg_cls.get_quant_method

    def get_quant_method(self, layer, prefix):
        if (isinstance(layer, RoutedExperts) and self.expert_dtype == "fp4"
                and not self._is_nvfp4_expert_layer(prefix)
                and not qc.is_layer_skipped(prefix=prefix, ignored_layers=self.ignored_layers,
                                            fused_mapping=self.packed_modules_mapping)):
            from vllm_strix.ds41.moe import StrixDs41MoEMethod

            return StrixDs41MoEMethod(layer.moe_config)
        method = orig(self, layer, prefix)
        from vllm_strix.quant.w8 import maybe_lm_head

        method = maybe_lm_head(layer, method)  # INT8 output head (VLLM_STRIX_LMHEAD_W8=0 keeps BF16)
        # MXFP8 dense layers -> strix FP8 GEMV/dequant (wo_a stays: vLLM's inverse-RoPE einsum reads it as BF16)
        if (os.environ.get("VLLM_STRIX_DS41_W8", "1") == "1" and type(method).__name__ == "ModelOptLinearMethod"
                and (not prefix.endswith("wo_a") or _wo_a_fp8()) and getattr(method, "spec", None) is not None
                and method.spec.weight == kMxfp8Static):
            from vllm_strix.ds41.linear import StrixMxfp8LinearMethod

            method.__class__ = StrixMxfp8LinearMethod
        return method

    cfg_cls.get_quant_method = get_quant_method
    cfg_cls._strix_ds41 = True
    from vllm_strix.ds41 import patches

    from vllm_strix.ds41.decode_gemv import patch_decode_gemv
    from vllm_strix.ds41.dump import patch_dump, patch_selfbench
    from vllm_strix.ds41.mhc import patch_mhc
    from vllm_strix.ds41.wo_a import patch_wo_a
    from vllm_strix.ds41.engram import patch_engram
    from vllm_strix.ds41.dfly_w8 import patch_dfly_w8, patch_dfly_w8_modules

    for fn in (patches.patch_decode_inv_rope, patches.patch_inverse_rope, patches.patch_sparse_prefill, patches.patch_indexer, patches.patch_indexer_logits, patches.patch_prefill_chunk_size, patches.patch_decoder_replay, patches.patch_reasoning_effort_aliases, patch_engram, patch_dump, patch_decode_gemv, patch_mhc, patch_wo_a, patch_selfbench, patch_dfly_w8, patch_dfly_w8_modules):
        try:
            fn()
        except Exception as e:
            logger.warning("strix ds41: %s failed: %s", fn.__name__, e)
    # mHC: vLLM picks TileLang kernels written for wave64; use its torch path until our fused seam kernel.
    try:
        import vllm.model_executor.layers.mhc as mhc

        mhc.HAS_TILELANG_MHC = False
    except Exception as e:
        logger.warning("strix ds41: could not switch mHC to the torch path: %s", e)
