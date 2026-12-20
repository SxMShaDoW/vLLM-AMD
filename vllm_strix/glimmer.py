# SPDX-License-Identifier: Apache-2.0
"""ROCm/gfx1151 optimizations for Muse-Glimmer-1.5-30B + DFlash-2 assistant.

Controlled by environment variables:
  VLLM_STRIX_GLIMMER_OPT:
    - off (default): disabled (no effect on other models)
    - lossless: 100% bit-exact BF16 target model (zero target KLD) + quantized DFlash-2 draft
      (default W8, ~2x faster draft with identical target distribution) + prefill USB4 AR overlap
    - w8: online per-channel symmetric INT8 (W8A16, ~0.001 KLD, Q8_0 equivalent) on target + draft,
      powered by the single-pass RDNA 3.5 M=1..32 WMMA kernel (~235-248 GB/s at M=16!)
    - w4: online clipped-RTN INT4 g128 (W4A16) on target dense linears, powered by w4_g128_wmma_bf16
    - gptq:<dir>: calibrated GPTQ INT4 g128 loaded from <dir>/r<rank>/<prefix>.pt
  VLLM_STRIX_GLIMMER_DRAFT_OPT: bf16 | w8 | w4 (defaults: w8 for lossless/w8, w4 for w4/gptq)
  VLLM_STRIX_GLIMMER_LMHEAD_OPT: bf16 | w8 | w4 (defaults: bf16 for lossless, w8 for w8/w4/gptq)
  VLLM_STRIX_GLIMMER_GPTQ_CALIB: <dir> (collects BF16 layer Hessians and writes calibrated GPTQ INT4)
  VLLM_STRIX_PREFILL_AR_PIPE: 1 (default when GLIMMER_OPT != off) | 0 (4-chunk GEMM + USB4 AR overlap)
"""

from __future__ import annotations

import os
import re
import time
from functools import wraps

import torch
from vllm.logger import init_logger

logger = init_logger("vllm.strix.glimmer")

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _glimmer_opt() -> str:
    return os.environ.get("VLLM_STRIX_GLIMMER_OPT", "off").strip()


def _draft_opt(opt: str) -> str:
    raw = os.environ.get("VLLM_STRIX_GLIMMER_DRAFT_OPT", "").strip().lower()
    if raw:
        return raw
    low = opt.lower()
    if low in ("w4",) or low.startswith("gptq:"):
        return "w4"
    if low in ("lossless", "w8") or low.startswith("q4km:"):
        return "w8"
    return "bf16"


def _lmhead_opt(opt: str) -> str:
    raw = os.environ.get("VLLM_STRIX_GLIMMER_LMHEAD_OPT", "").strip().lower()
    if raw:
        return raw
    low = opt.lower()
    if low in ("w8", "w4") or low.startswith("gptq:") or low.startswith("q4km:"):
        return "w8"
    return "bf16"


def _gptq_dir(opt: str) -> str | None:
    low = opt.lower()
    if low.startswith("gptq:") or low.startswith("q4km:"):
        return opt.split(":", 1)[1].strip()
    return None


@torch.no_grad()
def _quantize_bf16_to_w4(w: torch.Tensor, chunk_rows: int = 512):
    """BF16 [N, K] -> (w4 uint8 [N, K/2], z4 uint8 [N, K/128], s4 bf16 [N, K/128])."""
    from vllm_strix.ds41 import dense4

    N, K = w.shape
    pw, pz, ps = [], [], []
    for r0 in range(0, N, chunk_rows):
        W = w[r0 : min(N, r0 + chunk_rows)].float()
        a, b, c = dense4.quantize_rows(W)
        del W
        pw.append(a)
        pz.append(b)
        ps.append(c)
    return torch.cat(pw), torch.cat(pz), torch.cat(ps).bfloat16().contiguous()


def _load_gptq_tensor(gptq_dir: str, prefix: str):
    from vllm.distributed import get_tensor_model_parallel_rank

    r = get_tensor_model_parallel_rank()
    path = os.path.join(gptq_dir, f"r{r}", f"{prefix}.pt")
    if not os.path.isfile(path):
        return None
    d = torch.load(path, map_location="cuda", weights_only=True)
    return d["w4"].contiguous(), d["z4"].contiguous(), d["s4"].bfloat16().contiguous()


# ------------------------------------------------------------------------------------------
# In-process BF16 GPTQ calibrator for MuseGlimmer (reuses dense4.gptq directly on BF16).
# ------------------------------------------------------------------------------------------
class _Bf16GptqCalib:
    def __init__(self, out_dir: str, num_layers: int = 52):
        self.dir = out_dir
        self.tokens = int(os.environ.get("VLLM_STRIX_GPTQ_TOKENS", "16384"))
        self.per = int(os.environ.get("VLLM_STRIX_GPTQ_LAYERS_PER_PASS", "4"))
        max_env = os.environ.get("VLLM_STRIX_GPTQ_MAX_LAYER", "")
        self.max_layer = int(max_env) if max_env else (num_layers - 1)
        self.first = 0
        self.H: dict[str, torch.Tensor] = {}
        self.layers: dict[str, torch.nn.Module] = {}
        self.count = 0
        self.counter_key: str | None = None
        self.armed = False
        self._checked = 0.0
        self.rank: int | None = None

    def _rank(self) -> int:
        if self.rank is None:
            from vllm.distributed import get_tensor_model_parallel_rank

            self.rank = get_tensor_model_parallel_rank()
            os.makedirs(os.path.join(self.dir, f"r{self.rank}"), exist_ok=True)
        return self.rank

    def _is_armed(self) -> bool:
        if not self.armed and time.monotonic() - self._checked > 1.0:
            self._checked = time.monotonic()
            self.armed = os.path.exists(os.path.join(self.dir, "ARM"))
        return self.armed

    def observe(self, layer: torch.nn.Module, key: str, x: torch.Tensor) -> None:
        if (
            self.first > self.max_layer
            or x.shape[0] < 64
            or x.shape[-1] % 128 != 0
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        if not self._is_armed():
            return
        m = _LAYER_RE.search(key)
        if m is None:
            return
        li = int(m.group(1))
        if not (self.first <= li < self.first + self.per):
            return
        xf = x.reshape(-1, x.shape[-1]).float()
        h = self.H.get(key)
        if h is None:
            h = self.H[key] = torch.zeros((xf.shape[1], xf.shape[1]), dtype=torch.float32, device=x.device)
            self.layers[key] = layer
        h.addmm_(xf.t(), xf)
        if self.counter_key is None:
            self.counter_key = key
        if key == self.counter_key:
            self.count += xf.shape[0]
            if self.count >= self.tokens:
                self._finish_pass()

    def _finish_pass(self) -> None:
        from vllm_strix.ds41 import dense4

        r = self._rank()
        t0 = time.time()
        for key, h in self.H.items():
            layer = self.layers[key]
            W = layer.weight.data.float().clone()
            w4, z4, s4 = dense4.gptq(W, h)
            torch.save(
                {"w4": w4.cpu(), "z4": z4.cpu(), "s4": s4.cpu(), "tokens": self.count},
                os.path.join(self.dir, f"r{r}", f"{key}.pt"),
            )
            del W, w4, z4, s4
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        logger.info(
            "strix glimmer gptq: layers %d-%d quantised (%d matrices, %d tokens) in %.1f s",
            self.first,
            self.first + self.per - 1,
            len(self.H),
            self.count,
            time.time() - t0,
        )
        self.H.clear()
        self.layers.clear()
        torch.cuda.empty_cache()
        self.first += self.per
        self.count = 0
        self.counter_key = None
        if self.first > self.max_layer:
            with open(os.path.join(self.dir, f"r{r}", "DONE"), "w") as f:
                f.write(f"{time.ctime()}\n")
            logger.info("strix glimmer gptq: calibration DONE")
        else:
            with open(os.path.join(self.dir, f"r{r}", "PROGRESS"), "w") as f:
                f.write(f"{self.first}\n")


_BF16_CALIB: _Bf16GptqCalib | None = None


def _get_calib() -> _Bf16GptqCalib | None:
    global _BF16_CALIB
    d = os.environ.get("VLLM_STRIX_GLIMMER_GPTQ_CALIB", "").strip()
    if not d:
        return None
    if _BF16_CALIB is None:
        _BF16_CALIB = _Bf16GptqCalib(d, num_layers=52)
    return _BF16_CALIB


def _make_linear_methods():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    class StrixOnlineInt4LinearMethod(UnquantizedLinearMethod):
        """Online INT4 g128 (RTN or pre-calibrated GPTQ) for BF16 dense projections on gfx1151."""

        def __init__(self, gptq_dir: str | None = None):
            super().__init__()
            self.gptq_dir = gptq_dir

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            super().process_weights_after_loading(layer)
            w = layer.weight.data
            if w.ndim != 2 or w.shape[1] % 128 != 0:
                return
            prefix = getattr(layer, "prefix", "")
            loaded = None
            if self.gptq_dir and prefix:
                loaded = _load_gptq_tensor(self.gptq_dir, prefix)
            if loaded is not None and loaded[0].shape == (w.shape[0], w.shape[1] // 2):
                w4, z4, s4 = loaded
                layer._strix_w4_kind = "GPTQ"
            else:
                w4, z4, s4 = _quantize_bf16_to_w4(w)
                layer._strix_w4_kind = "RTN"
            if w4.shape[1] % 2048 == 0:
                N, Kb = w4.shape
                padded = torch.empty((N, Kb + 128), dtype=w4.dtype, device=w4.device)
                padded[:, :Kb].copy_(w4)
                w4 = padded[:, :Kb]
            layer.strix_w4 = w4
            layer.strix_z4 = z4
            layer.strix_s4 = s4
            w_dtype, w_dev, w_numel = w.dtype, w.device, w.numel()
            del w
            layer.weight = torch.nn.Parameter(
                torch.empty((0,), dtype=w_dtype, device=w_dev), requires_grad=False
            )
            if w_numel >= 30_000_000:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        def apply(self, layer, x, bias=None):
            if not hasattr(layer, "strix_w4"):
                return super().apply(layer, x, bias)
            if bias is not None and bias.dtype != x.dtype:
                bias = bias.to(x.dtype)
            return torch.ops.strix.w4_linear(
                x, layer.strix_w4, layer.strix_s4, layer.strix_z4, 2, 128, bias
            )

    class StrixInt4LMHeadMethod(UnquantizedEmbeddingMethod):
        """Online INT4 g128 lm_head for maximum decode speed."""

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            super().process_weights_after_loading(layer)
            w = layer.weight.data
            if w.ndim != 2 or w.shape[1] % 128 != 0:
                return
            w4, z4, s4 = _quantize_bf16_to_w4(w)
            layer.strix_w4 = w4
            layer.strix_z4 = z4
            layer.strix_s4 = s4
            w_dtype, w_dev, w_numel = w.dtype, w.device, w.numel()
            del w
            layer.weight = torch.nn.Parameter(
                torch.empty((0,), dtype=w_dtype, device=w_dev), requires_grad=False
            )
            if w_numel >= 30_000_000:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        def apply(self, layer, x, bias=None):
            if not hasattr(layer, "strix_w4"):
                return super().apply(layer, x, bias)
            if bias is not None and bias.dtype != x.dtype:
                bias = bias.to(x.dtype)
            return torch.ops.strix.w4_linear(
                x, layer.strix_w4, layer.strix_s4, layer.strix_z4, 2, 128, bias
            )

    class StrixBf16CalibLinearMethod(UnquantizedLinearMethod):
        """Pass-through BF16 linear that records input Hessians during GPTQ calibration."""

        def apply(self, layer, x, bias=None):
            c = _get_calib()
            if c is not None:
                c.observe(layer, getattr(layer, "prefix", ""), x)
            return super().apply(layer, x, bias)

    return StrixOnlineInt4LinearMethod, StrixInt4LMHeadMethod, StrixBf16CalibLinearMethod


def _wrap_row_parallel_pipe(mod: torch.nn.Module) -> bool:
    """Attach pipelined prefill USB4 all-reduce forward to a RowParallelLinear instance."""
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


def _patch_glimmer() -> None:
    opt = _glimmer_opt()
    calib_dir = os.environ.get("VLLM_STRIX_GLIMMER_GPTQ_CALIB", "").strip()
    if (not opt or opt.lower() == "off") and not calib_dir:
        return
    try:
        from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            UnquantizedEmbeddingMethod,
        )
        from vllm.model_executor.models import muse_glimmer as mg
        from vllm.model_executor.models import qwen3_dflash2 as q3_df2
        from vllm_strix.quant.w8 import StrixInt8LMHeadMethod, StrixOnlineInt8LinearMethod
    except ImportError as exc:
        logger.warning("vllm-strix: glimmer patch import failed: %s", exc)
        return

    StrixOnlineInt4LinearMethod, StrixInt4LMHeadMethod, StrixBf16CalibLinearMethod = _make_linear_methods()
    opt_low = opt.lower()
    gptq_dir = _gptq_dir(opt)
    draft_opt = _draft_opt(opt)
    lmhead_opt = _lmhead_opt(opt)
    use_pipe = (os.environ.get("VLLM_STRIX_PREFILL_AR_PIPE", "1") == "1") and not calib_dir

    def _apply_lmhead(root, mode_h: str) -> str:
        head = getattr(root, "lm_head", None)
        if not isinstance(head, ParallelLMHead):
            return "none"
        if type(getattr(head, "quant_method", None)) is not UnquantizedEmbeddingMethod:
            return "existing"
        if mode_h == "w8":
            head.quant_method = StrixInt8LMHeadMethod()
            return "w8"
        if mode_h == "w4":
            head.quant_method = StrixInt4LMHeadMethod()
            return "w4"
        return "bf16"

    # 1. Patch MuseGlimmerForCausalLM (target)
    cls_mg = getattr(mg, "MuseGlimmerForCausalLM", None)
    if cls_mg is not None and not getattr(cls_mg, "_strix_glimmer", False):
        orig_init = cls_mg.__init__

        @wraps(orig_init)
        def _mg_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            n_w8 = n_w4 = n_cal = n_pipe = 0
            for name, mod in self.named_modules():
                if not isinstance(mod, LinearBase):
                    continue
                low = name.lower()
                # Leave vision tower, adapters, and tiny projections untouched in BF16.
                if not low.startswith("model.layers."):
                    continue
                qm = getattr(mod, "quant_method", None)
                if not isinstance(qm, UnquantizedLinearMethod):
                    continue
                w = getattr(mod, "weight", None)
                if w is None or w.ndim != 2 or w.shape[1] % 32 != 0:
                    continue
                if calib_dir:
                    mod.quant_method = StrixBf16CalibLinearMethod()
                    n_cal += 1
                elif opt_low == "w8":
                    mod.quant_method = StrixOnlineInt8LinearMethod()
                    n_w8 += 1
                elif opt_low.startswith("q4km:"):
                    # Q4_K_M-style hybrid: calibrated GPTQ INT4 on 82%-of-bytes MLP, W8 INT8 on attention.
                    if ".mlp." in low and w.shape[1] % 128 == 0:
                        mod.quant_method = StrixOnlineInt4LinearMethod(gptq_dir=gptq_dir)
                        n_w4 += 1
                    else:
                        mod.quant_method = StrixOnlineInt8LinearMethod()
                        n_w8 += 1
                elif (opt_low == "w4" or gptq_dir is not None) and w.shape[1] % 128 == 0:
                    mod.quant_method = StrixOnlineInt4LinearMethod(gptq_dir=gptq_dir)
                    n_w4 += 1
                if use_pipe and (low.endswith(".o_proj") or low.endswith(".down_proj")):
                    if _wrap_row_parallel_pipe(mod):
                        n_pipe += 1
            lh = _apply_lmhead(self, "bf16" if calib_dir else lmhead_opt)
            logger.info(
                "vllm-strix: MuseGlimmer opt=%s -> %d W8, %d W4 (gptq=%s), %d calib, lm_head=%s, prefill_ar_pipe=%d",
                opt, n_w8, n_w4, gptq_dir or "none", n_cal, lh, n_pipe,
            )

        cls_mg.__init__ = _mg_init
        cls_mg._strix_glimmer = True

    # 2. Patch DFlash2Qwen3ForCausalLM (assistant drafter)
    cls_df = getattr(q3_df2, "DFlash2Qwen3ForCausalLM", None)
    if cls_df is not None and not getattr(cls_df, "_strix_glimmer_df", False) and draft_opt in ("w8", "w4"):
        orig_df_init = cls_df.__init__

        @wraps(orig_df_init)
        def _df_init(self, *args, **kwargs):
            orig_df_init(self, *args, **kwargs)
            n_w8 = n_w4 = 0
            for name, mod in self.named_modules():
                if not isinstance(mod, LinearBase):
                    continue
                low = name.lower()
                # DFlash2 slices qkv_proj.weight directly for context KV; keep qkv_proj & tiny conv/selector BF16.
                if "qkv_proj" in low or "conv" in low or "candidate_selector" in low:
                    continue
                qm = getattr(mod, "quant_method", None)
                if not isinstance(qm, UnquantizedLinearMethod):
                    continue
                w = getattr(mod, "weight", None)
                if w is None or w.ndim != 2 or w.numel() < 2_000_000:
                    continue
                if draft_opt == "w4" and w.shape[1] % 128 == 0:
                    mod.quant_method = StrixOnlineInt4LinearMethod(gptq_dir=None)
                    n_w4 += 1
                elif w.shape[1] % 32 == 0:
                    mod.quant_method = StrixOnlineInt8LinearMethod()
                    n_w8 += 1
            # Draft lm_head: W8 gives 2.08x speedup with ~0 acceptance loss; W4 gives 3.64x.
            df_lh_mode = os.environ.get("VLLM_STRIX_GLIMMER_DRAFT_LMHEAD_OPT", "").strip().lower() or draft_opt
            lh = _apply_lmhead(self, df_lh_mode)
            logger.info(
                "vllm-strix: DFlash2 opt=%s -> %d W8, %d W4, lm_head=%s",
                draft_opt, n_w8, n_w4, lh,
            )

        cls_df.__init__ = _df_init
        cls_df._strix_glimmer_df = True


def _patch_compile_cache_key() -> None:
    try:
        from vllm.compilation import caching as vcache
    except ImportError:
        return
    orig = getattr(vcache, "aot_compile_hash_factors", None)
    if orig is None or getattr(orig, "_strix_glimmer_key", False):
        return

    @wraps(orig)
    def _aot_factors_with_glimmer(vllm_config):
        factors = list(orig(vllm_config))
        opt = _glimmer_opt()
        if opt and opt.lower() != "off":
            factors.append(f"strix_glimmer_opt={opt.lower().split(':')[0]}")
            factors.append(f"strix_glimmer_draft={_draft_opt(opt)}")
            factors.append(f"strix_glimmer_lmhead={_lmhead_opt(opt)}")
            factors.append(f"strix_glimmer_pipe={os.environ.get('VLLM_STRIX_PREFILL_AR_PIPE', '1')}")
            factors.append(f"strix_dense_wmma={os.environ.get('VLLM_STRIX_DENSE_WMMA', '1')}")
        return factors

    _aot_factors_with_glimmer._strix_glimmer_key = True
    vcache.aot_compile_hash_factors = _aot_factors_with_glimmer


def register() -> None:
    _patch_glimmer()
    _patch_compile_cache_key()
