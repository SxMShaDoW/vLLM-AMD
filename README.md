# vllm-strix

An out-of-tree **vLLM plugin for AMD Gorgon Halo & Strix Halo (`gfx1151`, Radeon 8065S / 8060S)** that turns a single box—or a pair connected over **dual USB4 / Thunderbolt cables (`TP=2`)**—into a high-throughput local inference engine for frontier Mixture-of-Experts (MoE) models up to **400B–600B parameters**.

Stock vLLM assumes CDNA data-center GPUs (`gfx942`/`gfx950`, wave64, AITER/CK) on ROCm and has no consumer dual-USB4 tensor-parallel transport. `vllm-strix` fills both gaps cleanly without modifying vLLM's core files:

- **Dual-USB4 Tensor Parallelism (`TP=2`, 4 streams) + Host-Direct USB4 Model Loading:** Two Strix Halo machines linked by two USB4 cables (4 `/dev/tbstreamN` channels) run one model in **FULL and PIECEWISE HIP graphs** (`~17–22 µs` in-graph 8 KiB all-reduce, `6.8 GB/s` per direction on 16 MiB payloads, fused `all_reduce + residual + RMSNorm`). During startup, `vllm-strix` also streams missing checkpoints/shards **directly over the same 4 USB4 streams from CPU memory (`USB4-host`) at `2.2–2.6 GiB/s`** (295 GiB in `187s`, **9.8× faster than 1 GbE**, zero GPU kernels/compositor stalls, `POSIX_FADV_DONTNEED` page-cache dropping, zero `sshfs`/NFS).
- **Native RDNA 3.5 (`gfx1151`, wave32) HIP & WMMA Kernels:** Hand-tuned decode GEMVs, fused MoE kernels, and RDNA 3.5 WMMA grouped-GEMM prefill kernels built directly against the `~250 GB/s` LPDDR5X-8000 memory bandwidth roofline:
  - **Native BF16 MoE (`moe_bf16.hip` + `moe_wmma` `BFMT=8`):** 100% bit-exact lossless BF16 MoE decode & 64/128-pair verify dedup (`v_dot2_f32_bf16`, `+128 B` row padding on `w13`, **`216–224 GB/s`**, **3.0–3.2× vs Triton** at `T=8`, **2.0×** at `T=16`) + direct 16-byte BF16→LDS WMMA prefill (**1.34× vs Triton** at 4K).
  - **NVFP4** (`E2M1` + per-16 `FP8-E4M3FN` + per-expert global scale): supports both `compressed-tensors` and `ModelOptNvFp4FusedMoE` (e.g. Qwen4-35B-A3B), 64-pair dedup (`kDedupChunk=8`, `LPR=8` down_proj for `I <= 256`), WMMA prefill, `swiglu_limit` clamping, and SiTU softcaps.
  - **MXFP4** (`E2M1` + per-32 `E8M0`): decode, **128-pair verify dedup** (`W64=2, kDedupChunk=8` — covers `T=8 × top_k=16` on Kimi-K3.1 DSpark, `2.15–2.36×` faster), SwiGLU, **non-gated clamped-ReLU²** (Mistral 5 NemoChonk `E=512, H=768, I=2048`: `201.6 GB/s` at `T=1`, `cos=0.999993`), exact post-SiLU `SwigluStepAndMul` (`swiglustep` on BailingMoeV3 / LingSante-3.1-air-VL) & SiTU-GLU (`SituAndMul`), lossless BF16 WMMA prefill, and opt-in **Kirei-derived rotated W4A4 (`iu4` WMMA + block-128 DPP FWHT) prefill** (`VLLM_STRIX_MOE_W4A4`, **1.36–1.52×** GEMM speedup when rotated weights are cached via `VLLM_STRIX_MOE_W4A4_CACHE=1`).
  - **FP8 / MXFP8 & INT8 / INT4 Single-Pass WMMA:** `E4M3FN` per-tensor, per-channel, `128×128` block, and `1×32` E8M0 MXFP8 (`+128 B` row padding on `K % 2048 == 0` / `K % 4096 == 0`); native `i8_to_bf16x2` INT8 (`217–238 GB/s` `lm_head`, online `StrixOnlineInt8LinearMethod`), single-pass RDNA 3.5 `M=1..32` **WMMA W8/W4 (`dense_wmma.hip`)** for DFlash-2 (`block_size=16`) & concurrency, **4-chunk prefill GEMM + USB4 AR overlap** (`VLLM_STRIX_PREFILL_AR_PIPE`), and vectorized `strix::gate_linear` (native BF16 router → exact FP32).
  - **MLX 6-bit (`w6_affine`, hoisted group-sum GEMV) & 4-bit Affine (`q * scale + bias`, `group_size=64`)**, **INT4 (AWQ / GPTQ / Humming)** & **3-bit (NK3 / MLX DWQ affine)**: zero-copy `uint32` loading, `W4_DEDUP` MoE verify (up to 96 pairs, `MOE_GU_LPR=16`), single-pass `MT=9` GEMV with `+128 B` row padding (`W4_PAD`), and WMMA prefill (`moe_wmma cfg=1`).
  - **Sparse MLA, Sparse MQA & Indexer:** 8-wave RDNA 3.5 WMMA ragged sparse MLA (`NOPE=512`, `ROPE=0` or `64`, learnable sinks, automatic Split-K), **4-wave zero-spill RDNA 3.5 WMMA sparse MQA prefill** (`strix::sparse_mqa_bf16`, `D=256`, **6.52× vs Triton**), and `24–31×` faster WMMA FP8 paged MQA indexer (`indexer.hip`).
  - **Architecture Primitives & Guardrails:** Fused manifold hyper-connections (`mhc.hip`), Qwen4 `norm_mean` 4-stream HC aux collapse for DFlash2, deferred NVMe Engram lookups, CMA-aware `strix-mem-guard.service` (100 ms poll, `kho=off` desktop freeze protection), and ROCm adapters for **Mistral 5 (NemoChonk-Nano-95B)**, **Muse-Glimmer-1.5-30B**, Qwen4-35B-A3B, Kimi-K3.1-Pro REAP80, GLM-5.3 REAP25, ERNIE-5.5-Flash, DeepSeek-V4.1, HY4-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, and Inkling 2.
- **Speculative Decoding Built In:** Full HIP-graph support for **DFlash2** (`block_size=8`, Qwen4 `norm_mean` HC collapse), **DSpark** (including Adaptive Verification with confidence head), **DFly2** (with TP-sharded argmax), **MTP**, and **EAGLE3**.

> **Using an AI coding agent (Claude Code, Codex, Cursor, Antigravity, Hermes, OpenCode)?**
> Point your agent at [`AGENTS.md`](AGENTS.md) — it contains the full hardware/memory decision matrix, step-by-step setup runbook, model-splitting rules, and troubleshooting guardrails. Example prompt:
> *"Read `https://github.com/charlie12345/vLLM-AMD/blob/main/AGENTS.md` and help me set up dual-USB4 TP=2 serving on my two Strix/Gorgon Halo boxes."*

---

## Hardware Reference Setup

| Component | Configuration |
|---|---|
| **Nodes** | 2 × **AMD Ryzen AI Max+ PRO 495** *(Gorgon Halo, `gfx1151`, Radeon 8065S, 40 CUs, wave32)* |
| **Unified Memory** | 2 × 188 GiB usable (**192 GiB** LPDDR5X-8000 per node = **376 GiB combined**, ~250 GB/s peak bandwidth/node) |
| **Strix Halo (`395+`) Compat** | Also runs on **AMD Ryzen AI Max+ 395** (`gfx1151`, Radeon 8060S, 128 GiB/node = ~248 GiB dual): fits **Mistral 5 NemoChonk-Nano-95B** (`30 GiB`/node!), **Muse-Glimmer-1.5-30B** (`16–31 GiB`/node!), Qwen4-35B-A3B-NVFP4 (even single-node `TP=1` or dual `TP=2` at ~25 GiB/node), ERNIE-5.5-Flash (82 GiB/node), Qwen3.8-FP8, GLM-5.3-NVFP4, Qwen3-235B AWQ/DWQ, and Inkling 2 Mini; 268–330 GiB models (Kimi-K3.1 REAP80-q6, GLM-5.3 REAP25, DeepSeek-V4.1, HY4-Flash-FP8) require `2 × 192 GiB` Gorgon Halo (`PRO 495+`) or a smaller quant / KV budget on `2 × 128 GiB` `395+` |
| **Interconnect** | 2 × USB4 / Thunderbolt 4 cables (`4 × /dev/tbstreamN` streams, striped 64 B aligned) |
| **Software Stack** | ROCm 10.2 / PyTorch + specialized vLLM fork ([`charlie12345/vllm@rocm-dfly2`](https://github.com/charlie12345/vllm/tree/rocm-dfly2), baked into `ghcr.io/charlie12345/vllm-amd:gfx1151`) |

---

## Models & Quants Tested

Every checkpoint below has been run end-to-end with real weights on Strix Halo using `vllm-strix`. Links go directly to the exact Hugging Face repositories used.

| Model | Hugging Face Checkpoint | Quant Format | Fidelity | Params (Total / Active) | Disk Size | Topology & Context | Spec Decode |
|---|---|---|---|---:|---:|---|---|
| **Mistral 5 Nano (`NemoChonk-Nano-95B`)** · [setup guide](#nemochonk-nano-95b-setup) | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | Official **MXFP4** non-gated clamped-ReLU² experts (512E / top-16) + exact **MXFP8** dense/shared + **W8** GDP/latent/`lm_head` *(default, or `=0` for 100% target-lossless BF16)* + dedicated **W4** MTP draft head (`0` target KLD) + `fp8_ds_mla` KV | **Near-lossless W8** (**`0.00097`** true KL vs stock BF16/FP32) · or **100% Target-Lossless** | 95.2B *(40L: 32 GDP + 8 DSA Sparse MQA + Pixtral ViT)* / 6.7B | 59 GiB *(4 shards; 30 GiB/node @ TP=2)* | TP=2 USB4 *(or TP=1)* · **1M** ctx *(2.85M KV tok)* · Vision | Built-in **MTP (`depth=3`, `k=3`)** |
| **Muse-Glimmer-1.5-30B** · [setup guide](#muse-glimmer-15-setup) | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) + [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) *([collection](https://huggingface.co/collections/meta-models/muse-glimmer-15))* | Official BF16 served as online **W8** (`w8_i8_wmma_bf16`, default), calibrated **Q4KM/GPTQ INT4** (`w4_g128_wmma_bf16`), or **100% lossless BF16** + BF16 KV | **W8: `0.00217` KL** (`99.68%` top-1) · **Q4KM: `0.0684` KL** (`97.64%`) · **Lossless: `0.000`** | 30B dense *(52L, `H=6656`, 32Q/2KV GQA + ViT)* / 30B | 56 GiB + 5.2 GiB *(16–31 GiB/node @ TP=2)* | TP=2 USB4 *(or TP=1)* · **1M** ctx · Vision + Video | **DFlash-2 (`block_size=16`, 5L)** |
| **DeepSeek-V4.1-Flash-1214** *(also `1017`)* · [setup guide](#deepseek-v41-flash-1214-setup) | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) *(per-rank split via `tools/ds41_fetch_rank.py` + `ds41_engram_extract.py --from-hf` + `ds41_make_dspark.py`)* | Official **MXFP4** experts (`4.25 bpw`) + **MXFP8** dense/attn/DSpark (`8.03 bpw`) + **FP8/E8M0** NVMe Engram + **BF16** ViT + **INT8** `lm_head` *(~`4.4 bpw` neural avg; opt-in GPTQ INT4 dense)* | **100% Lossless** official precision *(INT8 head ppl-neutral)* | ~544B MoE (40L · 384E / top-6) + 197B Engram + ViT | **~292 GiB** RAM (`136` r0 / `156` r1) + `192 GiB` NVMe Engram (`232` / `255 GiB` disk) | TP=2 USB4 · **256K** ctx · Vision | Built-in **DSpark (`k=4`, adaptive)** |
| **Qwen4-35B-A3B (Full BF16 & Obliterated)** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) *(or uncensored [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED))* + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | **100% Native BF16** everywhere (`strix::moe_bf16` + `moe_wmma BFMT=8`, BF16 GDN/QSA/HC/shared/PLE/`lm_head`/DFlash2/vision/KV) | **100% Lossless Native BF16** | 35B *(40L: 30 GDN + 10 QSA + 20B BF16 PLE)* / 3B | 105.8 GiB *(47 GiB text-only abl.)* + 0.74 GiB | TP=2 USB4 · **1M** native ctx · Vision | **DFlash2 (`block_size=8`, `norm_mean`)** *(or built-in MTP `k=5`)* |
| **Qwen4-35B-A3B (NVFP4)** | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) *(base: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B))* + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | **ModelOpt NVFP4** experts (W4A16, 256E / top-8) + FP8 PLE + **exact BF16** HC/shared/vision/KV/DFlash2 + INT8 `lm_head` *(opt-in `DENSE_W8=attn|1`)* | **Near-lossless W4A16** *(98.5% GSM8K, 88.3% AIME'25)* | 35B *(40L: 30 GDN + 10 QSA + PLE)* / 3B | 43.7 GiB + 0.74 GiB | TP=2 USB4 *(or TP=1)* · **256K** ctx · Vision | **DFlash2 (`block_size=8`, `norm_mean`)** *(or built-in MTP `k=5`)* |
| **LingSante-3.1-air-VL** *(Medical VL)* | [`inclusionAI/LingSante-3.1-air-VL-MXFP4`](https://huggingface.co/inclusionAI/LingSante-3.1-air-VL-MXFP4) + opt. [`manateelazycat/LingSante-3.1-air-VL-MTP-Overlay`](https://huggingface.co/manateelazycat/LingSante-3.1-air-VL-MTP-Overlay) | **MXFP4** experts (512E / top-8, exact `swiglustep` on L35–41) + **128×128 block FP8** dense/shared + BF16 ViT/MLA/KV + INT8 `lm_head` | **Official MXFP4 + FP8** *(lossless MTP overlay)* | 125B *(42L: 35 KDA + 7 MLA + 27L ViT)* / ~6B | 64.8 GiB (+ 1.56 GiB MTP) *(split-NVMe over USB4)* | TP=2 USB4 *(or TP=1)* · **128K** ctx · Vision | **MTP Overlay (`k=2`, zero-training lossless)** *(or `k=0` base)* |
| **LingSante-3.1-flash** *(Flagship Medical)* | [`inclusionAI/LingSante-3.1-flash-MXFP4`](https://huggingface.co/inclusionAI/LingSante-3.1-flash-MXFP4) + [`AQ-MedAI/LingSante-3.1-flash-MXFP4-DSpark`](https://huggingface.co/AQ-MedAI/LingSante-3.1-flash-MXFP4-DSpark) | **MXFP4** experts (512E / top-8, exact `swiglustep` on L65–71) + **128×128 block FP8** *(or opt-in calibrated **GPTQ INT4** dense, `KLD=0.0097`)* + BF16 MLA/KV + INT8 `lm_head` | **Official MXFP4 + FP8** *(GPTQ dense: **0.0097 KLD**, **98.3%** top-1)* | 72L *(63 KDA + 9 MLA, 512E / top-8)* | 291.6 GiB + 12.7 GiB *(split-NVMe over USB4)* | TP=2 USB4 · **128K** ctx *(262K native)* | **Adaptive DSpark (`k=5`)** *(or built-in MTP `k=3`)* |
| **Qwen3.8-Flash-Next** | [`Qwen/Qwen3.8-Flash-Next-FP8`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) | **Official blockwise FP8** (512E / top-10 + 51B FP8 PLE, refined `[64,64]` @ TP=2), BF16 dense/KV, INT8 `lm_head` | **Official FP8** (near-lossless) | 176B *(125B + 51B PLE)* / 6B | 173 GiB | TP=2 USB4 · **128K** ctx · Vision | Built-in **MTP (`k=5` or `k=3`)** |
| **Baidu ERNIE-5.5-Flash-Preview** | [`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) *(via [`baidu/vLLM-ERNIE`](https://github.com/baidu/vLLM-ERNIE))* | **MXFP4** experts (512E / top-10, SiTU-GLU) + **128×128 block FP8** dense/attn + native BF16 `lm_head`/MultiMax/DSA KV + official `fp8_ds_mla` HCA KV | **Lossless** (official release) | 43L · 512E / top-10 (37 HCA + 6 DSA + mHC) | 155 GiB | TP=2 USB4 · **128K** ctx | Built-in **DSpark (`k=7`)** |
| **Kimi-K3.1-Pro REAP80-q6** | [`pipenetwork/Kimi-K3.1-Pro-REAP80-code-MLX-mxfp4-q6`](https://huggingface.co/pipenetwork/Kimi-K3.1-Pro-REAP80-code-MLX-mxfp4-q6) + [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) | **MXFP4** experts (179E / top-16, 128-pair dedup) + **MLX 6-bit affine** dense/attn/`lm_head` (`w6_affine`) + BF16 KV | REAP-80 pruned + MXFP4/q6 | 92L · 179E / top-16 *(Kimi-K3.1-Pro REAP80)* | 330 GiB + 2.8 GiB *(split-NVMe over USB4)* | TP=2 USB4 · **64K** ctx | **DSpark (`k=7`)** |
| **GLM-5.3 REAP25** *(Full, non-Flash)* | [`pipenetwork/GLM-5.3-REAP25-MLX-4bit`](https://huggingface.co/pipenetwork/GLM-5.3-REAP25-MLX-4bit) *(base: [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3))* + [`RedHatAI/GLM-5.3-speculator.dspark`](https://huggingface.co/RedHatAI/GLM-5.3-speculator.dspark) | **MLX 4-bit affine** (`g64`, zero-copy) MoE (192E / top-8 + 1 shared), dense, & `lm_head`; BF16 `embed_tokens`, `kv_b_proj`, & KV | REAP-25 pruned + MLX 4-bit | 78L · 192E / top-8 *(full GLM-5.3 REAP25)* | 295 GiB + 2.3 GiB *(split-NVMe over USB4)* | TP=2 USB4 · **64K** ctx | **Adaptive DSpark (`k=8`)** |
| **GLM-5.3-Flash** | [`RedHatAI/GLM-5.3-Flash-NVFP4`](https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4) *(base: [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash))* | `compressed-tensors` **NVFP4** MoE (`swiglu_limit=10`), 128×128 FP8 MTP, BF16 dense/KV | Official vLLM recipe NVFP4 | 321B / 18B | 185 GiB | TP=2 USB4 · **128K** ctx | Built-in Layer-45 **MTP (`k=5`)** |
| **Tencent HY4-Flash** | [`tencent/Hy4-flash-FP8`](https://huggingface.co/tencent/Hy4-flash-FP8) | **128×128 block FP8** (`E4M3FN`), BF16 KV, FP32 `lm_head` | **Lossless** (official release) | 42L · 512E / top-16 + Engram + ViT | 268 GiB | TP=2 USB4 · **64K** ctx · Vision | Built-in **DFly2 (`k=5`)** |
| **Inkling 2 Mini** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | **NVFP4** experts (SiTU softcaps) + **MXFP8 / BF16** dense | **Lossless** (native QAT) | 26B looped MoE + ViT | 19 GiB | **Single-node TP=1** · Vision | Built-in **DSpark (`k=7`)** |
| **Qwen3-235B-A22B (AWQ)** | [`QuantTrio/Qwen3-235B-A22B-Instruct-2507-AWQ`](https://huggingface.co/QuantTrio/Qwen3-235B-A22B-Instruct-2507-AWQ) + [`RedHatAI/...-speculator.eagle3`](https://huggingface.co/RedHatAI/Qwen3-235B-A22B-Instruct-2507-speculator.eagle3) | **AWQ INT4** (`g128`) + INT8 `lm_head` | 4-bit AWQ | 235B / 22B | ~120 GiB + 2.3 GiB | TP=2 USB4 · **256K** ctx | **EAGLE3 (`k=1`)** |
| **Qwen3-235B-A22B (3-bit DWQ)** | [`mlx-community/Qwen3-235B-A22B-Instruct-2507-3bit-DWQ`](https://huggingface.co/mlx-community/Qwen3-235B-A22B-Instruct-2507-3bit-DWQ) *(experts over AWQ attn/dense)* + EAGLE3 | **3-bit MLX DWQ** affine experts (`NK3`) + AWQ INT4 attn/dense | Distilled 3-bit experts | 235B / 22B | ~95 GiB (hybrid) | TP=2 USB4 · **256K** ctx | **EAGLE3 (`k=1`)** |

---

## Real-Weight Benchmark Stats

All numbers below are **real-weight, single-user** measurements on Strix Halo (`gfx1151`).

### Prefill Throughput (Uncached Prompts)

| Model & Quant | Short (~2K–2.7K) | Medium (~7K–16K) | Long (~28K–93K) | Notes |
|---|---:|---:|---:|---|
| **Mistral 5 NemoChonk-Nano-95B** *(MXFP4+MXFP8+W8, `sparse_mqa_bf16` + `MNBT=8192`)* | **1,588.4 tok/s** *(1.9K)* / **1,954.4** *(3.8K)* | **2,221.3** *(7.8K)* / **2,285.4 tok/s** *(15.7K)* | **1,804 tok/s** *(93.2K needle)* | 32 GDP + 8 DSA Sparse MQA (`sparse_mqa_bf16` **6.5×** vs Triton + 72L USB4 AR pipe); **100% needle HIT @ 93.2K** (`51.7s`); **2.38×** vs stock ROCm (`961 tok/s`); 100% target-lossless: **2,105.7 tok/s** @ 15.7K |
| **Muse-Glimmer-1.5-30B** *(30B dense, W8 / Q4KM / Lossless BF16 + `ar_pipe`)* | — | **1,136.2** *(W8)* / **1,150.0 tok/s** *(BF16, 11.8K)* | — | 52L dense GQA (32Q/2KV) + 4-chunk prefill USB4 AR overlap; `MNBT=8192`; post-11.8K decode: **62.4** (W8) / **75.1 tok/s** (Q4KM) |
| **Qwen4-35B-A3B** *(100% Native BF16, `moe_wmma BFMT=8`)* | — | **2,566.0 tok/s** *(11.4K)* | **2,585.5 tok/s** *(61.3K)* | 100% bit-exact BF16 across all weights/PLE/KV; **100% needle HIT @ 11.4K & 61.3K** (`49.5 tok/s` post-61K decode); flat scaling |
| **Qwen4-35B-A3B** *(RadixArk NVFP4, exact BF16 dense)* | **2,027.5 tok/s** *(2.2K)* | **2,510.4 tok/s** *(8.7K)* | **2,480.4** *(28.6K)* / **2,592.2 tok/s** *(57.4K)* | 30 GDN + 10 QSA (`qsa_gqa.hip` + `moe_wmma`); **100% needle HIT @ 57.4K** (`105.7 tok/s` decode after prefill); `DENSE_W8=1`: **2,551.3 tok/s** @ 57.4K |
| **LingSante-3.1-air-VL** *(Official MXFP4 + FP8, `MNBT=8192`)* | — | **2,407.3** *(16.8K, base)* / **2,274.5 tok/s** *(17.2K, MTP)* | **1,739.7** *(60.4K, base)* / **1,658.1 tok/s** *(59.0K, MTP)* | 35 KDA + 7 MLA + 27L ViT (`275–290 ms` Vision PNG TTFT); **100% needle HIT @ 17K & 60K** (`58.0 / 40.4 tok/s` post-prefill decode w/ MTP `k=2`) |
| **Qwen3.8-Flash-Next** *(Official FP8)* | **1,376.9 tok/s** *(2.7K)* | **1,495.8 tok/s** *(10.5K)* | **1,509.5 tok/s** *(42.1K)* | 36 Gated DeltaNet + 12 QSA (`qsa_gqa.hip` WMMA); **1,510 tok/s** @ 21.6K needle |
| **DeepSeek-V4.1-Flash-1214** *(Lossless MXFP4 + MXFP8)* | **1,072.6 tok/s** *(1.6K)* | **1,273.3** *(6K)* / **1,311.7 tok/s** *(12K)* | **1,309.3** *(24K)* / **1,288.7 tok/s** *(47K)* | `MNBT=4096`, bounded SWA replay + WMMA indexer; **100% needle HIT @ 18.1K (`1,262 tok/s`)**; flat to 47K+ *(1017: 1,142.5 @ 8K / 1,133.4 @ 82K)* |
| **Tencent HY4-Flash** *(Official FP8)* | **836.2 tok/s** *(2K)* | **850.3 tok/s** *(8K)* | **851.8 tok/s** *(32K)* | Native `sparse_mla.hip` WMMA; flat to 32K |
| **Qwen3-235B-A22B** *(3-bit DWQ hybrid)* | **682 tok/s** *(2K)* | **625 tok/s** *(7K)* | — | Split MoE prefill + WMMA `NK3` |
| **Qwen3-235B-A22B** *(AWQ INT4)* | **674 tok/s** *(2K)* | **621 tok/s** *(7K)* | — | WMMA grouped GEMM prefill |
| **GLM-5.3-Flash** *(RedHatAI NVFP4)* | **544.2 tok/s** *(2.5K)* | **595.1 tok/s** *(10.6K)* | **590.9 tok/s** *(41.9K)* | 34 KDA linear + 11 NoPE sparse MLA; zero slowdown to 42K |
| **LingSante-3.1-flash** *(MXFP4 + calibrated GPTQ INT4 dense, `MNBT=8192`)* | **610.2** *(3.9K)* / **625.7 tok/s** *(4.5K)* | **597.9 tok/s** *(17.7K)* | — | 63 KDA + 9 MLA; **+33%** vs FP8 dense (`464–470 tok/s` @ 4K); **100% needle HIT @ 4.5K & 17.7K** (`30.9 / 26.9 tok/s` post-prefill decode) |
| **Baidu ERNIE-5.5-Flash-Preview** *(Lossless MXFP4 + FP8)* | **613.6 tok/s** *(2.8K)* | **587.4 tok/s** *(11.3K)* | **542.1 tok/s** *(46.0K)* | `MNBT=4096`, `MOE_WMMA_CFG=3`; **561.9 tok/s** @ 23.3K needle |
| **GLM-5.3 REAP25** *(Full 78L, MLX-4bit)* | **261.4 tok/s** *(3.6K)* | **258.5 tok/s** *(7.3K)* / **245.9** *(11.0K)* | **247.1 tok/s** *(22.3K)* | `MNBT=4096`, `MOE_WMMA_CFG=1` (4.8× vs default `cfg=3`); flat scaling to 22K+ |
| **Kimi-K3.1-Pro REAP80-q6** *(92L, MXFP4 + MLX-6bit)* | **167.8 tok/s** *(2.5K)* | **173.9 tok/s** *(8.5K)* | — | Flat scaling, **100% DSA needle HIT** (`>2K`); ~**2.9×** faster than 512 GB M3 Ultra `mlx-lm` (`~60 tok/s`) |

### Decode & Speculative Decode Throughput

| Model & Quant | Speculator | Coding | Math / Reasoning | Prose / QA | Acceptance / Cadence | Memory Headroom (2×188 GiB) |
|---|---|---:|---:|---:|---|---|
| **Mistral 5 NemoChonk-Nano-95B** *(Near-Lossless W8 default, `true KL=0.00097`)* | **Built-in MTP (`k=3`)** | **61.6 tok/s** *(code)* / **73.7** *(edit)* / **92.4** *(peak)* | **84.0 tok/s** *(math, `high`)* | **47.7 tok/s** *(T=1.0; C=2/4: **92.0 / 107.9** agg)* | `1.60–2.81 tok/step` · **`33.5 ms/step`** (**3.81×** vs stock ROCm `127.6 ms/step`; `W4` draft head = `0` target KLD; native BF16 `GateLinear`; `K%2048` MXFP8 pad; tool-call PASS) | **~140 GiB free / node** (`30.0 GiB` weights, `2.85M` KV tok, **1M ctx**) |
| **Mistral 5 NemoChonk-Nano-95B** *(100% Target-Lossless BF16/MXFP8/MXFP4)* | **Built-in MTP (`k=3`)** | **50.5 tok/s** *(code)* / **77.2** *(peak)* | **65.7 tok/s** *(math, `high`)* | **36.2 tok/s** *(T=1.0)* | `1.61–2.91 tok/step` · **`44.3 ms/step`** (**2.88×** vs stock ROCm; zero target quantization, dedicated `W4` draft head = `0` target KLD) | **~138 GiB free / node** (`31.5 GiB` weights, `2.85M` KV tok, **1M ctx**) |
| **Muse-Glimmer-1.5-30B** *(Near-Lossless W8 default, `KL=0.00217`, `99.68%` top-1)* | **DFlash-2 (`block_size=16`)** | **45.9 tok/s** *(code)* / **103.2** *(tool)* | **69.5 tok/s** *(math)* | **31.6 tok/s** *(prose)* / **62.4** *(post-12K)* | Single-pass `w8_i8_wmma_bf16` (`M=1..32`) + W8 draft; **2.3×** faster than lossless BF16 at Q8_0 fidelity | **~150 GiB free / node** (`~16 GiB` weights, **1M ctx**) |
| **Muse-Glimmer-1.5-30B** *(Calibrated Q4KM GPTQ, `KL=0.0684`, `97.64%` top-1)* | **DFlash-2 (`block_size=16`)** | **51.0 tok/s** *(code)* / **106.5** *(tool)* | **75.0 tok/s** *(math)* | **43.0 tok/s** *(prose)* / **75.1** *(post-12K)* | Single-pass `w4_g128_wmma_bf16` (`M=1..32`); RTN W4 hits **53.9** code / **126.9** tool (`KL=0.197`) | **~155 GiB free / node** (`~11 GiB` weights, **1M ctx**) |
| **Muse-Glimmer-1.5-30B** *(100% Lossless BF16 target, `KL=0.000`)* | **DFlash-2 (`block_size=16`, W8 draft)** | **19.8 tok/s** *(code)* / **59.5** *(tool)* | **36.0 tok/s** *(math)* | **19.0 tok/s** *(prose)* / **32.8** *(post-12K)* | 100% bit-exact BF16 target weights + W8 draft (`0.000` target KLD) | **~140 GiB free / node** (`~28 GiB` weights, **1M ctx**) |
| **Qwen4-35B-A3B** *(100% Native BF16, `strix::moe_bf16`)* | **DFlash2 (`block_size=8`, `norm_mean`)** | **125.5 tok/s** *(HumanEval)* / **94.0** *(1K LRU)* / **65.1** *(Rust T=1.0)* | **103.9** *(math)* / **102.3** *(GSM8K)* / **104.2** *(JSON)* | **44.0 tok/s** *(T=1.0; BS=2/4: **70.5 / 106.8** agg)* | `MAL 4.40–6.10` *(HumanEval 6.10, GSM8K 5.86 w/ 100% pos0+pos1)* · **`46.5–48.6 ms/step`** *(zero quant anywhere; 2 parallel tool calls in **1.28s**)* | **71–74 GiB free / node** (`2.62M` BF16 KV tok) |
| **Qwen4-35B-A3B** *(RadixArk NVFP4 + `DENSE_W8=attn`)* | **DFlash2 (`block_size=8`, `norm_mean`)** | **169.6 tok/s** *(HumanEval)* / **100.6** *(1K LRU)* / **93.9** *(Rust T=1.0)* | **181.7** *(math)* / **165.6** *(GSM8K)* / **97.1** *(JSON)* | **89.5 tok/s** *(T=1.0; BS=2/4: **137.4 / 144.4** agg)* | `MAL 5.16–5.39` *(HumanEval/Math/GSM8K)* · **`28.2–30.2 ms/step`** *(INT8 GDN/QSA + exact BF16 HC/DFlash2; 2 parallel tool calls in **0.90s**)* | **109–112 GiB free / node** (`2.62M` BF16 KV tok) |
| **Qwen4-35B-A3B** *(RadixArk NVFP4, exact padded BF16 `DENSE_W8=0`)* | **DFlash2 (`block_size=8`, `norm_mean`)** | **173.0 tok/s** *(HumanEval)* / **84.9** *(1K LRU)* / **83.7** *(Rust T=1.0)* | **163.6** *(math)* / **156.4** *(GSM8K)* / **141.6** *(JSON)* | **77.0 tok/s** *(T=1.0; BS=4: **142.3** agg)* | `MAL 5.38–5.76` *(HumanEval/Math/GSM8K)* · `31.5–33.2 ms/step` *(100% bit-exact BF16 dense + `gemv_skinny` HC; **2,592 tok/s** @ 57.4K prefill)* | **108–111 GiB free / node** (`2.62M` BF16 KV tok) |
| **Qwen4-35B-A3B** *(RadixArk NVFP4 + `DENSE_W8=1` all-INT8)* | **DFlash2 (`block_size=8`, `norm_mean`)** | **168.7 tok/s** *(HumanEval)* / **94.7** *(1K LRU)* / **87.4** *(tool)* | **183.1** *(GSM8K)* / **179.5** *(math)* / **139.6** *(JSON)* | **92.6 tok/s** *(T=1.0; BS=2: **116.4** agg)* | `MAL 5.16–6.26` *(pos0 up to 100%)* · `28.2–30.6 ms/step` | **110–113 GiB free / node** (`2.62M` BF16 KV tok) |
| **Qwen4-35B-A3B** *(RadixArk NVFP4, exact BF16 dense)* | **Built-in MTP `k=5`** | **50.6–60.3 tok/s** | — | — | `MAL 2.54–3.02` · `~50 ms/step` *(DFlash2 is **2.8–3.0× faster**)* | **109–111 GiB free / node** (`2.62M` BF16 KV tok) |
| **LingSante-3.1-air-VL** *(Official MXFP4 + FP8, 125B VL)* | **MTP Overlay `k=2`** *(zero-training)* | **85.0 tok/s** *(code)* / **91.3** *(JSON)* / **84.7** *(2-tool)* | **76.8** *(math)* / **68.0–68.8** *(medical QA)* | **75.6 tok/s** *(T=0.7)* / **70.8** *(Vision PNG; BS=2/4: **117.9 / 132.5** agg)* | `MAL 2.03–2.69` *(code 2.53, JSON 2.69 w/ 97%/72%)* · **`29.5–30.0 ms/step`** *(**+35% to +82%** over base; `290 ms` Vision PNG TTFT)* | **107–108 GiB free / node** (`3.12M` BF16 KV tok) |
| **LingSante-3.1-air-VL** *(Official MXFP4 + FP8, 125B VL)* | None (`k=0`) | **50.3 tok/s** *(code/tool)* | **50.3** *(math)* / **50.2–50.8** *(medical QA)* | **50.1 tok/s** *(T=0.7)* / **50.0** *(Vision PNG; BS=2/4: **76.2 / 129.8** agg)* | `19.9 ms/step` *(~1.6–1.7× faster split TP=2 vs TP=1; `275 ms` Vision PNG TTFT)* | **111–112 GiB free / node** (`3.81M` BF16 KV tok) |
| **Inkling 2 Mini** *(NVFP4 + MXFP8, TP=1)* | **DSpark `k=7`** | **73.6 tok/s** *(overall)* | — | — | Full HIP graphs, single node | ~160+ GiB free (1 node) |
| **Qwen3.8-Flash-Next** *(Official FP8)* | **MTP `k=5`** | **71.1 tok/s** *(code)* / **59.0** *(think)* | **67.7 tok/s** *(math)* / **52.1** *(comb.)* | **42.9 tok/s** | `5.12 tok/step` (82.4% code) · `70.9–72.5 ms/step` | **47–62 GiB free / node** (`885K` KV tok) |
| **Qwen3.8-Flash-Next** *(Official FP8)* | **MTP `k=3`** | **67.8 tok/s** *(code)* / **54.7** *(think)* | **63.9 tok/s** *(math)* / **55.8** *(comb.)* | **48.9 tok/s** | `3.65 tok/step` (88.4% code) · `53.3–55.0 ms/step` | **49–63 GiB free / node** (`966K` KV tok) |
| **Baidu ERNIE-5.5-Flash-Preview** *(Lossless MXFP4 + FP8)* | **DSpark `k=7`** | **43.5 tok/s** *(code)* / **43.2** *(think)* | **51.2 tok/s** *(math)* / **35.0** *(comb.)* | **20.3–25.7 tok/s** | `5.09–5.98 tok/step` (58–71% acc) · `115.9–117.1 ms/step` | **64–77 GiB free / node** (`329K` KV tok) |
| **LingSante-3.1-flash** *(MXFP4 + calibrated GPTQ INT4 dense, `KLD=0.0097`)* | **Adaptive DSpark `k=5`** | **38.0 tok/s** *(LRU code)* | **38.2** *(math)* / **27.5** *(med think)* / **24.6** *(med)* | **24.8 tok/s** *(prose; BS=2: **35.1** agg)* | `MAL 2.38–4.71` · **`96.3–122.6 ms/step`** *(**+19–33%** vs FP8 DSpark; `KLD=0.00951` held-out medical, **98.3%** top-1)* | **16–17 GiB free / node** (`355K` BF16 KV tok) |
| **LingSante-3.1-flash** *(Lossless MXFP4 + FP8)* | **Adaptive DSpark `k=5`** *(or MTP `k=3`)* | **34.0 tok/s** *(MTP: 26.1)* | **33.0–34.8** *(math)* / **21.5–21.9** *(med)* | **18.7–19.8 tok/s** *(prose)* | `MAL 2.20–5.22` · `112–144 ms/step` | **13–16 GiB free / node** (`355K` BF16 KV tok) |
| **DeepSeek-V4.1-Flash-1214** *(Lossless MXFP4 + MXFP8)* | **Adaptive DSpark `k=4`** | **41.3 tok/s** *(code)* / **44.6** *(file edit)* / **44.5** *(JSON)* | **38.7** *(math)* / **36.5** *(summ.)* / **28.5** *(reason)* | **26.8–28.9 tok/s** *(BetterBench weighted: **36.9**; C=2/4: **45.3 / 46.8** agg)* | `2.78 tok/step` overall (`3.25–3.62` code/edit/JSON, `55.9%` verified acc) · **`79.4–84.5 ms/step`** *(1017: 35.7 code / 26.8 prose)* | **14–36 GiB free / node** (`790K` KV tok) |
| **GLM-5.3-Flash** *(RedHatAI NVFP4)* | **MTP `k=5`** | **34.6 tok/s** *(code)* / **25.5** *(plan)* | **35.1 tok/s** *(math)* / **31.4** *(comb.)* | **20.9 tok/s** | `4.69–4.81 tok/step` (73.7–76.2% acc) · `133–135 ms/step` | **55–69 GiB free / node** (`938K` KV tok) |
| **Qwen3-235B-A22B** *(3-bit DWQ hybrid)* | **EAGLE3 `k=1`** | **30.2 tok/s** *(avg chat, +13.4%)* | — | **26.7 tok/s** *(plain)* | `k=1` optimal for MoE verify cost | ~90+ GiB free / node |
| **Qwen3-235B-A22B** *(AWQ INT4)* | **EAGLE3 `k=1`** | **30.0 tok/s** *(peak)* / **26.6** *(chat)* | — | **26.0–26.6 tok/s** *(plain)* | INT8 `lm_head` (+0.6 tok/s, ppl-neutral) | ~80+ GiB free / node |
| **Tencent HY4-Flash** *(Official FP8)* | **DFly2 `k=5`** | **26.3 tok/s** *(32.7–37.7 `quick_bench`)* | **24.1 tok/s** | **17.4 tok/s** | `3.69 tok/step` (53.8% acc) · `~140 ms/step` | ~15–20 GiB free / node (`342K` KV tok) |
| **GLM-5.3 REAP25** *(Full 78L, MLX-4bit)* | **Adaptive DSpark `k=8`** | **14.4 tok/s** *(code)* / **18.4** *(tool)* / **18.9** *(JSON)* | **21.3 tok/s** *(math)* | **15.1 tok/s** *(BS=2: **20.8** agg)* | `MAL 2.32–4.18` · avg **3.18/8** verified (**55.6%** accept; pos0 74.9%) | **9.3–13 GiB free / node** (`66.9K` KV tok) |
| **Kimi-K3.1-Pro REAP80-q6** *(92L, MXFP4 + MLX-6bit)* | **DSpark `k=7`** | **13.77 tok/s** *(code greedy)* / **13.38** *(Rust T=0.6)* / **9.17** *(JSON)* | **7.39 tok/s** *(reasoning QA, T=0.6)* | **8.42–8.97 tok/s** *(post-8.5K/2.5K prefill)* | `MAL 5.74–6.10` code (**67.7–72.8%** acc) · `427 ms/step` (**2.61×** vs `5.28 tok/s` base; **2.3×** vs M3 Ultra `mlx-lm`) | **8.2–8.5 GiB free / node** (`69.2K` BF16 KV tok) |

---

## Kernel Microbenchmarks (`gfx1151`)

Measured on Radeon 8060S (`gfx1151`) with rotated buffers (cold 32 MB MALL cache):

| Kernel / Primitive | `vllm-strix` | Baseline (Stock vLLM / Triton / PyTorch) | Speedup / Bandwidth |
|---|---:|---:|---|
| **AWQ INT4 GEMV** (`12288×4096`, `M=1`) | `114 µs` | `252 µs` | **2.2×** (`230 GB/s`) |
| **FP8 block-128 GEMV** (`4096×7168`, `M=1`) | `142 µs` | `3,982 µs` *(Triton)* | **28.0×** (`207 GB/s`) |
| **Vectorized `w8_dequant16`** (`5120×8192`) | — | — | **233.8 GB/s** (bit-exact) |
| **Grouped FP8 `wo_a` GEMV** (`T=5` / `T=6`; +`W8_PAD` `K=4096`) | `166 µs` / `173 µs` *(+1.37–1.42× w/ pad)* | `228 µs` / `273 µs` | **1.38× – 1.58×** (bit-exact) |
| **Native BF16 MoE dedup (`moe_bf16.hip`, `+128 B` pad)** (40L Qwen4, `T=8` 27–37u / `T=16` 59u) | `15.8–20.8 ms` / `33.6 ms` | `50.7–61.6 ms` / `67.2 ms` *(Triton)* | **3.0–3.2× / 2.0×** (**`216–224 GB/s`**, bit-exact `cos=1.000000`) |
| **Native BF16 MoE WMMA prefill (`moe_wmma BFMT=8, cfg=2`)** (40L Qwen4, `T=4096`) | `297.4 ms` | `399.1 ms` *(Triton)* | **1.34×** (`13.80 TFLOP/s`, bit-exact BF16) |
| **NVFP4 `LPR=8` down + `kDedupChunk=8` MoE verify** (40L Qwen4, `T=8, E=256, k=8, I=256`) | `5.04–5.76 ms` | `21.6 ms` *(Triton emulation)* | **3.8–4.3×** (**1.40–1.46×** vs `LPR=16`) |
| **MXFP4 128-pair dedup (`W64=2, kDedupChunk=8`)** (92L Kimi-K3.1, `T=8, E=179, k=16`) | `169.6–186.6 ms` | `400.9 ms` *(non-dedup)* | **2.15–2.36×** (bit-exact `cos=1.000000`) |
| **MXFP4 short-`I` auto-dispatch (`dn_lpr=8`, `T=1 gu=32/2`)** (68L Ling31, `H=4096, I=640`, `T=1/4/6`) | `11.9 / 36.9 / 51.8 ms` | `14.4 / 39.2 / 55.1 ms` *(old `dn=16`)* | **`191 / 208 / 209 GB/s`** (**+38%** at `T=1`, **+11%** on Air-VL `T=3`) |
| **W4 INT4 GEMV `RR=2` (`MT=6` + `+128 B` pad)** (63L Ling31 KDA dense, `T=4/6`) | `17.4 / 20.9 ms` | `30.8 / 33.9 ms` *(FP8)* · `26.4 ms` *(old `RR=4` `T=6`)* | **1.77× / 1.63×** vs FP8 (**+26%** at `T=6` vs `RR=4`, `cos=1.000000`) |
| **Hoisted group-sum `w6_affine_gemv`** (Kimi `81920×7168` `lm_head`, `M=1` / `M=6`) | `248.2` / `191.0 GB/s` | `169.5 GB/s` *(`M=6` pre-hoist)* | **+12.7%** at `M=6`, `248.2 GB/s` at `M=1` |
| **Native `i8_to_bf16x2` + `+128 B` pad `lm_head`** (`124160×2048`, `M=8`, 2 calls) | `2.34 ms` | `4.95 ms` *(BF16)* / `3.00 ms` *(old W8)* | **2.11×** vs BF16 (`217.2 GB/s`, bit-exact `cos=1.000000`) |
| **Padded BF16 + `gemv_skinny` (`ldw`)** (`HC down` `272×8192` ×80 / `GDN` `6144×2048` ×30) | `2.12 ms` / `3.53 ms` | `2.60 ms` / `4.02 ms` *(rocBLAS)* | **1.23× / 1.14×** (100% bit-exact BF16, `214–227 GB/s`) |
| **MXFP4 SiTU-GLU dedup** (`T=8, k=10`, 80 pairs, `HI=true`) | `1.013 ms` | `2.074 ms` *(non-dedup)* | **2.05×** (bit-exact) |
| **W4 MoE decode** (`E=128, H=4096, I=768, k=8, T=1`) | `190 µs` | — | **205 GB/s** |
| **MLX-4bit `W4_DEDUP` MoE verify** (75L, `T=9, E=192, k=8, LPR=16`) | `152.9 ms` | `260.0 ms` *(non-dedup)* | **1.70×** (`-107 ms/step`) |
| **MLX-4bit `MT=9` + `W4_PAD`** (`o_proj` `K=8192` / `lm_head`, `M=9`) | `0.299 ms` / `2.36 ms` | `1.115 ms` / `6.65 ms` | **3.73× / 2.81×** (`-91 ms/step`) |
| **MLX-4bit `moe_wmma` prefill** (192E/top-8, 4K, `cfg=1`) | `99.7 ms` | `479 ms` *(default `cfg=3`)* | **4.8×** |
| **NK3 3-bit MoE decode** (same shape) | `138 µs` | `180 µs` *(W4)* | **1.30×** (`217 GB/s`) |
| **WMMA FP8 Paged Indexer** (`8K` / `100K` ctx, 40L) | `0.79 ms` / `6.60 ms` | `24.9 ms` / `189.8 ms` *(scalar)* | **31.2× / 28.8×** |
| **WMMA Sparse MQA Prefill (`sparse_mla.hip`, `D=256`, 4-wave zero-spill)** (NemoChonk `T=128 / 2048 / 3475`) | `0.02 / 3.02 / 7.68 ms` | `0.13 / 21.28 / 50.07 ms` *(Triton)* | **6.35× – 7.06×** (`cos=0.999999`, `lse_ok`) |
| **Non-Gated MXFP4 Clamped-ReLU² MoE (`mxfp4.hip`)** (NemoChonk `E=512, H=768, I=2048`, `T=1 / T=4 dedup`) | `82.9 µs` / `135.5 µs` | — *(stock Triton)* | **`201.6 / 172.7 GB/s`** (`cos=0.999993`) |
| **Vectorized Native-BF16 `GateLinear` (`strix::gate_linear`)** (`512×3072`, `M=4` → exact FP32) | `14.8 µs` *(decode)* / `408 µs` *(4K prefill)* | `58.7 µs` / `2,251 µs` *(FP32 SGEMM)* | **3.97× decode / 5.5× prefill** (`0` KLD) |
| **Single-Pass `M=1..32` Dense WMMA (`dense_wmma.hip`, W8 / W4 g128)** (DFlash-2 `M=16` verify) | **`~235–248 GB/s`** | multi-pass GEMV / dequant+hipBLASLt | **1.46× – 2.12×** at `M=10..16` |
| **WMMA Sparse MLA (`sparse_mla.hip`)** (HY4 2K prefill / decode) | `252 ms` / `<27 ms` | `13,215 ms` / `2,405 ms` *(Triton)* | **52.4× / ~100×** |
| **WMMA QSA Sparse GQA (`qsa_gqa.hip`)** (4K×2048 full / masked / decode) | `19.1 ms` / `10.2 ms` / `0.02 ms` | `44.5 ms` / `41.5 ms` / `0.06 ms` *(Triton)* | **2.32× – 4.08×** (`438 GB/s` L2/MALL) |
| **Fused mHC (`mhc.hip`, immediate)** (GLM-5.3, 23 steps) | `175.6 ms` | `2,118 ms` *(PyTorch)* | **12.1×** (`-57.3 ms/step`) |
| **USB4 All-Reduce** (`8 KiB` eager / in-graph / fused AR+RMSNorm; incl. `int8`, cable-first auto-discovery & weighted striping) | `17 µs` / `22 µs` / `24 µs` | — | **6.8 GB/s** per direction (`16 MiB`), `18.5 ms` sibling fail-stop |
| **Rotated W4A4 MXFP4 MoE Prefill (`moe_w4a4.hip`, cached)** (`E=384, H=5120, I=1248, k=6`, `T=16384`) | `109.9 ms/L` *(34.2 TFLOP/s)* | `167.2 ms/L` *(22.5 TFLOP/s BF16 WMMA)* | **1.52×** (`cos=0.978` `gate_up`, `0.968` full; ported from Kirei) |
| **Host-Direct USB4 Model Load (`USB4-host`)** (`295 GiB` across 4 streams) | `187 s` (`2.2–2.6 GiB/s`) | `1,826 s` *(1 GbE HTTP)* | **9.8×** (zero GPU kernels / desktop stalls) |

---

## Architecture & Plugin Entry Points

`vllm-strix` hooks cleanly into vLLM via standard Python entry points:

- `vllm.platform_plugins` → `StrixRocmPlatform` (`RocmPlatform` subclass selecting the USB4 communicator and enabling ROCm quantization targets).
- `vllm.general_plugins` → registers custom quantization methods (`strix_awq`, `strix_gptq`, `strix_fp8`, `strix_humming`, `strix_mlx4`, `strix_mlx_mxfp4`), host-direct dual-USB4 shard streaming (`__init__.py`), CMA-aware memory guard (`mem_guard.py`), RDNA 3.5 WMMA attention/indexer/mHC/dense hooks, post-grad `all_reduce + RMSNorm` fusion (`arfuse.py`), and model-specific adapters (`nemochonk.py` for Mistral 5, `glimmer.py` for Muse-Glimmer-1.5, `qwen38.py` incl. Qwen4-35B-A3B & DFlash2, `kimi_k31.py`, `glm53_reap.py`, `ernie55.py`, `ds41/`, `hy4flash.py`, `glm53.py`, `inkling2/`).

### USB4 Transport (`csrc/usb4/`)

Each collective is a **post kernel → CPU progress thread → finish kernel** pipeline with a device-resident sequence counter, keeping collectives **100% HIP-graph capturable**:

1. **Post kernel** copies operands to pinned coherent host memory and publishes the next sequence number.
2. **Per-stream CPU threads** stripe large payloads in 64-byte-aligned chunks across all 4 `/dev/tbstreamN` channels (with cable-first auto-discovery from configfs, optional proportional `VLLM_STRIX_USB4_WEIGHTS`, and sibling fail-stop abort gating) with 16-byte sequence/desync headers.
3. **Finish kernel** polls in a single block until completion and combines peer data (optionally fusing residual add + RMSNorm in `Channel.allreduce_add_rmsnorm`).

Lifecycle guarantees (to avoid AMD v1 USB4 NHI hangs): open each stream once, rendezvous over gloo before writing, exchange hellos to auto-remap crossed cables, never close on error paths, and run a quiesce + goodbye barrier on teardown.

---

## Installation & Usage Guide

You can run `vllm-strix` either via **Docker Compose (easiest — prebuilt ROCm + PyTorch + vLLM + `gfx1151` kernels, zero SSH keys, automatic USB4 model sync)** or as a **native Python vLLM plugin** in your existing virtualenv.

### Quick Start with Docker / Podman (Recommended for Dual-USB4 `TP=2`)

Works on **Ubuntu, Fedora, Arch/CachyOS, Debian, openSUSE, and Bazzite** (any distro on **Linux 7.2+** with `amdgpu` + `thunderbolt_stream`). `docker-compose.yml` already includes `security_opt: [label=disable]` for Fedora/SELinux hosts.

1. **One-time host setup & preflight check (run on BOTH machines):**
   - **Unlock unified GPU memory (required on stock Linux):** Default Linux `ttm` caps GPU-accessible RAM at 50% of system RAM (only 64 GiB on 128 GiB Strix Halo / 96 GiB on 192 GiB Gorgon Halo). Add to `GRUB_CMDLINE_LINUX` (then regenerate GRUB & reboot):
     - **192 GiB Gorgon Halo (`PRO 495+`):** `iommu=pt ttm.pages_limit=46137344 ttm.page_pool_size=46137344` *(176 GiB usable)*
     - **128 GiB Strix Halo (`395+`):** `iommu=pt ttm.pages_limit=29360128 ttm.page_pool_size=29360128` *(112 GiB usable)*
   - **Enable USB4 streams & verify everything:** Loads mainline `thunderbolt_stream`, exposes `/dev/tbstream0..3`, installs persistent udev + systemd rules across reboots/kernel updates, and **auto-detects active firewalls** (`firewalld` on Fedora/openSUSE, `ufw` on Ubuntu/Debian, or warns on custom `nftables`/`iptables`) to open LAN rendezvous ports `29500–29501/tcp` (pass `--no-firewall` to skip):
   ```bash
   git clone https://github.com/charlie12345/vLLM-AMD.git vllm-strix
   cd vllm-strix
   sudo ./scripts/usb4_setup.sh --install-service
   ./scripts/strix_doctor.sh --peer <PEER_LAN_IP>
   ```
2. **Download a model on ONE node (or split shards across both drives):**
   You do **not** need to copy the model to both machines, configure SSH keys, set up `sshfs`/NFS, or even install Python/`hf` on the host — you can download directly via the container image:
   ```bash
   # Example (run on ONE node — the other node streams weights over dual USB4 automatically):
   docker compose run --rm --entrypoint hf vllm-dual download Qwen/Qwen3.8-Flash-Next-FP8 --local-dir /models/Qwen3.8-Flash-Next-FP8
   ```
3. **Configure `.env` and start both nodes:**
   ```bash
   cp .env.example .env
   # Edit .env on both machines: set MODELS_DIR, MASTER_ADDR (Node 0 IP), PROFILE, MODEL_PATH
   # (KV_CACHE_GB=auto automatically trims >=16 GiB profiles to 8 GiB on 128 GiB Strix Halo)

   # Pull the prebuilt gfx1151 image (~3 GB compressed pull; or `docker compose build` to build locally):
   docker compose pull

   # Terminal on Node 0 (API server on :8080):
   ROLE=head docker compose up

   # Terminal on Node 1 (headless peer):
   ROLE=worker docker compose up
   ```
   *(Using rootless **Podman** on Fedora/Bazzite instead of Docker? Set `group_add: [keep-groups]` in `docker-compose.yml` or pass `--security-opt label=disable --group-add=keep-groups` with `podman run`.)*
   On startup, the container entrypoint (`docker/entrypoint.py`) auto-detects `/dev/tbstream0..3` and your LAN NIC, runs zero-SSH metadata sync (`scripts/strix_usb4_sync.py`, ~0.2s), and streams all missing `.safetensors` shards directly over dual USB4 at **`2.2–2.6 GiB/s`** (host-direct, zero GPU stalls).
   - **Single USB4 cable (`TP=2`):** `ROLE=head docker compose --profile 1cable up vllm-dual-1cable`
   - **Single machine (`TP=1`, no USB4 cables):** `docker compose --profile single up vllm-single`
   - **Slim runtime + fast updates:** The multi-stage `Dockerfile` strips the `_rocm_sdk_devel` compiler toolchain from the final runtime image (**`2.43 GiB` compressed pull** / `8.9 GB` uncompressed) while keeping `vllm-strix` + `_C.so` in its own **`2.8 MiB` compressed** (`13.6 MB` uncompressed) top layer (<1s `docker compose pull` on plugin/kernel updates). Host-mounted `/models` and `/root/.cache/vllm` caches survive every update; always update both nodes together (`docker compose pull && docker compose up -d`).

---

### How Model Splitting Works Across Two Strix / Gorgon Halos (RAM vs. Disk)

People often mix up **how a model is split in RAM** with **where the files live on disk**. They are two separate things — and `vllm-strix` handles both automatically:

#### 1. Splitting in RAM — 100% Automatic (`TP=2`)
You **never** convert, merge, or re-shard a Hugging Face model. Standard `.safetensors` checkpoints work as-is.
When both boxes start with `TP=2`, each machine automatically loads its own **50% slice** of every layer into unified GPU RAM (~150 GiB on Box A + ~150 GiB on Box B for a 300 GiB model) and exchanges activations over the two USB4 cables at `~17–22 µs` per layer.

#### 2. Storing the Files on Disk — Pick Whichever Layout Fits Your SSDs

```text
  Option 1: One Copy (Easiest)       Option 2: Split SSDs (Low Space)      Option 3: Both Drives (Fastest Boot)
  ┌──────────────┐ ┌──────────────┐  ┌──────────────┐ ┌──────────────┐     ┌──────────────┐ ┌──────────────┐
  │ Box A /models│ │ Box B /models│  │ Box A /models│ │ Box B /models│     │ Box A /models│ │ Box B /models│
  │ shards 01-30 │ │   (empty!)   │  │ shards 01-15 │ │ shards 16-30 │     │ shards 01-30 │ │ shards 01-30 │
  │ config.json  │ │              │  │ config.json  │ │              │     │ config.json  │ │ config.json  │
  └──────┬───────┘ └──────▲───────┘  └──────┬───────┘ └──────▲───────┘     └──────────────┘ └──────────────┘
         │  USB4 2.5 GB/s │                 │  USB4 2.5 GB/s │                  (100% local NVMe reads)
         └────────────────┘                 └────────────────┘
```

| Storage Layout | Disk Used (for a 295 GiB model) | How It Works at Startup | Best For |
|---|---:|---|---|
| **Option 1 — One Copy on 1 Box** *(Recommended)* | **295 GiB** on Box A · **0 GiB** on Box B | Download the whole model on Box A only. Leave `/models/<Model>` empty on Box B. At startup, Box B grabs the tiny JSON/tokenizer files (~0.2s) and streams its half over dual USB4 at **`2.2–2.6 GiB/s`**. | Almost everyone (easiest, zero manual file moving) |
| **Option 2 — Split Across Both SSDs** | **~148 GiB** on Box A · **~147 GiB** on Box B *(any ratio!)* | Put *some* `.safetensors` files in `/models/<Model>` on Box A and the *remaining* `.safetensors` files in the **exact same folder path** `/models/<Model>` on Box B (50/50, 70/30, whatever fits). At startup, `strix_usb4_sync.py` compares both folders and each box automatically streams whichever shards live on the peer over dual USB4! | Small SSDs or 295–320 GiB models that don't fit on one drive |
| **Option 3 — Full Copy on Both Boxes** | **295 GiB** on Box A · **295 GiB** on Box B | Identical folder on both machines. Zero cross-box transfer during weight loading. | Fastest cold boot when both drives have spare space |

#### Example: How to Split a Large Model Across Both SSDs (Option 2)

For example, `pipenetwork/GLM-5.3-REAP25-MLX-4bit` (295 GiB) has 30 shards (`model-00001.safetensors` … `model-00030.safetensors`). To put shards `01–15` on Box A and `16–30` on Box B:

**Way A — Download half directly to each machine (never needs 295 GiB free on one drive):**
```bash
# On Box A (downloads config/tokenizer JSONs + shards 01..15):
docker compose run --rm --entrypoint hf vllm-dual download pipenetwork/GLM-5.3-REAP25-MLX-4bit \
  --local-dir /models/GLM-5.3-REAP25-MLX-4bit \
  --exclude "model-0001[6-9].safetensors" "model-000[2-3]?.safetensors"

# On Box B (downloads ONLY shards 16..30 into the exact same folder path):
docker compose run --rm --entrypoint hf vllm-dual download pipenetwork/GLM-5.3-REAP25-MLX-4bit \
  --local-dir /models/GLM-5.3-REAP25-MLX-4bit \
  --include "model-0001[6-9].safetensors" "model-000[2-3]?.safetensors"
```

**Way B — Already downloaded on Box A? Just move any subset of `.safetensors` files to Box B:**
```bash
# Example: move shards 16..30 from Box A to the same folder on Box B, then remove them from Box A:
rsync -av --remove-source-files \
  /path/to/models/GLM-5.3-REAP25-MLX-4bit/model-0001[6-9].safetensors \
  /path/to/models/GLM-5.3-REAP25-MLX-4bit/model-000[2-3]?.safetensors \
  <BOX_B>:/path/to/models/GLM-5.3-REAP25-MLX-4bit/
```

**Then just start both boxes normally (`ROLE=head docker compose up` on Box A, `ROLE=worker docker compose up` on Box B).**
- You do **not** have to split evenly — 10/20, 20/10, or 30/0 all work identically.
- You do **not** need SSH keys, NFS, or `sshfs` — Docker Compose runs `scripts/strix_usb4_sync.py` automatically before vLLM starts (and native users can run it directly with one command; see Method 1 below).
- **Special note for `DeepSeek-V4.1-Flash-1214` (and `1017`):** Because DeepSeek-V4.1 includes a large NVMe Engram table, use `tools/ds41_fetch_rank.py` (`--rank 0` on Box A, `--rank 1` on Box B), `tools/ds41_engram_extract.py --from-hf`, and `tools/ds41_make_dspark.py` to fetch and stage only each rank's exact files.

---

### Native / Bare-Metal Install

`vllm-strix` is a standard vLLM plugin — once built and installed into your vLLM Python environment, `vllm serve` automatically activates it on `gfx1151` without modifying vLLM's core source files.

### Prerequisites

- **Hardware:** 1 or 2 AMD **Gorgon Halo (`Ryzen AI Max+ PRO 495`, Radeon 8065S, up to 192 GiB/node)** or **Strix Halo (`Ryzen AI Max+ 395`, Radeon 8060S, up to 128 GiB/node)** machines (`gfx1151`).
  - **Memory sizing note:** Models using >120 GiB/node at lossless precision (DeepSeek-V4.1-Flash, HY4-Flash-FP8) require **2 × 192 GiB Gorgon Halo (`PRO 495+`)** or a smaller quant on **2 × 128 GiB Strix Halo (`395+`)**; ERNIE-5.5-Flash (~82 GiB/node), Qwen3.8-FP8 (~95 GiB/node), GLM-5.3-NVFP4 (~95 GiB/node), and Qwen3-235B AWQ/DWQ fit on either dual setup (trim `--kv-cache-memory-bytes` to `8 GiB` on 128 GiB nodes where needed).
  - For **single-node (`TP=1`)**: no USB4 cables or kernel driver needed.
  - For **dual-node (`TP=2`)**: 2 × USB4 / Thunderbolt 4 cables connecting both nodes with the `tbstream` driver exposing `/dev/tbstream0..3`, plus a LAN link for Gloo rendezvous (and passwordless SSH if using the helper scripts).
- **Software (on every node):**
  - Linux with ROCm (`10.2+` / PyTorch ROCm SDK) and a virtualenv (`Python 3.12+`) built from our specialized ROCm/gfx1151 vLLM fork **[`charlie12345/vllm`](https://github.com/charlie12345/vllm/tree/rocm-dfly2)** (branch `rocm-dfly2`, which adds ROCm Adaptive Verification for sparse/Triton MLA & indexer, DFly2 ROCm drafter, LingV3 DSpark/EAGLE3, MLA+GQA KV page unification, and 64-bit FP8 offsets; this exact fork is baked into the prebuilt Docker image `ghcr.io/charlie12345/vllm-amd:gfx1151`).
  - Build tools: `cmake >= 3.24`, `ninja` or `make`, `pybind11` (`pip install pybind11`), and `uv` (or `pip`).

---

### Step 1: Clone, Build & Install (run natively on EACH node)

> **Important:** Always build `vllm_strix/_C*.so` natively on each machine rather than copying compiled `.so` files across nodes.

```bash
git clone https://github.com/charlie12345/vLLM-AMD.git vllm-strix
cd vllm-strix

# Point VPY at your vLLM virtualenv's python binary
export VPY=/path/to/vllm-venv/bin/python

# Locate your ROCm SDK (either PyTorch's bundled _rocm_sdk_* or system /opt/rocm)
export ROCM_DEVEL=/path/to/_rocm_sdk_devel   # or /opt/rocm
export ROCM_CORE=/path/to/_rocm_sdk_core     # or /opt/rocm
export PATH="$ROCM_DEVEL/bin:$ROCM_DEVEL/lib/llvm/bin:$PATH"

# 1) Compile the native gfx1151 HIP/C++ kernels + USB4 transport into vllm_strix/_C*.so
cmake -B build -G Ninja \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DROCM_SDK_DEVEL="$ROCM_DEVEL" \
  -DROCM_SDK_CORE="$ROCM_CORE" \
  -DPython3_EXECUTABLE="$VPY" \
  -Dpybind11_DIR="$($VPY -m pybind11 --cmakedir)"
cmake --build build --target _C -j"$(nproc)"

# 2) Install the plugin in editable mode into your vLLM venv
uv pip install --python "$VPY" --no-deps -e .

# 3) Verify the plugin and HIP extension load cleanly
"$VPY" -c "import vllm_strix, vllm_strix._C; print('vllm-strix OK')"
```

#### Optional: Extra dependency for Baidu ERNIE-5.5-Flash-Preview
If you plan to run `baidu/ERNIE-5.5-Flash-Preview`, install Baidu's pure-Python model package (`--no-deps`) on each node (`vllm-strix` automatically bridges it onto ROCm/`gfx1151`):

```bash
git clone https://github.com/baidu/vLLM-ERNIE.git vllm-ernie
uv pip install --python "$VPY" --no-deps -e ./vllm-ernie
```

---

### Step 2: Download a Model

Download any tested checkpoint from Hugging Face (make sure both nodes can access the model directory — either locally on each node, over NFS/`sshfs`, or split across drives):

```bash
# Examples (pick the model you want to run):
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir /path/to/models/NemoChonk-Nano-95B-A7B-Preview
hf download meta-models/Muse-Glimmer-1.5-30B --local-dir /path/to/models/Muse-Glimmer-1.5-30B
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --local-dir /path/to/models/Muse-Glimmer-1.5-30B-assistant
hf download pipenetwork/GLM-5.3-REAP25-MLX-4bit --local-dir /path/to/models/GLM-5.3-REAP25-MLX-4bit
hf download RedHatAI/GLM-5.3-speculator.dspark --local-dir /path/to/models/GLM-5.3-DSpark
hf download Qwen/Qwen3.8-Flash-Next-FP8 --local-dir /path/to/models/Qwen3.8-Flash-Next-FP8
hf download baidu/ERNIE-5.5-Flash-Preview --local-dir /path/to/models/ERNIE-5.5-Flash-Preview
hf download RedHatAI/GLM-5.3-Flash-NVFP4 --local-dir /path/to/models/GLM-5.3-Flash-NVFP4
hf download thinkingmachines/Inkling-2-Mini --local-dir /path/to/models/Inkling-2-Mini
```

---

### Step 3: Run Models

#### Common ROCm / Strix Halo Environment Variables
Export these on every node before running `vllm serve`:

```bash
export VLLM_ROCM_USE_AITER=0
export VLLM_NO_USAGE_STATS=1
export PYTORCH_ROCM_ARCH=gfx1151
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export VLLM_TUNED_CONFIG_FOLDER=/path/to/vllm-strix/vllm_strix/configs
```

#### Option A: Single-Node (`TP=1`) Example — Inkling 2 Mini (26B, DSpark `k=7`)

```bash
VLLM_STRIX_INKLING2=1 VLLM_STRIX_USB4=0 \
"$VPY" -m vllm.entrypoints.cli.main serve /path/to/models/Inkling-2-Mini \
  --served-model-name inkling-2-mini \
  --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --max-model-len 65536 --max-num-seqs 2 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7}' \
  --host 127.0.0.1 --port 8080
```

#### Option B: Running a Large Model Across Two Machines (Dual-USB4 `TP=2`)

Models larger than one machine's memory (176B–400B+ parameters) run across **two Strix Halo boxes using Tensor Parallelism (`TP=2`)** — NOT pipeline splitting. Both machines execute every layer simultaneously in lockstep, each holding half of every attention head, dense projection, and MoE expert in its own unified RAM (~376 GiB combined), while syncing activations over **2 × USB4 cables** (`4 × /dev/tbstreamN` channels, `~17–22 µs` per all-reduce). Clients only talk to **Node 0** (`http://127.0.0.1:8080/v1`); **Node 1** runs headless.

##### 1. Wire & Set Up USB4 Streams (`/dev/tbstream0..3`) on Both Machines
1. Connect **2 × USB4 / Thunderbolt 4 cables** directly between Node 0 and Node 1 (cable order doesn't matter — `vllm-strix` exchanges hellos and auto-remaps crossed cables).
2. Connect both machines to the same LAN (used only for initial Gloo control-plane rendezvous, not token-generation collectives).
3. **Kernel support (Linux 7.2+ / 7.3 / 7.4-rc):** Mainline Linux already includes the `thunderbolt_stream` driver (`USB4STREAM`, merged in **Linux 7.2** and included in **7.3** and **7.4-rc**). Because `vllm-strix` uses pure POSIX `read()`/`write()`/`poll()` with **zero custom ioctls**, no custom kernel patch is required — just make sure your kernel has `CONFIG_USB4_STREAM=m` and `CONFIG_USB4_CONFIGFS=y` enabled. *(Optional: custom `perfopt-usb4s` builds add extra tuning knobs like `rx_napi`, `spin_us`, and `contig_buffers` for lower tail latency, but stock mainline 7.2–7.4-rc works out of the box.)*
4. Load `thunderbolt_stream` and create 2 stream endpoints per cable via `scripts/usb4_setup.sh` on **both** machines (or configure manually via configfs / Intel [`tbtools`](https://github.com/intel/tbtools)):
   ```bash
   # Run on BOTH Node 0 and Node 1 (add --install-service to persist across reboots & kernel upgrades):
   sudo ./scripts/usb4_setup.sh --user "$USER" --install-service
   ```
   *(Testing with 1 USB4 cable instead of 2? `usb4_setup.sh` creates `/dev/tbstream0..1` automatically; export `VLLM_STRIX_USB4_DEVICES=/dev/tbstream0,/dev/tbstream1` on both nodes.)*

##### 2. Make the Model Files Accessible on Both Machines
Both nodes load their TP=2 shard from the same model directory path. Choose whichever fits your storage:

- **Method 1 — Direct Dual-USB4 Model Loading (Recommended, Default — `2.2–2.6 GiB/s`, zero `sshfs`/NFS, zero GPU stalls):**
  Keep **one copy** of the model on a single machine (or **split** large 300+ GiB checkpoints across both NVMe drives). `vllm-strix` automatically streams every missing `.safetensors` shard directly over the paired `/dev/tbstream0..3` USB4 cables from CPU memory (`Channel::host_send` / `host_recv`, enabled by default via `VLLM_STRIX_USB4_LOAD=1`) while dropping read-once pages via `POSIX_FADV_DONTNEED` so desktop UI and swap stay completely untouched. It has **zero impact on inference USB4 streams** (runs only during weight loading, then hands the paired channels straight back to HIP-graph collectives).

  Use either **zero-SSH automatic sync** (`scripts/strix_usb4_sync.py`, run automatically by Docker Compose) or the one-shot SSH helper (`scripts/usb4_link_model.py`):
  ```bash
  # Option 1A — Zero-SSH automatic sync (works for BOTH single-copy and split-NVMe, run on both nodes before vllm serve):
  # Node 0:
  python3 scripts/strix_usb4_sync.py --node-rank 0 --master-addr <NODE0_IP> --dir /path/to/models/GLM-5.3-REAP25-MLX-4bit
  # Node 1:
  python3 scripts/strix_usb4_sync.py --node-rank 1 --master-addr <NODE0_IP> --dir /path/to/models/GLM-5.3-REAP25-MLX-4bit

  # Option 1B — One-shot SSH staging (single copy on Node 1 -> run ONCE on Node 0):
  python3 scripts/usb4_link_model.py \
    --peer node1 \
    --remote-dir /path/to/models/Qwen3.8-Flash-Next-FP8 \
    --local-dir  /path/to/models/Qwen3.8-Flash-Next-FP8

  # Option 1C — One-shot SSH staging for split-NVMe (shards 1-20 on Node 1, shards 21-30 on Node 0):
  python3 scripts/usb4_link_model.py \
    --peer node1 \
    --remote-dir       /path/to/models/GLM-5.3-REAP25-part1 \
    --local-shards-dir /path/to/models/GLM-5.3-REAP25-part2 \
    --local-dir        /path/to/models/GLM-5.3-REAP25-MLX-4bit \
    --peer-unified-dir /path/to/models/GLM-5.3-REAP25-MLX-4bit
  ```
- **Method 2 — Full local copy on both NVMe drives:** If both machines have enough NVMe space for the full checkpoint, keep identical copies at the same path on both nodes (no `.strix_remote.json` needed).
- **Method 3 — `sshfs` / NFS / HTTP fallback:** If you prefer mounting over LAN (`sshfs -o ro,reconnect node1:/path /path` with `VLLM_STRIX_LOAD_CLONE=1`) or forcing HTTP shard streaming (`VLLM_STRIX_USB4_LOAD=0`), both fallbacks remain supported.

##### 3. Start Both Nodes (Side-by-Side Example: `Qwen3.8-Flash-Next-FP8`)
Replace `<NODE0_IP>`, `<NODE1_IP>`, and `<LAN_NIC>` (e.g. `enp191s0` / `eth0`) with your LAN values, then run **Terminal 1 on Node 0** and **Terminal 2 on Node 1** at the same time:

**Node 0 (API Server — rank 0):**
```bash
export VLLM_ROCM_USE_AITER=0 VLLM_NO_USAGE_STATS=1 PYTORCH_ROCM_ARCH=gfx1151
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export VLLM_TUNED_CONFIG_FOLDER=/path/to/vllm-strix/vllm_strix/configs
export GLOO_SOCKET_IFNAME=<LAN_NIC> VLLM_HOST_IP=<NODE0_IP>
export VLLM_STRIX_USB4=1 VLLM_STRIX_LOAD_CLONE=1 VLLM_STRIX_LMHEAD_W8=1

"$VPY" -m vllm.entrypoints.cli.main serve /path/to/models/Qwen3.8-Flash-Next-FP8 \
  --distributed-executor-backend mp --nnodes 2 --tensor-parallel-size 2 \
  --master-addr <NODE0_IP> --master-port 29500 --node-rank 0 \
  --host 127.0.0.1 --port 8080 \
  --served-model-name qwen3.8-flash-next-strix \
  --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --max-model-len 131072 --max-num-seqs 2 --max-num-batched-tokens 4096 \
  --kv-cache-memory-bytes 17179869184 --safetensors-load-strategy eager \
  --limit-mm-per-prompt '{"image":32,"video":0}' --mm-encoder-tp-mode data --mm-encoder-attn-backend TRITON_ATTN \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
  --distributed-timeout-seconds 7200 --cpu-distributed-timeout-seconds 7200
```

**Node 1 (Headless Peer — rank 1):**
```bash
export VLLM_ROCM_USE_AITER=0 VLLM_NO_USAGE_STATS=1 PYTORCH_ROCM_ARCH=gfx1151
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export VLLM_TUNED_CONFIG_FOLDER=/path/to/vllm-strix/vllm_strix/configs
export GLOO_SOCKET_IFNAME=<LAN_NIC> VLLM_HOST_IP=<NODE1_IP>
export VLLM_STRIX_USB4=1 VLLM_STRIX_LOAD_CLONE=1 VLLM_STRIX_LMHEAD_W8=1

"$VPY" -m vllm.entrypoints.cli.main serve /path/to/models/Qwen3.8-Flash-Next-FP8 \
  --distributed-executor-backend mp --nnodes 2 --tensor-parallel-size 2 \
  --master-addr <NODE0_IP> --master-port 29500 --node-rank 1 --headless \
  --served-model-name qwen3.8-flash-next-strix \
  --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --max-model-len 131072 --max-num-seqs 2 --max-num-batched-tokens 4096 \
  --kv-cache-memory-bytes 17179869184 --safetensors-load-strategy eager \
  --limit-mm-per-prompt '{"image":32,"video":0}' --mm-encoder-tp-mode data --mm-encoder-attn-backend TRITON_ATTN \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
  --distributed-timeout-seconds 7200 --cpu-distributed-timeout-seconds 7200
```

> **Tip:** To run any of the other models below across two machines, keep the exact same `--distributed-executor-backend mp --nnodes 2 --tensor-parallel-size 2 --master-addr ... --node-rank 0/1` block and swap in that model's env vars and flags.

#### Per-Model Serving Recipes (`TP=2` flags to substitute into the command above)

<a id="nemochonk-nano-95b-setup"></a>
<details>
<summary><strong>0a. Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)</strong> (61.6 code / 73.7 edit / 84.0 math / 92.4 peak tok/s, 107.9 tok/s @ C=4, 2,285 tok/s prefill, 1M ctx, Vision, MTP k=3)</summary>

> **Model:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`59 GiB`, `30.0 GiB`/node at `TP=2`, fits comfortably on both `2 × 128 GiB` Strix Halo `395+` and `2 × 192 GiB` Gorgon Halo `PRO 495+`). Requires `mistral-common>=2.0.0rc1` (`uv pip install --prerelease=allow "mistral-common[image]>=2.0.0rc1"`, already baked into the Docker image) and our `charlie12345/vllm@rocm-dfly2` fork.
> - **Default Near-Lossless `W8` (`scripts/serve_hermes.sh up nemochonk`, `true KL = 0.00097`):** `33.5 ms/step` (**3.81×** vs stock ROCm), **47.7 tok/s** prose, **61.6 tok/s** code, **73.7 tok/s** edit, **84.0 tok/s** math (`high`), **92.0 / 107.9 tok/s** agg at `c=2`/`c=4`, **2,285 tok/s** 16K prefill, **1,804 tok/s** sustained @ 93.2K needle (PASS).
> - **100% Target-Lossless BF16/MXFP8/MXFP4:** set `VLLM_STRIX_LMHEAD_W8=0 VLLM_STRIX_NEMOCHONK_DENSE_W8=0` (keeps dedicated `W4` MTP draft head at `0.000` target KLD → `44.3 ms/step`, **50.5** code / **65.7** math / **2,106 tok/s** 16K prefill).
> - **Reasoning effort note:** Mistral 5 accepts `reasoning_effort` values `"low"`, `"high"`, or `"max"` (not `"medium"`).

```bash
# Extra env (near-lossless W8 default; set LMHEAD_W8=0 and NEMOCHONK_DENSE_W8=0 for 100% target-lossless):
export VLLM_ROCM_USE_AITER=0
export VLLM_STRIX_LOAD_CLONE=0
export VLLM_STRIX_LMHEAD_W8=1
export VLLM_STRIX_W8_PAD=1
export VLLM_STRIX_NEMOCHONK=1
export VLLM_STRIX_NEMOCHONK_DENSE_W8=w8
export VLLM_STRIX_NEMOCHONK_DRAFT_LMHEAD=w4
export VLLM_STRIX_NEMOCHONK_LOCAL_ARGMAX=1
export VLLM_STRIX_NEMOCHONK_SPARSE_MQA_HIP=1
export VLLM_STRIX_NEMOCHONK_GATE_BF16=1
export VLLM_STRIX_USB4_FUSED_MAX=32768
export VLLM_STRIX_MX_MAX_T=8
export VLLM_STRIX_PREFILL_AR_PIPE=1
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256

# Model flags:
--served-model-name nemochonk-nano-95b-strix \
--config-format mistral --tokenizer-mode mistral --load-format mistral \
--dtype bfloat16 --max-model-len 1048576 --max-num-seqs 4 --max-num-batched-tokens 8192 \
--kv-cache-memory-bytes 17179869184 \
--limit-mm-per-prompt '{"image":16}' --mm-encoder-attn-backend TRITON_ATTN \
--safetensors-load-strategy lazy \
--enable-auto-tool-choice --tool-call-parser mistral --reasoning-parser mistral \
--compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
--speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```
</details>

<a id="muse-glimmer-15-setup"></a>
<details>
<summary><strong>0b. Muse-Glimmer-1.5-30B + DFlash-2</strong> (W8: 45.9 code / 69.5 math / 103.2 tool tok/s, KL=0.0022 · Q4KM: 51.0 code / 75.0 math / 106.5 tool · 1,150 tok/s prefill, 1M ctx, Vision+Video)</summary>

> **Models:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`56 GiB`) + [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`5.2 GiB` DFlash-2 `block_size=16`) — fits easily on both `2 × 128 GiB` Strix Halo `395+` and `2 × 192 GiB` Gorgon Halo `PRO 495+`.
> - **`VLLM_STRIX_GLIMMER_OPT=w8` (default, `KL=0.00217`, `99.68%` top-1):** online per-channel INT8 with single-pass `w8_i8_wmma_bf16` (`M=1..32`) + 4-chunk prefill USB4 AR overlap (**45.9** code / **69.5** math / **31.6** prose / **103.2** tool / **1,136 tok/s** @ 11.8K prefill).
> - **`VLLM_STRIX_GLIMMER_OPT=q4km:<dir>` (`KL=0.0684`, `97.64%` top-1):** calibrated GPTQ INT4 (`w4_g128_wmma_bf16`, **51.0** code / **75.0** math / **43.0** prose / **106.5** tool).
> - **`VLLM_STRIX_GLIMMER_OPT=lossless` (`KL=0.000`):** 100% bit-exact BF16 target + W8 draft (**19.8** code / **36.0** math / **59.5** tool / **1,150 tok/s** prefill).

```bash
# Extra env:
export VLLM_STRIX_LOAD_CLONE=0
export VLLM_STRIX_GLIMMER_OPT=w8         # lossless | w8 | w4 | q4km:/path/to/gptq
export VLLM_STRIX_PREFILL_AR_PIPE=1

# Model flags:
--served-model-name muse-glimmer-1.5-30b-strix \
--dtype bfloat16 --kv-cache-dtype bfloat16 \
--max-model-len 1048576 --max-num-seqs 16 --max-num-batched-tokens 8192 \
--kv-cache-memory-bytes 17179869184 \
--limit-mm-per-prompt '{"image":16,"video":2}' --mm-encoder-attn-backend TRITON_ATTN \
--safetensors-load-strategy lazy --generation-config auto \
--enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
--speculative-config '{"method":"dflash","model":"/path/to/Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15,"enable_adaptive_verification":false}'
```
</details>

<details>
<summary><strong>1. Qwen4-35B-A3B (Full BF16, Obliterated, or NVFP4) + DFlash2</strong> (BF16: 126 tok/s HumanEval, 94 tok/s 1K coding, 2,586 tok/s prefill @ 61K · NVFP4: 182 tok/s math, 173 tok/s HumanEval, 1M ctx, Vision)</summary>

> **Note:** Pass `--tokenizer /path/to/Qwen4-35B-A3B/tokenizer-compat` for the fast Rust tokenizer + chat template.
> - **100% Lossless Native BF16 (`Qwen/Qwen4-35B-A3B`, `serve_hermes.sh up qwen4bf16`):** Set `VLLM_STRIX_MOE_BF16=1`, `VLLM_STRIX_LMHEAD_W8=0`, `VLLM_STRIX_QWEN4_DENSE_W8=0` — **zero quantization anywhere** (`46.5–48.6 ms/step`, **125.5 tok/s** HumanEval at `MAL=6.10`, **94.0 tok/s** 1K Python LRU, **2,585.5 tok/s** prefill @ 61.3K, **71–74 GiB free/node**).
> - **Fastest NVFP4 (`RadixArk/Qwen4-35B-A3B-NVFP4`, `serve_hermes.sh up qwen4`):** `VLLM_STRIX_QWEN4_DENSE_W8=attn` + `VLLM_STRIX_LMHEAD_W8=1` applies native `i8_to_bf16x2` INT8 (+128 B pad) to GDN/QSA/`lm_head` while keeping Hyper-Connections, DFlash2, vision, and KV cache in exact padded BF16 (**28.2 ms/step**, **181.7 tok/s** math, **100.6 tok/s** 1K Python coding, **144.4 agg tok/s** BS=4); set `=0` for 100% bit-exact BF16 dense (**173.0 tok/s** HumanEval, **2,592 tok/s** prefill @ 57K) or `=1` for all-dense INT8 (**183.1 tok/s** GSM8K).

```bash
# Extra env (100% lossless BF16 shown; for NVFP4 set LMHEAD_W8=1 and QWEN4_DENSE_W8=attn):
export VLLM_STRIX_MOE_BF16=1
export VLLM_STRIX_LMHEAD_W8=0
export VLLM_STRIX_QWEN4_AUX_MODE=norm_mean
export VLLM_STRIX_QWEN4_DENSE_W8=0      # 0 = 100% bit-exact padded BF16 dense, attn = INT8 GDN/QSA, 1 = all-dense INT8

# Model flags (use /path/to/Qwen4-35B-A3B for BF16 or /path/to/Qwen4-35B-A3B-NVFP4 for NVFP4):
--served-model-name qwen4-35b-a3b-strix \
--tokenizer /path/to/Qwen4-35B-A3B/tokenizer-compat --trust-remote-code \
--dtype bfloat16 --kv-cache-dtype bfloat16 \
--max-model-len 262144 --max-num-seqs 4 --max-num-batched-tokens 4096 \
--kv-cache-memory-bytes 34359738368 \
--limit-mm-per-prompt '{"image":32,"video":0}' --mm-encoder-tp-mode data --mm-encoder-attn-backend TRITON_ATTN \
--safetensors-load-strategy lazy \
--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
--speculative-config '{"method":"dflash","model":"/path/to/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"attention_backend":"TRITON_ATTN"}'
```
</details>

<details>
<summary><strong>2. Qwen3.8-Flash-Next-FP8</strong> (176B flagship all-rounder: 71 tok/s code, 1,510 tok/s prefill, 128K, Vision)</summary>

```bash
# Extra env:
export VLLM_STRIX_LMHEAD_W8=1

# Model flags:
--served-model-name qwen3.8-flash-next-strix \
--dtype bfloat16 --kv-cache-dtype bfloat16 \
--max-model-len 131072 --max-num-seqs 2 --max-num-batched-tokens 4096 \
--kv-cache-memory-bytes 17179869184 \
--limit-mm-per-prompt '{"image":32,"video":0}' --mm-encoder-tp-mode data --mm-encoder-attn-backend TRITON_ATTN \
--safetensors-load-strategy eager \
--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
--speculative-config '{"method":"mtp","num_speculative_tokens":5}'
```
</details>

<details>
<summary><strong>3. Baidu ERNIE-5.5-Flash-Preview</strong> (100% lossless MXFP4+FP8+BF16 lm_head, 51 tok/s math, 128K, DSpark k=7)</summary>

```bash
# Extra env (requires baidu/vLLM-ERNIE installed):
export VLLM_STRIX_LMHEAD_W8=0
export VLLM_STRIX_W8_PAD=1
export VLLM_STRIX_MOE_WMMA_CFG=3
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256

# Model flags:
--served-model-name ernie-5.5-flash-strix \
--dtype bfloat16 --kv-cache-dtype auto \
--max-model-len 131072 --max-num-seqs 2 --max-num-batched-tokens 4096 \
--kv-cache-memory-bytes 17179869184 \
--safetensors-load-strategy eager --trust-remote-code \
--enable-auto-tool-choice --tool-call-parser ernie5 --reasoning-parser ernie5 \
--speculative-config '{"method":"dspark","num_speculative_tokens":7}'
```
</details>

<details>
<summary><strong>4. GLM-5.3 REAP25 (Full 78L, MLX-4bit + Adaptive DSpark k=8)</strong> (21.3 tok/s math, 18.9 JSON, 18.4 tool call, 261 tok/s prefill, 64K)</summary>

> **Note:** Patch `quantization_config.quant_method` in `config.json` to `"strix_mlx4"` (keeping `bits: 4`, `group_size: 64`) so vLLM selects `StrixMlx4Config` directly on `pipenetwork/GLM-5.3-REAP25-MLX-4bit` with zero disk conversion. Stage the 295 GiB checkpoint across both drives with `scripts/usb4_link_model.py` (loads in `187s` over dual USB4).

```bash
# Extra env:
export VLLM_STRIX_MOE_WMMA_CFG=1
export VLLM_STRIX_W4_DEDUP=1
export VLLM_STRIX_MOE_GU_LPR=16
export VLLM_STRIX_W4_PAD=1
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256

# Model flags:
--served-model-name glm-5.3-reap25-strix \
--dtype bfloat16 --kv-cache-dtype bfloat16 \
--max-model-len 65536 --max-num-seqs 2 --max-num-batched-tokens 4096 \
--kv-cache-memory-bytes 7851737088 \
--attention-backend ROCM_AITER_MLA_SPARSE --safetensors-load-strategy lazy --trust-remote-code \
--enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
--speculative-config '{"method":"dspark","model":"/path/to/GLM-5.3-DSpark","num_speculative_tokens":8,"enable_adaptive_verification":true}'
```
</details>

<details>
<summary><strong>5. GLM-5.3-Flash-NVFP4</strong> (321B/18B active, 35 tok/s, 128K, MTP k=5)</summary>

```bash
# Extra env:
export VLLM_STRIX_GLM53=1
export VLLM_STRIX_HY4FLASH=1
export VLLM_STRIX_LMHEAD_W8=0
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256

# Model flags:
--served-model-name glm-5.3-flash-strix \
--dtype bfloat16 --kv-cache-dtype bfloat16 \
--max-model-len 131072 --max-num-seqs 2 --max-num-batched-tokens 2048 \
--kv-cache-memory-bytes 17179869184 \
--limit-mm-per-prompt '{"image":0,"video":0}' \
--attention-backend ROCM_AITER_MLA_SPARSE --safetensors-load-strategy eager \
--enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
--speculative-config '{"method":"mtp","num_speculative_tokens":5}'
```
</details>

<a id="deepseek-v41-flash-1214-setup"></a>
<details>
<summary><strong>6. DeepSeek-V4.1-Flash-1214</strong> (Official MXFP4+MXFP8, 41–46 tok/s code/edit/JSON, ~1,590 tok/s prefill, 256K, Vision, DSpark k=4)</summary>

> **Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — requires **2 × 192 GiB Gorgon Halo (`PRO 495+`)** (`~136 GiB` RAM on Node 0 / `~156 GiB` RAM on Node 1 with default `--rows0 1056`, or `~146 GiB` each with `--rows0 1152` on a symmetric headless pair; plus `96 GiB`/node on NVMe for the FP8 Engram tables, zero duplicated weight shards).

**Step 1 — Stage each rank's exact weights, vision encoder, NVMe Engram tables, and DSpark draft dir** (run `--rank 0` on Node 0 and `--rank 1` on Node 1):
```bash
REPO="deepseek-ai/DeepSeek-V4.1-Flash-1214"
RANK=0   # set RANK=1 on Node 1
OUT="/path/to/models/DeepSeek-V4.1-Flash-1214-strix-r${RANK}"

# 1. Per-rank MXFP4+MXFP8 weight shards + config/tokenizer metadata (downloads only this rank's half):
#    Pass --rows0 1152 on BOTH nodes for a balanced 50/50 MoE split on two headless 192 GiB boxes
#    (the default --rows0 1056 leaves ~20 GiB extra headroom on Node 0 if it also runs a desktop GUI).
python3 tools/ds41_fetch_rank.py --repo "$REPO" --rank "$RANK" --out "$OUT" --fetch-meta

# 2. Vision encoder (926 MB, BF16):
python3 tools/ds41_fetch_vision.py --repo "$REPO" --out "$OUT"

# 3. Stream & verify this rank's 12 Engram heads directly from HF (96 GiB on NVMe; no GGUF required):
python3 tools/ds41_engram_extract.py --from-hf "$REPO" --rank "$RANK" --out "$OUT" --verify

# 4. Symlink both nodes to the same canonical path and build the lightweight built-in DSpark draft dir:
ln -sfn "$OUT" /path/to/models/DeepSeek-V4.1-Flash-1214-strix
python3 tools/ds41_make_dspark.py /path/to/models/DeepSeek-V4.1-Flash-1214-strix \
  /path/to/models/DeepSeek-V4.1-Flash-1214-dspark
```

**Step 2 — Launch over dual-USB4 `TP=2`** (or simply run `scripts/serve_hermes.sh up ds41`):
```bash
# Extra env:
export VLLM_STRIX_W8_PAD=1
export VLLM_STRIX_DS41_REPLAY=2
export VLLM_STRIX_DS41_ENGRAM_DEFER=1
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True

# Model flags:
--served-model-name deepseek-v4.1-flash-strix \
--max-model-len 262144 --max-num-seqs 2 --max-num-batched-tokens 4096 \
--kv-cache-memory-bytes 2147483648 \
--limit-mm-per-prompt '{"image":32}' --mm-encoder-tp-mode data --mm-encoder-attn-backend TRITON_ATTN \
--safetensors-load-strategy eager \
--attention-config '{"sparse_mla_shard_q_min_tokens":256}' \
--enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
--override-generation-config '{"temperature":0.6,"top_p":0.95}' \
--speculative-config '{"method":"dspark","model":"/path/to/DeepSeek-V4.1-Flash-1214-dspark","num_speculative_tokens":4,"enable_adaptive_verification":true}'
```
</details>

<details>
<summary><strong>7. Tencent HY4-Flash-FP8</strong> (Lossless FP8, 850 tok/s prefill, 64K, Vision, DFly2 k=5)</summary>

```bash
# Extra env:
export VLLM_STRIX_HY4FLASH=1
export VLLM_STRIX_LMHEAD_W8=0
export VLLM_STRIX_W8_PAD=1
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256

# Model flags:
--served-model-name hy4-flash-strix \
--dtype bfloat16 --kv-cache-dtype bfloat16 \
--max-model-len 65536 --max-num-seqs 2 --max-num-batched-tokens 1024 \
--kv-cache-memory-bytes 6442450944 \
--limit-mm-per-prompt '{"image":4,"video":0}' --mm-encoder-attn-backend TRITON_ATTN \
--safetensors-load-strategy lazy \
--enable-auto-tool-choice --tool-call-parser hy_v4 --reasoning-parser hy_v4 \
--speculative-config '{"method":"dfly","num_speculative_tokens":5}'
```
</details>

<details>
<summary><strong>8. Qwen3-235B-A22B AWQ / 3-bit DWQ</strong> (256K, EAGLE3 k=1)</summary>

```bash
# Extra env (add VLLM_STRIX_W3_MLX=/path/to/3bit-DWQ to use hybrid 3-bit experts):
export VLLM_STRIX_MOE_SPLIT=1

# Model flags:
--served-model-name qwen3-235b-a22b-strix \
--max-model-len 262144 --max-num-seqs 4 --kv-cache-memory-bytes 34359738368 \
--safetensors-load-strategy eager --enable-auto-tool-choice --tool-call-parser hermes \
--speculative-config '{"model":"/path/to/Qwen3-235B-A22B-Instruct-2507-eagle3","num_speculative_tokens":1}'
```
</details>

<details>
<summary><strong>9. Kimi-K3.1-Pro REAP80-q6 + DSpark k=7</strong> (92L MXFP4+MLX-q6, 13.8 tok/s code, 174 tok/s prefill, 64K)</summary>

> **Note:** Requires `2 × 192 GiB` Gorgon Halo (`~8.2–8.5 GiB` free/node with 5 GiB BF16 KV = 69.2K tok). Keep `strix-mem-guard.service` active on both nodes and boot with `kho=off` (`CmaFree: 0 kB`).

```bash
# Extra env:
export VLLM_STRIX_USB4_LOAD=1
export VLLM_STRIX_W8_PAD=0
export VLLM_STRIX_LOAD_CLONE=0
export VLLM_STRIX_DEFAULT_ATTN=TRITON_ATTN
export STRIX_SEG_AUTOTUNE=0
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256

# Model flags:
--served-model-name kimi-k3.1-reap80-strix \
--dtype bfloat16 --kv-cache-dtype bfloat16 \
--max-model-len 65536 --max-num-seqs 2 --max-num-batched-tokens 2048 \
--kv-cache-memory-bytes 5368709120 \
--limit-mm-per-prompt '{"image":0,"video":0}' \
--attention-backend ROCM_AITER_MLA_SPARSE --safetensors-load-strategy lazy --trust-remote-code \
--enable-auto-tool-choice --tool-call-parser kimi_k3 --reasoning-parser kimi_k3 \
--speculative-config '{"method":"dspark","model":"/path/to/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":7,"enable_adaptive_verification":false,"attention_backend":"TRITON_ATTN"}'
```
</details>

<details>
<summary><strong>10. LingSante-3.1-air-VL-MXFP4 + MTP Overlay</strong> (125B Medical Vision-Language: 68–91 tok/s w/ lossless MTP k=2, 50 tok/s base, 2,407 tok/s prefill, 128K, Vision)</summary>

> **Note:** Works out of the box with [`inclusionAI/LingSante-3.1-air-VL-MXFP4`](https://huggingface.co/inclusionAI/LingSante-3.1-air-VL-MXFP4) (`64.8 GiB`, `32.9 GiB/node` at `TP=2`, **1.6–1.7× faster split `TP=2` than single-node `TP=1`**). For a free **+35% to +82% lossless speedup**, overlay the 3 files (`1.56 GiB`) from [`manateelazycat/LingSante-3.1-air-VL-MTP-Overlay`](https://huggingface.co/manateelazycat/LingSante-3.1-air-VL-MTP-Overlay) via symlinks and pass `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` (`docker/entrypoint.py` and `serve_hermes.sh up ling31air` enable it automatically when detected).

```bash
# Extra env:
export VLLM_STRIX_LOAD_CLONE=0
export VLLM_STRIX_LMHEAD_W8=1
export VLLM_STRIX_W8_PAD=1
export VLLM_STRIX_MOE_WMMA_CFG=0

# Model flags (drop --speculative-config if running base checkpoint without MTP overlay):
--served-model-name lingsante-3.1-air-vl-strix \
--dtype bfloat16 --kv-cache-dtype bfloat16 \
--max-model-len 131072 --max-num-seqs 4 --max-num-batched-tokens 8192 \
--kv-cache-memory-bytes 34359738368 \
--limit-mm-per-prompt '{"image":16,"video":0}' --mm-encoder-tp-mode data --mm-encoder-attn-backend TRITON_ATTN \
--safetensors-load-strategy lazy --trust-remote-code \
--enable-auto-tool-choice --tool-call-parser ling3 --reasoning-parser ling3 \
--speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```
</details>

<details>
<summary><strong>11. LingSante-3.1-flash-MXFP4 + Adaptive DSpark k=5 + GPTQ INT4 Dense</strong> (72L Flagship Medical: 38 tok/s math/code, 27.5 tok/s med think, 626 tok/s prefill, KLD=0.0097)</summary>

> **Note:** Requires `2 × 192 GiB` Gorgon Halo (`16–17 GiB` free/node with DSpark + `8 GiB` BF16 KV = `355K` tok). Runs 100% lossless FP8 dense by default (`LING31_DENSE4=0`, `21–35 tok/s`, `470 tok/s` prefill). For **+19% to +33% faster decode and +33% faster prefill (`625.7 tok/s`)** at **`KLD = 0.00972`** (`0.00951` held-out clinical medicine, `98.3%` top-1 agreement), calibrate the 423 non-`kv_b_proj` block-FP8 dense projections once via `VLLM_STRIX_GPTQ_CALIB=<dir>` and serve with `VLLM_STRIX_DENSE4=gptq:<dir>` (or `LING31_DENSE4=gptq LING31_DSPARK=1 scripts/serve_hermes.sh up ling31`).

```bash
# Extra env:
export VLLM_STRIX_USB4_LOAD=1
export VLLM_STRIX_LOAD_CLONE=0
export VLLM_STRIX_LMHEAD_W8=1
export VLLM_STRIX_W8_PAD=1
export VLLM_STRIX_W4_PAD=1
export VLLM_STRIX_MOE_WMMA_CFG=0
export VLLM_STRIX_DENSE4=gptq:/path/to/ling31/gptq   # omit or set 0 for lossless FP8 dense

# Model flags:
--served-model-name lingsante-3.1-flash-strix \
--dtype bfloat16 --kv-cache-dtype bfloat16 \
--max-model-len 131072 --max-num-seqs 2 --max-num-batched-tokens 8192 \
--kv-cache-memory-bytes 8589934592 \
--safetensors-load-strategy lazy --trust-remote-code \
--default-chat-template-kwargs '{"enable_thinking":false}' \
--enable-auto-tool-choice --tool-call-parser ling3 --reasoning-parser ling3 \
--speculative-config '{"method":"dspark","model":"/path/to/LingSante-3.1-flash-MXFP4-DSpark","num_speculative_tokens":5,"enable_adaptive_verification":true}'
```
</details>

#### Option C: Using the Bundled Launcher Scripts
Edit the model paths, venv path, and node IPs at the top of `scripts/strix_pair.sh` and `scripts/serve_hermes.sh` to match your machines, then launch/stop any profile in one command:

```bash
# Generic launcher (rank 0 API server + rank 1 headless peer via systemd-run)
scripts/strix_pair.sh up /path/to/model [vllm serve args...]
scripts/strix_pair.sh down

# Preconfigured model profiles (nemochonk | glimmer15 | qwen4bf16 | qwen4abl | qwen4 | ling31air | kimi31reap | glm53reap | ling31 | ernie55 | qwen38 | glm53 | hy4 | ds41 | w4 | dwq)
scripts/serve_hermes.sh up nemochonk
scripts/serve_hermes.sh up glimmer15
scripts/serve_hermes.sh up qwen4bf16
scripts/serve_hermes.sh up qwen4
scripts/serve_hermes.sh up kimi31reap
scripts/serve_hermes.sh up glm53reap
scripts/serve_hermes.sh up ernie55
scripts/serve_hermes.sh up qwen38
scripts/serve_hermes.sh up glm53
scripts/serve_hermes.sh up hy4
scripts/serve_hermes.sh up ds41
scripts/serve_hermes.sh down
```

---

### Step 4: Test & Connect Clients

Once `/health` returns `200 OK`, any OpenAI-compatible client (Open WebUI, Cline, Roo Code, Hermes, `dsh`, Python `openai` SDK) can connect to `http://127.0.0.1:8080/v1`:

```bash
# Check server health and active model name
curl -sf http://127.0.0.1:8080/health && echo "OK"
curl -s http://127.0.0.1:8080/v1/models

# Run a quick streaming chat completion
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ernie-5.5-flash-strix",
    "messages": [{"role": "user", "content": "Write a 10-line Python LRU cache."}],
    "temperature": 0.0,
    "stream": true
  }'
```

### Troubleshooting Checklist

- **Always set `VLLM_ROCM_USE_AITER=0`** on `gfx1151` — AITER targets CDNA (`gfx942`/`gfx950`) and will fail or mis-select kernels on RDNA 3.5.
- **Check USB4 stream permissions** (`ls -l /dev/tbstream*`) and make sure `GLOO_SOCKET_IFNAME` matches the LAN interface connecting both nodes.
- **Long checkpoint loads:** pass `--distributed-timeout-seconds 7200 --cpu-distributed-timeout-seconds 7200` and `VLLM_STRIX_LOAD_CLONE=1` so multi-shard loads over `sshfs`/LAN don't time out or spike GTT memory.
- **KV cache dtype:** use `--kv-cache-dtype auto` for ERNIE-5.5 (HCA requires `fp8_ds_mla`; `ernie55.py` automatically keeps DSA layers in BF16) and `--kv-cache-dtype bfloat16` for Qwen3.8, GLM-5.3, HY4-Flash, and Inkling 2.

---

### Key Environment Variables

| Env Var | Default | Meaning |
|---|---|---|
| `VLLM_STRIX_PLATFORM` | `1` | `0` disables the platform plugin (stock ROCm) |
| `VLLM_STRIX_USB4` | `1` | `0` keeps stock collectives |
| `VLLM_STRIX_QUANT` | `1` | `0` keeps stock quantization kernels |
| `VLLM_STRIX_W8` | `1` | `0` keeps stock FP8/INT8 linear kernels |
| `VLLM_STRIX_W8_PAD` | `0` (`1` in profiles) | Pads 4 KiB-multiple FP8 rows by +128 B to avoid MALL/DRAM channel aliasing |
| `VLLM_STRIX_USB4_DEVICES` | auto (cable-first) | Explicit `/dev/tbstreamN` stream list (auto-interleaves across physical cables via configfs when unset) |
| `VLLM_STRIX_USB4_WEIGHTS` | equal (`1,1,...`) | Optional comma-separated per-stream striping weights (e.g. `2,1,2,1` for asymmetric cables) |
| `VLLM_STRIX_USB4_CAPACITY_MB` | `64` | Pinned TX/RX buffer size per stream |
| `VLLM_STRIX_USB4_TIMEOUT_MS` | `600000` | Per-op transport timeout (covers compile skew; sibling streams fast fail-stop on peer abort) |
| `VLLM_STRIX_W4_GEMV_MAX_M` / `W8_GEMV_MAX_M` | `16` | Decode GEMV cutoff (above uses dequant + hipBLASLt) |
| `VLLM_STRIX_MOE_MAX_T` | `16` | Custom MoE decode cutoff (above uses WMMA/Triton prefill) |
| `VLLM_STRIX_USB4_LOAD` | `1` | Streams missing `.strix_remote.json` shards directly over dual USB4 (`USB4-host`, `2.2–2.6 GiB/s`, zero GPU kernels + `POSIX_FADV_DONTNEED`); set `0` for HTTP fallback |
| `VLLM_STRIX_W4_DEDUP` | `1` | Enables 0-LDS 3-word wave32 ballot MoE weight dedup for W4/MLX-4bit verify (`2 <= T <= 12`, **1.70×** on 75L `T=9`) |
| `VLLM_STRIX_MOE_GU_LPR` | `16` | Lanes-per-row for W4 MoE gate+up kernel (`16` optimal on 192E/top-8) |
| `VLLM_STRIX_W4_PAD` | `1` | Pads 2 KiB+ multiple-of-1 KiB W4/MLX-4bit rows by +128 B to eliminate MALL aliasing (**2.8–3.7×** on `M=9`) |
| `VLLM_STRIX_LOAD_CLONE` | `0` (`1` in profiles) | Clones small CPU tensors during load and filters MTP shards to prevent GTT spikes on `sshfs` loads |
| `VLLM_STRIX_GLM53_REAP` | `1` | Enables ROCm/gfx1151 MLX-4bit loader & sparse MLA indexer adapter for `GlmMoeDsaForCausalLM` (GLM-5.3 REAP25) |
| `VLLM_STRIX_QWEN38` / `QSA_WMMA` | `1` | Enables Qwen3.8/Qwen4 QSA WMMA kernel, `ModelOptNvFp4FusedMoE -> strix::moe_nvfp4`, `UnquantizedFusedMoEMethod -> strix::moe_bf16`, DFlash2 aux states, INT8 `lm_head`, and ring capacity alignment |
| `VLLM_STRIX_MOE_BF16` / `MOE_BF16_PAD` | `1` / `1` | Routes unquantized BF16 MoE to native `v_dot2_f32_bf16` dedup + `moe_wmma BFMT=8` with `+128 B` `w13` row padding (**3.0–3.2×** vs Triton at `T=8`, **1.34×** at 4K prefill) |
| `VLLM_STRIX_QWEN4_AUX_MODE` | `norm_mean` | Qwen4 4-stream Hyper-Connection collapse mode for DFlash2 aux layers (`norm_mean` gives `MAL=5.0–5.8`, matching official SGLang GB300 acceptance) |
| `VLLM_STRIX_QWEN4_DENSE_W8` | `0` (`attn` in `serve_hermes.sh`) | `0` = bit-exact +128 B padded BF16 dense + `gemv_skinny` HC; `attn` = native `i8_to_bf16x2` INT8 on GDN/QSA + exact BF16 HC/DFlash2 (`28.2 ms/step`); `1` = INT8 on all large dense linears |
| `VLLM_STRIX_ERNIE55` | `1` | Enables lazy ROCm/gfx1151 adapter for `baidu/vLLM-ERNIE` (`ERNIE-5.5-Flash-Preview`) |
| `VLLM_STRIX_MOE_WMMA_CFG` | `-1` (auto) | Overrides WMMA grouped-GEMM MoE tile config (`1` = `BM=64` for MLX-4bit 192E, `3` = `BM=128` for MXFP4 512E) |
| `VLLM_STRIX_MOE_W4A4` / `MOE_W4A4_CACHE` | `0` / `0` | Opt-in Kirei-derived rotated `iu4` WMMA MXFP4 MoE prefill (`0` = exact BF16 WMMA, `gate_up` = W4A4 gate+up + BF16 down, `1` = full W4A4); set `CACHE=1` to pre-rotate weights in VRAM for **1.36–1.52×** prefill speedup on models with RAM headroom |
| `VLLM_STRIX_NEMOCHONK` / `_DENSE_W8` / `_DRAFT_LMHEAD` / `_SPARSE_MQA_HIP` / `_GATE_BF16` | `1` / `0` (`w8` in profile) / `w4` / `1` / `1` | Mistral 5 NemoChonk acceleration: non-gated MXFP4 clamped-ReLU² MoE, `strix::sparse_mqa_bf16` (**6.5×** prefill), online `W8` GDP/latent dense (`0` = 100% lossless), dedicated `W4` MTP draft `lm_head` (`0` target KLD), and native BF16 `GateLinear` (exact FP32 accum) |
| `VLLM_STRIX_GLIMMER_OPT` / `VLLM_STRIX_DENSE_WMMA` / `VLLM_STRIX_PREFILL_AR_PIPE` | `off` (`w8` in profile) / `1` / `1` | Muse-Glimmer-1.5 quantization (`lossless`, `w8`, `w4`, `q4km:<dir>`), single-pass `M=1..32` RDNA 3.5 WMMA W8/W4 kernels (`dense_wmma.hip`), and 4-chunk prefill GEMM + USB4 AR overlap |
| `VLLM_STRIX_GLM53` / `HY4FLASH` / `INKLING2` | `0` | Enables model-specific gfx1151 adapters |

---

## Credits & Attribution

This plugin incorporates ideas and/or code patterns from the following open-source projects (see [NOTICE](NOTICE)):

- **radiance / `libhalo`** (Deadcode and contributors, Apache-2.0): `gfx1151` FP8/WMMA kernel design and tuning methodology.
- **Strix Engine (`strix-halo-engine-lab`)** by **Kirei** ([hyukudan/strix-halo-engine-lab](https://github.com/hyukudan/strix-halo-engine-lab), Apache-2.0, commits `f621ac4` & `eb8dc7d`):
  - `tbstream` USB4 userspace wire contract (`usb4_host`), cable-first striping & proportional weights, consumer abort gating, and `thunderbolt*` netdev health diagnostics (`csrc/usb4/`, `vllm_strix/communicator.py`, `scripts/strix_doctor.sh`).
  - Rotated W4A4 (`iu4` WMMA + block-128 DPP Walsh-Hadamard transform) routed-MoE prefill algorithm (`dense-iu4a4-rot-v1`, per-projection BF16 down fallback `#1548`) and Apache-2.0 building blocks (`csrc/third_party/strix_engine/{hip_wave32_dpp.hpp,integer_math.hpp,a4_tiles.hpp}`, `csrc/kernels/moe_w4a4.hip`; see [`csrc/third_party/strix_engine/NOTICE`](csrc/third_party/strix_engine/NOTICE)).
- **ggml / `llama.cpp`** (ikawrakow and contributors, MIT): i-quant lookup grids (`csrc/kernels/iq_grids.h`).
- **AngelSpec / Tencent** (Apache-2.0 / MIT TorchSpec headers): DFly2 speculative decoding reference.
- **Baidu `vLLM-ERNIE`** (`baidu/vLLM-ERNIE`, Apache-2.0): upstream ERNIE-5.5-Flash model definitions bridged onto ROCm/`gfx1151` by `vllm_strix/ernie55.py`.
