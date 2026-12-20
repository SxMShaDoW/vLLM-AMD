<!-- SPDX-License-Identifier: Apache-2.0 -->
# AGENTS.md — AI Agent Guide for `vLLM-AMD` (`vllm-strix`)

This file gives AI coding and deployment agents (Antigravity, Claude Code, Codex, Cursor, Hermes, OpenCode, etc.) an unambiguous, step-by-step runbook for deploying, troubleshooting, or modifying **`charlie12345/vLLM-AMD`**.

---

## 1. Naming & Identity (Do Not Get Confused)

| Surface | Name |
|---|---|
| **GitHub Repository** | `https://github.com/charlie12345/vLLM-AMD` |
| **Specialized vLLM Fork** | `https://github.com/charlie12345/vllm` (branch `rocm-dfly2` — baked into GHCR image by default; adds ROCm Adaptive Verification for sparse/Triton MLA & indexer, DFly2 ROCm drafter, LingV3 DSpark/EAGLE3, and MLA+GQA KV page unification) |
| **Prebuilt Container Image (GHCR)** | `ghcr.io/charlie12345/vllm-amd:gfx1151` *(slim runtime, `charlie12345/vllm@rocm-dfly2` + `vllm-strix` plugin top layer)* |
| **Python Package / vLLM Plugin** | `vllm-strix` (module `vllm_strix`, C++/HIP extension `vllm_strix._C`) |
| **Target Silicon** | AMD `gfx1151` — **Strix Halo** (`Ryzen AI Max+ 395`, Radeon 8060S, up to 128 GiB) & **Gorgon Halo** (`Ryzen AI Max+ PRO 495`, Radeon 8065S, up to 192 GiB) |

---

## 2. How Splitting Works Across Two Machines (RAM vs. Disk)

Agents must keep **RAM splitting** and **Disk storage** separate when advising or configuring users:

1. **RAM Splitting is 100% Automatic (`TP=2`):**
   - Never convert, merge, or manually re-shard model weights for Tensor Parallelism.
   - Standard Hugging Face `.safetensors` checkpoints work as-is.
   - When launched with `--tensor-parallel-size 2 --nnodes 2`, both machines execute every layer in lockstep and each loads its own 50% slice into unified GPU RAM, syncing activations over 2 × USB4 cables (`4 × /dev/tbstream0..3`, ~17–22 µs all-reduce).
   - Node 0 (`ROLE=head`, `--node-rank 0`) serves the OpenAI API on `:8080`. Node 1 (`ROLE=worker`, `--node-rank 1 --headless`) runs headless.

2. **Disk Storage Supports 3 Layouts (Pick Whichever Fits Free SSD Space):**
   - **Layout A — Single Copy on 1 Machine (Default & Easiest):**
     - Download the full model into `${MODELS_DIR}/<ModelName>` on **Node 0 only** (or Node 1 only). Leave `${MODELS_DIR}/<ModelName>` empty or non-existent on the other node.
     - With `USB4_SYNC=1` (Docker default) or `scripts/strix_usb4_sync.py`, both nodes automatically exchange metadata (`config.json`, tokenizer, `*.safetensors.index.json`) over LAN port `MASTER_PORT+1` (`29501/tcp`), generate lightweight `.strix_remote.json` + header stubs for missing shards, and stream missing `.safetensors` directly over dual USB4 at **`2.2–2.6 GiB/s`** (`VLLM_STRIX_USB4_LOAD=1`, CPU-direct `Channel::host_send/recv`, zero GPU stalls).
   - **Layout B — Split Shards Across Both NVMe Drives (When 1 SSD Cannot Hold a 250–320 GiB Model):**
     - Put *any* subset of `.safetensors` files in `${MODELS_DIR}/<ModelName>` on Node 0 and the remaining `.safetensors` files in the **exact same path** `${MODELS_DIR}/<ModelName>` on Node 1 (50/50, 70/30, or any ratio).
     - Put the small config/tokenizer/index JSON files on at least one node.
     - On startup, `scripts/strix_usb4_sync.py` (automatic in Docker) detects which shards exist on each side, syncs all non-weight metadata, and creates remote pointers for whichever shards live on the peer. Neither node duplicates the other's shards on disk.
   - **Layout C — Full Copy on Both Machines:**
     - Identical checkpoint folder at the same path on both nodes. Zero USB4 shard streaming needed at load time.

> **Special Case (`DeepSeek-V4.1-Flash-1214` / `1017`):** Because DeepSeek-V4.1 has a large NVMe Engram table (`192 GiB` total, `96 GiB`/rank), use `tools/ds41_fetch_rank.py` (`--repo deepseek-ai/DeepSeek-V4.1-Flash-1214 --rank 0|1 --fetch-meta`), `tools/ds41_fetch_vision.py`, `tools/ds41_engram_extract.py --from-hf ... --verify`, and `tools/ds41_make_dspark.py` to stage each rank's exact files (see `README.md` §6). All other models use standard Layouts A, B, or C.

---

## 3. Hardware & Model Sizing Matrix

Use this table to verify whether a user's requested model fits BEFORE downloading:

| Profile (`PROFILE=`) | Model | Disk Size | Fits `1 × 128 GiB` | Fits `2 × 128 GiB` (Strix Halo) | Fits `2 × 192 GiB` (Gorgon Halo) |
|---|---|---:|:---:|:---:|:---:|
| `nemochonk` | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) *(MXFP4+MXFP8+W8, MTP k=3, 1M ctx)* | 59 GiB | **Yes (`ROLE=single`)** | **Yes** *(30 GiB/node, 16 GiB KV)* | **Yes** *(30 GiB/node, 140 GiB free, 2.85M KV tok)* |
| `glimmer15` | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) + [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) *(W8/Q4KM/BF16, DFlash-2, 1M ctx)* | 56 + 5.2 GiB | **Yes (`ROLE=single`)** | **Yes** *(16–31 GiB/node)* | **Yes** *(16–31 GiB/node, 140–155 GiB free)* |
| `qwen4` | `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` | 44 + 0.7 GiB | **Yes (`ROLE=single`)** | **Yes** *(16–32 GiB KV)* | **Yes** *(32 GiB KV, 109 GiB free/node)* |
| `qwen4bf16` | `Qwen/Qwen4-35B-A3B` (100% lossless BF16) + `RadixArk/Qwen4-35B-A3B-Dflash2` | 106 + 0.7 GiB | No *(>110 GiB w/ KV)* | **Yes** *(auto-trims KV to 8 GiB)* | **Yes** *(32 GiB KV, 71 GiB free/node)* |
| `ling31air` | `inclusionAI/LingSante-3.1-air-VL-MXFP4` (+ opt. `manateelazycat/LingSante-3.1-air-VL-MTP-Overlay`) | 64.8 (+ 1.6) GiB | **Yes (`ROLE=single`)** | **Yes** *(16–32 GiB KV)* | **Yes** *(32 GiB KV, 107 GiB free/node, 3.12M KV tok)* |
| `inkling2` | `thinkingmachines/Inkling-2-Mini` | 19 GiB | **Yes (`ROLE=single`)** | Yes | Yes |
| `ernie55` | `baidu/ERNIE-5.5-Flash-Preview` | 155 GiB | No | **Yes** *(auto-trims KV to 8 GiB)* | **Yes** *(16 GiB KV)* |
| `qwen38` | `Qwen/Qwen3.8-Flash-Next-FP8` | 173 GiB | No | **Yes** *(auto-trims KV to 8 GiB)* | **Yes** *(16 GiB KV)* |
| `glm53` | `RedHatAI/GLM-5.3-Flash-NVFP4` | 185 GiB | No | **Yes** *(auto-trims KV to 8 GiB)* | **Yes** *(16 GiB KV)* |
| `hy4` | `tencent/Hy4-flash-FP8` | 268 GiB | No | No *(>120 GiB/node)* | **Yes** |
| `glm53reap` | `pipenetwork/GLM-5.3-REAP25-MLX-4bit` + `RedHatAI/GLM-5.3-speculator.dspark` | 295 + 2.3 GiB | No | No *(~165 GiB/node)* | **Yes** *(7.3 GiB KV)* |
| `ling31` | `LingSante-3.1-flash-MXFP4` + `LingSante-3.1-flash-MXFP4-DSpark` | 293 + 13 GiB | No | No *(~165 GiB/node)* | **Yes** *(8 GiB KV)* |
| `ds41` | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) *(official MXFP4+MXFP8 + NVMe Engram)* | ~292 GiB weights + 192 GiB Engram *(232 r0 / 255 r1 GiB disk)* | No | No *(136–156 GiB/node RAM)* | **Yes** *(262K ctx, 790K KV tok)* |
| `kimi31reap` | `pipenetwork/Kimi-K3.1-Pro-REAP80-code-MLX-mxfp4-q6` + `Inferact/Kimi-K3.1-Pro-DSpark` | 330 + 4.7 GiB | No | No *(~178 GiB/node)* | **Yes** *(5 GiB KV)* |

---

## 4. Ordered Deployment Runbook (Docker / Podman — Preferred Path)

Follow these steps in order on **BOTH** Node 0 (Head) and Node 1 (Worker):

### Step 1 — Preflight & Unified Memory Check
Run on both machines:
```bash
git clone https://github.com/charlie12345/vLLM-AMD.git vllm-strix
cd vllm-strix
./scripts/strix_doctor.sh --peer <PEER_LAN_IP>
```
Check the doctor output for **TTM GPU memory limit**:
- Stock Linux caps GPU-accessible unified memory at 50% of RAM (64 GiB on 128 GiB / 96 GiB on 192 GiB).
- If capped, add to `/etc/default/grub` (`GRUB_CMDLINE_LINUX`), regenerate GRUB (`update-grub` on Ubuntu/Debian or `grub2-mkconfig -o /boot/grub2/grub.cfg` on Fedora), and reboot:
  - **192 GiB Gorgon Halo:** `iommu=pt ttm.pages_limit=46137344 ttm.page_pool_size=46137344`
  - **128 GiB Strix Halo:** `iommu=pt ttm.pages_limit=29360128 ttm.page_pool_size=29360128`

### Step 2 — Enable USB4 Streams & Firewall Rules (Dual-Node `TP=2` Only)
Requires **Linux 7.2+** (`CONFIG_USB4_STREAM=m`, `CONFIG_USB4_CONFIGFS=y`) and 1 or 2 USB4/Thunderbolt 4 cables directly linking both boxes (cable order does not matter):
```bash
sudo ./scripts/usb4_setup.sh --user "$USER" --install-service
```
This script:
- Loads `thunderbolt_stream` and creates `/dev/tbstream0..3` (or `0..1` for 1 cable).
- Installs persistent udev (`MODE="0666"`) and systemd unit across reboots/kernel upgrades.
- Auto-detects `firewalld` / `ufw` / `nftables` / `iptables` and opens `29500-29501/tcp` (Gloo rendezvous + zero-SSH sync). Pass `--no-firewall` to skip.

### Step 3 — Place or Split the Model Files
- **Single copy (easiest):** Run on ONE node:
  ```bash
  docker compose run --rm --entrypoint hf vllm-dual download <HF_ORG/MODEL> --local-dir /models/<ModelDir>
  ```
- **Split across two drives:** Download or place half of the `*.safetensors` files in `${MODELS_DIR}/<ModelDir>` on Node 0 and the other half in `${MODELS_DIR}/<ModelDir>` on Node 1 (see `README.md` "How Model Splitting Works" for exact `hf download --include` / `mv` commands).

### Step 4 — Configure `.env` & Pull Container Image
On **BOTH** machines:
```bash
cp .env.example .env
# Edit .env: set MODELS_DIR, MASTER_ADDR (Node 0's LAN IP), PROFILE, MODEL_PATH (and DRAFT_MODEL_PATH if using glm53reap)
docker compose pull
```
- **Rootless Podman (Fedora / Bazzite / RHEL):** Replace `group_add: [video, render]` with `group_add: [keep-groups]` in `docker-compose.yml` (or pass `--security-opt label=disable --group-add=keep-groups` to `podman run`). `security_opt: [label=disable]` is already set for SELinux.

### Step 5 — Launch Both Nodes
- **Node 0 (API Server on `:8080`):**
  ```bash
  ROLE=head docker compose up
  ```
- **Node 1 (Headless Peer):**
  ```bash
  ROLE=worker docker compose up
  ```
- Single USB4 cable (`TP=2`): add `--profile 1cable up vllm-dual-1cable`.
- Single machine (`TP=1`): `docker compose --profile single up vllm-single`.

### Step 6 — Verify Live Inference (Run on Node 0)
```bash
curl -sS http://127.0.0.1:8080/v1/models
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"<SERVED_NAME>","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":16}'
```

---

## 5. Repository Architecture Map (For Coding Agents)

| Path | Responsibility |
|---|---|
| `Dockerfile` | 4-stage slim image (`runtime-base` -> `builder` -> `strix-builder` -> `runtime`), ROCm 10.x (`whl-next`), builds `charlie12345/vllm@rocm-dfly2`, strips `_rocm_sdk_devel`, adds `amdsmi.pth` & `render` group |
| `docker-compose.yml` | Profiles: `vllm-dual` (2 cables), `vllm-dual-1cable` (1 cable), `vllm-single` (TP=1) |
| `docker/entrypoint.py` | Auto-detects `/dev/tbstream*`, `GLOO_SOCKET_IFNAME`, `KV_CACHE_GB=auto`, `tokenizer-compat/`, runs `strix_usb4_sync.py`, launches `vllm serve` |
| `scripts/usb4_setup.sh` | Mainline Linux 7.2+ `thunderbolt_stream` setup + udev + systemd + firewall auto-config |
| `scripts/strix_doctor.sh` | Host/cluster preflight validator (kernel, TTM, `/dev/kfd`, `/dev/tbstream*`, Docker/Podman, LAN) |
| `scripts/strix_usb4_sync.py` | Zero-SSH TCP metadata sync (incl. subdirs like `tokenizer-compat/`) + `.strix_remote.json` shard staging (works for single-copy & split-NVMe) |
| `scripts/strix_mem_guard.py` | Standalone CMA-aware memory & PSI watchdog (100 ms poll, kills runaway `vllm` before desktop freeze) |
| `scripts/usb4_link_model.py` | Alternative one-shot SSH shard staging helper |
| `CMakeLists.txt` | Builds `vllm_strix/_C*.so` for `gfx1151` (`NO_EXTRAS` disables GCC LTO for clean Clang-HIP linking) |
| `csrc/usb4/` | `tbstream_set.cpp`, `channel.hip`: HIP-graph-capturable `all_reduce` / `allreduce_add_rmsnorm` + CPU-direct `host_send`/`host_recv` |
| `csrc/kernels/` | Native RDNA 3.5 (`gfx1151`, wave32) HIP & WMMA kernels (`moe_bf16.hip`, `nvfp4.hip`, `mxfp4.hip`, `w8.hip`, `w4.hip`, `w3.hip`, `iq.hip`, `gemv_skinny.hip`, `moe_wmma.hip`, `qsa_gqa.hip`, `sparse_mla.hip`, `indexer.hip`, `mhc.hip`) |
| `vllm_strix/__init__.py` | `vllm.general_plugins` entry point, host-direct USB4 shard streaming (`POSIX_FADV_DONTNEED`), plugin registrations |
| `vllm_strix/platform.py` | `vllm.platform_plugins` (`StrixRocmPlatform`) |
| `vllm_strix/qwen38.py` | Qwen3.8 + Qwen4-35B-A3B (BF16 & NVFP4) adapter: `strix::moe_bf16`, `strix::moe_nvfp4`, DFlash2 `norm_mean` 4-stream HC aux collapse, `DENSE_W8` modes, `qsa_gqa` WMMA, and `chat_template` effort alias normalization |
| `vllm_strix/kimi_k31.py` | Kimi-K3.1-Pro REAP80-q6 adapter (`MXFP4` 128-pair dedup + MLX 6-bit affine + DSpark) |
| `vllm_strix/glm53_reap.py` | GLM-5.3 REAP25 MLX-4bit adapter + runtime Adaptive Verification patch |
| `vllm_strix/mem_guard.py` | In-process CMA-aware (`MemAvailable - CmaFree`) memory/PSI watchdog |
| `vllm_strix/quant/` | Quantization method registrations (`w4.py`, `w3.py`, `w8.py`, `mlx4.py`, `mxfp4.py`, `nvfp4.py`, `iq.py`, `humming.py`) |

---

## 6. Hard Guardrails & Common Failure Modes

- **Never modify upstream vLLM core files** — all hooks must live inside the `vllm_strix` plugin.
- **Never copy compiled `vllm_strix/_C*.so` binaries across different hosts** when installing natively — compile natively on each machine (`cmake --build build --target _C`) or use the Docker image.
- **Always update both nodes together** (`docker compose pull && docker compose up -d`) so Gloo/USB4 protocol versions match.
- **Never manually `close()` `/dev/tbstream*` mid-error** — the AMD v1 USB4 NHI lifecycle requires open-once + quiesce/goodbye barrier on clean shutdown.
- **Crossed USB4 cables are fine** — `Channel.pair()` exchanges hellos and auto-remaps streams.
- **ROCm 10.3 build specifics** (if rebuilding `Dockerfile`):
  - Run `rocm-sdk init` after installing `rocm-sdk-devel`.
  - Pass `-DCMAKE_HIP_COMPILER=/opt/rocm-devel/lib/llvm/bin/clang++` and `-isystem/opt/rocm-devel/include/hipccl` (`libhipcxx`).
  - Keep `amdsmi.pth` (`/opt/rocm-core/share/amd_smi`) in site-packages so `RocmPlatform.get_device_name()` succeeds.
  - Keep `NO_EXTRAS` on `pybind11_add_module` in `CMakeLists.txt` so GCC `-flto` doesn't break linking against AMD `clang++`.
- **Podman build on tight `/` disk:** Set `TMPDIR=/tmp` if `/var/tmp` is small and `/tmp` is tmpfs.
- **Linux 7.2+ KHO/CMA desktop freeze guard:** On Linux 7.2+, `kho=on` can reserve multi-GiB CMA regions counted inside `/proc/meminfo`'s `MemAvailable` that TTM/GPU pages cannot use. Add `kho=off` to `GRUB_CMDLINE_LINUX` and run `scripts/strix_mem_guard.py` (or in-process `vllm_strix/mem_guard.py`) so low-headroom 330 GiB loads fail fast instead of freezing the desktop.
- **Port checklist:** `8080/tcp` (OpenAI API on Node 0), `29500/tcp` (Gloo rendezvous), `29501/tcp` (`strix_usb4_sync.py` metadata sync).
