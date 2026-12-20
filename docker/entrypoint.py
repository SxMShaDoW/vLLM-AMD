#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Container & CLI entrypoint for vllm-strix (single-node TP=1 or dual-USB4 TP=2).

Environment variables:
  ROLE           : head | worker | single (default: single)
  PROFILE        : nemochonk | glimmer15 | qwen4bf16 | qwen4 | kimi31reap | glm53reap | ling31 | ling31air | qwen38 | ernie55 | glm53 | hy4 | ds41 | inkling2 | custom
  MODEL_PATH     : Path inside container (e.g. /models/GLM-5.3-REAP25-MLX-4bit)
  DRAFT_MODEL_PATH : Optional draft/speculator path (e.g. /models/GLM-5.3-DSpark)
  SERVED_NAME    : Optional override for --served-model-name
  MASTER_ADDR    : Rank 0 LAN IP (required for ROLE=head|worker)
  MASTER_PORT    : Gloo rendezvous port (default: 29500; sync uses MASTER_PORT+1)
  HOST_IP        : This node's LAN IP (defaults to MASTER_ADDR on head, auto-detected on worker)
  LAN_NIC        : Optional GLOO_SOCKET_IFNAME (auto-detected from route to MASTER_ADDR if unset)
  PORT           : API server port on head/single (default: 8080)
  API_HOST       : API server bind host on head/single (default: 0.0.0.0)
  KV_CACHE_GB    : KV cache size in GiB, or 'auto' (default: auto-trims >=16 GiB profiles to 8 GiB on 128 GiB Strix Halo)
  USB4_SYNC      : 1 (default) to auto-sync metadata & stage USB4 shard loading before launch
  EXTRA_ARGS     : Additional raw `vllm serve` CLI flags
"""

from __future__ import annotations

import glob
import os
import shlex
import socket
import subprocess
import sys

# Pre-tuned gfx1151 profiles matching README.md & scripts/serve_hermes.sh
PROFILES: dict[str, dict] = {
    "nemochonk": {
        "name": "nemochonk-nano-95b-strix",
        "env": {
            "VLLM_STRIX_LOAD_CLONE": "0",
            "VLLM_STRIX_LMHEAD_W8": "1",
            "VLLM_STRIX_W8_PAD": "1",
            "VLLM_STRIX_NEMOCHONK": "1",
            "VLLM_STRIX_NEMOCHONK_DRAFT_LMHEAD": "w4",
            "VLLM_STRIX_NEMOCHONK_LOCAL_ARGMAX": "1",
            "VLLM_STRIX_NEMOCHONK_SPARSE_MQA_HIP": "1",
            "VLLM_STRIX_NEMOCHONK_DENSE_W8": "w8",
            "VLLM_STRIX_NEMOCHONK_GATE_BF16": "1",
            "VLLM_STRIX_USB4_FUSED_MAX": "32768",
            "VLLM_STRIX_MX_MAX_T": "8",
            "VLLM_STRIX_PREFILL_AR_PIPE": "1",
            "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "256",
        },
        "args": [
            "--config-format", "mistral",
            "--tokenizer-mode", "mistral",
            "--load-format", "mistral",
            "--dtype", "bfloat16",
            "--max-model-len", "1048576",
            "--max-num-seqs", "4",
            "--max-num-batched-tokens", "8192",
            "--kv-cache-memory-bytes", "17179869184",
            "--limit-mm-per-prompt", '{"image":16}',
            "--mm-encoder-attn-backend", "TRITON_ATTN",
            "--safetensors-load-strategy", "lazy",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "mistral",
            "--reasoning-parser", "mistral",
            "--compilation-config", '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}',
            "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}',
        ],
    },
    "glimmer15": {
        "name": "muse-glimmer-1.5-30b-strix",
        "env": {
            "VLLM_STRIX_LOAD_CLONE": "0",
            "VLLM_STRIX_GLIMMER_OPT": "w8",
            "VLLM_STRIX_PREFILL_AR_PIPE": "1",
        },
        "args": [
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "bfloat16",
            "--max-model-len", "1048576",
            "--max-num-seqs", "16",
            "--max-num-batched-tokens", "8192",
            "--kv-cache-memory-bytes", "17179869184",
            "--limit-mm-per-prompt", '{"image":16,"video":2}',
            "--mm-encoder-attn-backend", "TRITON_ATTN",
            "--safetensors-load-strategy", "lazy",
            "--generation-config", "auto",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "muse_glimmer",
            "--reasoning-parser", "muse_glimmer",
        ],
        "spec_template": '{"method":"dflash","model":"{draft}","num_speculative_tokens":15,"enable_adaptive_verification":false}',
    },
    "qwen4bf16": {
        "name": "qwen4-35b-a3b-strix",
        "tokenizer_subdir": "tokenizer-compat",
        "env": {
            "VLLM_STRIX_LOAD_CLONE": "0",
            "VLLM_STRIX_MOE_BF16": "1",
            "VLLM_STRIX_MOE_BF16_PAD": "1",
            "VLLM_STRIX_LMHEAD_W8": "0",
            "VLLM_STRIX_QWEN4_AUX_MODE": "norm_mean",
            "VLLM_STRIX_QWEN4_DENSE_W8": "0",
        },
        "args": [
            "--trust-remote-code",
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "bfloat16",
            "--max-model-len", "262144",
            "--max-num-seqs", "4",
            "--max-num-batched-tokens", "4096",
            "--kv-cache-memory-bytes", "34359738368",
            "--limit-mm-per-prompt", '{"image":32,"video":0}',
            "--mm-encoder-tp-mode", "data",
            "--mm-encoder-attn-backend", "TRITON_ATTN",
            "--safetensors-load-strategy", "lazy",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder",
            "--reasoning-parser", "qwen3",
        ],
        "spec_template": '{"method":"dflash","model":"{draft}","num_speculative_tokens":7,"attention_backend":"TRITON_ATTN"}',
    },
    "qwen4": {
        "name": "qwen4-35b-a3b-strix",
        "tokenizer_subdir": "tokenizer-compat",
        "env": {
            "VLLM_STRIX_LOAD_CLONE": "0",
            "VLLM_STRIX_LMHEAD_W8": "1",
            "VLLM_STRIX_QWEN4_AUX_MODE": "norm_mean",
            "VLLM_STRIX_QWEN4_DENSE_W8": "attn",
        },
        "args": [
            "--trust-remote-code",
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "bfloat16",
            "--max-model-len", "262144",
            "--max-num-seqs", "4",
            "--max-num-batched-tokens", "4096",
            "--kv-cache-memory-bytes", "34359738368",
            "--limit-mm-per-prompt", '{"image":32,"video":0}',
            "--mm-encoder-tp-mode", "data",
            "--mm-encoder-attn-backend", "TRITON_ATTN",
            "--safetensors-load-strategy", "lazy",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder",
            "--reasoning-parser", "qwen3",
        ],
        "spec_template": '{"method":"dflash","model":"{draft}","num_speculative_tokens":7,"attention_backend":"TRITON_ATTN"}',
    },
    "kimi31reap": {
        "name": "kimi-k3.1-reap80-strix",
        "env": {
            "VLLM_STRIX_W8_PAD": "0",
            "VLLM_STRIX_LOAD_CLONE": "0",
            "VLLM_STRIX_DEFAULT_ATTN": "TRITON_ATTN",
            "STRIX_SEG_AUTOTUNE": "0",
            "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "256",
        },
        "args": [
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "bfloat16",
            "--max-model-len", "65536",
            "--max-num-seqs", "2",
            "--max-num-batched-tokens", "2048",
            "--kv-cache-memory-bytes", "5368709120",
            "--limit-mm-per-prompt", '{"image":0,"video":0}',
            "--attention-backend", "ROCM_AITER_MLA_SPARSE",
            "--safetensors-load-strategy", "lazy",
            "--trust-remote-code",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "kimi_k3",
            "--reasoning-parser", "kimi_k3",
        ],
        "spec_template": '{"method":"dspark","model":"{draft}","num_speculative_tokens":7,"enable_adaptive_verification":false,"attention_backend":"TRITON_ATTN"}',
    },
    "ling31air": {
        "name": "lingsante-3.1-air-vl-strix",
        "auto_mtp_k": 2,
        "env": {
            "VLLM_STRIX_LOAD_CLONE": "0",
            "VLLM_STRIX_LMHEAD_W8": "1",
            "VLLM_STRIX_W8_PAD": "1",
            "VLLM_STRIX_MOE_WMMA_CFG": "0",
        },
        "args": [
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "bfloat16",
            "--max-model-len", "131072",
            "--max-num-seqs", "4",
            "--max-num-batched-tokens", "8192",
            "--kv-cache-memory-bytes", "34359738368",
            "--limit-mm-per-prompt", '{"image":16,"video":0}',
            "--mm-encoder-tp-mode", "data",
            "--mm-encoder-attn-backend", "TRITON_ATTN",
            "--safetensors-load-strategy", "lazy",
            "--trust-remote-code",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "ling3",
            "--reasoning-parser", "ling3",
        ],
    },
    "ling31": {
        "name": "lingsante-3.1-flash-strix",
        "env": {
            "VLLM_STRIX_LMHEAD_W8": "1",
            "VLLM_STRIX_W8_PAD": "1",
            "VLLM_STRIX_MOE_WMMA_CFG": "0",
        },
        "args": [
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "bfloat16",
            "--max-model-len", "131072",
            "--max-num-seqs", "2",
            "--max-num-batched-tokens", "8192",
            "--kv-cache-memory-bytes", "8589934592",
            "--safetensors-load-strategy", "eager",
            "--trust-remote-code",
            "--default-chat-template-kwargs", '{"enable_thinking":false}',
            "--enable-auto-tool-choice",
            "--tool-call-parser", "ling3",
            "--reasoning-parser", "ling3",
        ],
        "spec_template": '{"method":"dspark","model":"{draft}","num_speculative_tokens":5,"enable_adaptive_verification":true}',
    },
    "glm53reap": {
        "name": "glm-5.3-reap25-strix",
        "env": {
            "VLLM_STRIX_MOE_WMMA_CFG": "1",
            "VLLM_STRIX_W4_DEDUP": "1",
            "VLLM_STRIX_MOE_GU_LPR": "16",
            "VLLM_STRIX_W4_PAD": "1",
            "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "256",
        },
        "args": [
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "bfloat16",
            "--max-model-len", "65536",
            "--max-num-seqs", "2",
            "--max-num-batched-tokens", "4096",
            "--kv-cache-memory-bytes", "7851737088",
            "--attention-backend", "ROCM_AITER_MLA_SPARSE",
            "--safetensors-load-strategy", "lazy",
            "--trust-remote-code",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "glm47",
            "--reasoning-parser", "glm47",
        ],
        "spec_template": '{"method":"dspark","model":"{draft}","num_speculative_tokens":8,"enable_adaptive_verification":true}',
    },
    "qwen38": {
        "name": "qwen3.8-flash-next-strix",
        "env": {"VLLM_STRIX_LMHEAD_W8": "1"},
        "args": [
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "bfloat16",
            "--max-model-len", "131072",
            "--max-num-seqs", "2",
            "--max-num-batched-tokens", "4096",
            "--kv-cache-memory-bytes", "17179869184",
            "--limit-mm-per-prompt", '{"image":32,"video":0}',
            "--mm-encoder-tp-mode", "data",
            "--mm-encoder-attn-backend", "TRITON_ATTN",
            "--safetensors-load-strategy", "eager",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder",
            "--reasoning-parser", "qwen3",
            "--speculative-config", '{"method":"mtp","num_speculative_tokens":5}',
        ],
    },
    "ernie55": {
        "name": "ernie-5.5-flash-strix",
        "env": {
            "VLLM_STRIX_LMHEAD_W8": "0",
            "VLLM_STRIX_W8_PAD": "1",
            "VLLM_STRIX_MOE_WMMA_CFG": "3",
            "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "256",
        },
        "args": [
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "auto",
            "--max-model-len", "131072",
            "--max-num-seqs", "2",
            "--max-num-batched-tokens", "4096",
            "--kv-cache-memory-bytes", "17179869184",
            "--safetensors-load-strategy", "eager",
            "--trust-remote-code",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "ernie5",
            "--reasoning-parser", "ernie5",
            "--speculative-config", '{"method":"dspark","num_speculative_tokens":7}',
        ],
    },
    "glm53": {
        "name": "glm-5.3-flash-strix",
        "env": {
            "VLLM_STRIX_GLM53": "1",
            "VLLM_STRIX_HY4FLASH": "1",
            "VLLM_STRIX_LMHEAD_W8": "0",
            "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "256",
        },
        "args": [
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "bfloat16",
            "--max-model-len", "131072",
            "--max-num-seqs", "2",
            "--max-num-batched-tokens", "2048",
            "--kv-cache-memory-bytes", "17179869184",
            "--limit-mm-per-prompt", '{"image":0,"video":0}',
            "--attention-backend", "ROCM_AITER_MLA_SPARSE",
            "--safetensors-load-strategy", "eager",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "glm47",
            "--reasoning-parser", "glm47",
            "--speculative-config", '{"method":"mtp","num_speculative_tokens":5}',
        ],
    },
    "hy4": {
        "name": "hy4-flash-strix",
        "env": {
            "VLLM_STRIX_HY4FLASH": "1",
            "VLLM_STRIX_LMHEAD_W8": "0",
            "VLLM_STRIX_W8_PAD": "1",
            "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "256",
        },
        "args": [
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "bfloat16",
            "--max-model-len", "65536",
            "--max-num-seqs", "2",
            "--max-num-batched-tokens", "1024",
            "--kv-cache-memory-bytes", "6442450944",
            "--limit-mm-per-prompt", '{"image":4,"video":0}',
            "--mm-encoder-attn-backend", "TRITON_ATTN",
            "--safetensors-load-strategy", "lazy",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "hy_v4",
            "--reasoning-parser", "hy_v4",
            "--speculative-config", '{"method":"dfly","num_speculative_tokens":5}',
        ],
    },
    "ds41": {
        "name": "deepseek-v4.1-flash-strix",
        "env": {
            "VLLM_STRIX_W8_PAD": "1",
            "VLLM_STRIX_DS41_REPLAY": "2",
            "VLLM_STRIX_DS41_ENGRAM_DEFER": "1",
            "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "256",
            "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True",
        },
        "args": [
            "--max-model-len", "262144",
            "--max-num-seqs", "2",
            "--max-num-batched-tokens", "4096",
            "--kv-cache-memory-bytes", "2147483648",
            "--limit-mm-per-prompt", '{"image":32}',
            "--mm-encoder-tp-mode", "data",
            "--mm-encoder-attn-backend", "TRITON_ATTN",
            "--safetensors-load-strategy", "eager",
            "--attention-config", '{"sparse_mla_shard_q_min_tokens":256}',
            "--enable-auto-tool-choice",
            "--tool-call-parser", "deepseek_v41",
            "--reasoning-parser", "deepseek_v41",
            "--override-generation-config", '{"temperature":0.6,"top_p":0.95}',
        ],
        "spec_template": '{"method":"dspark","model":"{draft}","num_speculative_tokens":4,"enable_adaptive_verification":true}',
    },
    "inkling2": {
        "name": "inkling-2-mini",
        "env": {"VLLM_STRIX_INKLING2": "1"},
        "args": [
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "bfloat16",
            "--max-model-len", "65536",
            "--max-num-seqs", "2",
            "--speculative-config", '{"method":"dspark","num_speculative_tokens":7}',
        ],
    },
    "custom": {"name": "", "env": {}, "args": []},
}


def _total_ram_gib() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return 0.0


def _apply_kv_cache_sizing(vllm_args: list[str], kv_env: str) -> None:
    """Honor explicit KV_CACHE_GB or auto-trim >=16 GiB defaults to 8 GiB on 128 GiB Strix Halo."""
    kv_env = kv_env.strip().lower()
    idx = vllm_args.index("--kv-cache-memory-bytes") if "--kv-cache-memory-bytes" in vllm_args else -1
    if kv_env and kv_env != "auto":
        nbytes = str(int(float(kv_env) * (1 << 30)))
        if idx >= 0 and idx + 1 < len(vllm_args):
            vllm_args[idx + 1] = nbytes
        else:
            vllm_args += ["--kv-cache-memory-bytes", nbytes]
        print(f"[strix-docker] KV cache set via KV_CACHE_GB={kv_env} ({nbytes} bytes)", flush=True)
        return
    ram_gib = _total_ram_gib()
    if 0 < ram_gib < 150.0 and idx >= 0 and idx + 1 < len(vllm_args):
        cur_bytes = int(vllm_args[idx + 1])
        if cur_bytes >= (16 << 30):
            trimmed = str(8 << 30)
            vllm_args[idx + 1] = trimmed
            print(
                f"[strix-docker] detected {ram_gib:.0f} GiB host RAM (<150 GiB): "
                f"auto-trimmed --kv-cache-memory-bytes from {cur_bytes >> 30} GiB -> 8 GiB (override with KV_CACHE_GB)",
                flush=True,
            )


def _detect_nic_and_ip(target_ip: str) -> tuple[str | None, str | None]:
    """Detect local LAN interface name and source IP used to reach target_ip."""
    try:
        out = subprocess.check_output(
            ["ip", "-o", "route", "get", target_ip], text=True, stderr=subprocess.DEVNULL
        )
        parts = out.split()
        nic = parts[parts.index("dev") + 1] if "dev" in parts else None
        src = parts[parts.index("src") + 1] if "src" in parts else None
        return nic, src
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect((target_ip, 9))
        src = s.getsockname()[0]
        s.close()
        return None, src
    except Exception:
        return None, None


def main() -> int:
    # Allow passing raw commands (e.g. `bash` or `python3 ...`) to override the entrypoint
    if len(sys.argv) > 1 and sys.argv[1] not in ("serve",):
        os.execvp(sys.argv[1], sys.argv[1:])

    role = os.environ.get("ROLE", "single").strip().lower()
    if role not in ("head", "worker", "single"):
        print(f"ERROR: ROLE must be head, worker, or single (got {role!r})", file=sys.stderr)
        return 2

    profile_name = os.environ.get("PROFILE", "custom").strip().lower()
    if profile_name not in PROFILES:
        print(f"ERROR: Unknown PROFILE={profile_name!r}. Valid: {', '.join(sorted(PROFILES))}", file=sys.stderr)
        return 2
    prof = PROFILES[profile_name]

    model_path = os.environ.get("MODEL_PATH", "").strip()
    if not model_path:
        print("ERROR: MODEL_PATH is required (e.g. /models/GLM-5.3-REAP25-MLX-4bit)", file=sys.stderr)
        return 2
    draft_path = os.environ.get("DRAFT_MODEL_PATH", "").strip()

    # Base gfx1151 environment defaults (never clobber explicit user overrides)
    defaults = {
        "VLLM_ROCM_USE_AITER": "0",
        "VLLM_NO_USAGE_STATS": "1",
        "PYTORCH_ROCM_ARCH": "gfx1151",
        "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True",
        "VLLM_STRIX_QUANT": "1",
        "VLLM_STRIX_PLATFORM": "1",
        "VLLM_STRIX_AR_RMS": "1",
        "VLLM_STRIX_USB4_LOAD": "1",
        "VLLM_STRIX_LOAD_CLONE": "1",
        "VLLM_TUNED_CONFIG_FOLDER": "/opt/vllm-strix/vllm_strix/configs",
    }
    defaults.update(prof["env"])
    for k, v in defaults.items():
        os.environ.setdefault(k, v)

    vllm_args = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model_path,
    ]
    served_name = os.environ.get("SERVED_NAME", "").strip() or prof["name"]
    if served_name:
        vllm_args += ["--served-model-name", served_name]

    vllm_args += list(prof["args"])
    _apply_kv_cache_sizing(vllm_args, os.environ.get("KV_CACHE_GB", "auto"))
    if draft_path and prof.get("spec_template"):
        vllm_args += ["--speculative-config", prof["spec_template"].replace("{draft}", draft_path)]

    if role == "single":
        os.environ.setdefault("VLLM_STRIX_USB4", "0")
        vllm_args += [
            "--host", os.environ.get("API_HOST", "0.0.0.0"),
            "--port", os.environ.get("PORT", "8080"),
        ]
    else:
        master_addr = os.environ.get("MASTER_ADDR", "").strip()
        if not master_addr:
            print("ERROR: MASTER_ADDR is required for ROLE=head|worker", file=sys.stderr)
            return 2
        master_port = int(os.environ.get("MASTER_PORT", "29500"))
        node_rank = 0 if role == "head" else 1

        # Auto-detect connected /dev/tbstream* devices if VLLM_STRIX_USB4_DEVICES is unset
        if not os.environ.get("VLLM_STRIX_USB4_DEVICES"):
            devs = sorted(glob.glob("/dev/tbstream[0-9]*"), key=lambda p: int(p.rsplit("tbstream", 1)[1]))
            if not devs:
                print(
                    "ERROR: No /dev/tbstream* devices found inside container.\n"
                    "Run `sudo ./scripts/usb4_setup.sh` on both hosts and pass /dev/tbstream0..3 to Docker.",
                    file=sys.stderr,
                )
                return 1
            os.environ["VLLM_STRIX_USB4_DEVICES"] = ",".join(devs)
            print(f"[strix-docker] detected USB4 streams: {os.environ['VLLM_STRIX_USB4_DEVICES']}", flush=True)

        os.environ.setdefault("VLLM_STRIX_USB4", "1")
        nic, src_ip = _detect_nic_and_ip(master_addr)
        host_ip = os.environ.get("HOST_IP", "").strip() or (master_addr if node_rank == 0 else (src_ip or ""))
        lan_nic = os.environ.get("LAN_NIC", "").strip() or os.environ.get("GLOO_SOCKET_IFNAME", "").strip() or (nic or "")
        if host_ip:
            os.environ["VLLM_HOST_IP"] = host_ip
        if lan_nic:
            os.environ["GLOO_SOCKET_IFNAME"] = lan_nic
        print(
            f"[strix-docker] role={role} rank={node_rank} master={master_addr}:{master_port} "
            f"host_ip={host_ip or '<auto>'} nic={lan_nic or '<auto>'}",
            flush=True,
        )

        # Zero-SSH automatic metadata sync & USB4 shard staging before vLLM launches
        if os.environ.get("USB4_SYNC", "1") != "0" and os.path.isabs(model_path):
            sync_cmd = [
                sys.executable, "/opt/vllm-strix/scripts/strix_usb4_sync.py",
                "--node-rank", str(node_rank),
                "--master-addr", master_addr,
                "--sync-port", str(master_port + 1),
                "--dir", model_path,
            ]
            if draft_path and os.path.isabs(draft_path):
                sync_cmd += ["--dir", draft_path]
            subprocess.run(sync_cmd, check=True)

    # Optional built-in MTP auto-enable (e.g. ling31air with manateelazycat/LingSante-3.1-air-VL-MTP-Overlay)
    extra = os.environ.get("EXTRA_ARGS", "").strip()
    if prof.get("auto_mtp_k") and "--speculative-config" not in vllm_args and "--speculative-config" not in extra:
        cfg_path = os.path.join(model_path, "config.json")
        try:
            if os.path.isfile(cfg_path):
                with open(cfg_path) as f:
                    cfg = json.load(f)
                n_mtp = cfg.get("num_nextn_predict_layers") or (cfg.get("text_config") or {}).get("num_nextn_predict_layers") or 0
                if int(n_mtp) >= 1:
                    vllm_args += [
                        "--speculative-config",
                        f'{{"method":"mtp","num_speculative_tokens":{int(prof["auto_mtp_k"])}}}',
                    ]
        except Exception:
            pass

        vllm_args += [
            "--distributed-executor-backend", "mp",
            "--nnodes", "2",
            "--tensor-parallel-size", "2",
            "--master-addr", master_addr,
            "--master-port", str(master_port),
            "--node-rank", str(node_rank),
            "--distributed-timeout-seconds", "7200",
            "--cpu-distributed-timeout-seconds", "7200",
            "--kernel-config", '{"enable_rocm_segmented_attn_autotune":true}',
        ]
        if node_rank == 0:
            vllm_args += [
                "--host", os.environ.get("API_HOST", "0.0.0.0"),
                "--port", os.environ.get("PORT", "8080"),
            ]
        else:
            vllm_args += ["--headless"]

    extra = os.environ.get("EXTRA_ARGS", "").strip()
    tok_sub = prof.get("tokenizer_subdir")
    if tok_sub and "--tokenizer" not in extra:
        tok_path = os.path.join(model_path, tok_sub)
        if os.path.isdir(tok_path):
            vllm_args += ["--tokenizer", tok_path]
    if extra:
        vllm_args += shlex.split(extra)

    print("[strix-docker] exec:", " ".join(shlex.quote(a) for a in vllm_args), flush=True)
    os.execvp(vllm_args[0], vllm_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
