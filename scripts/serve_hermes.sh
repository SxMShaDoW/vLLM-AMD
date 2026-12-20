#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Serve real Qwen3-235B-A22B-Instruct-2507 on the Strix pair for Hermes / agents:
# OpenAI API on 127.0.0.1:8080 (the port hermes-model-tunnel forwards to amd-halo:18090), 262K context,
# prefix caching, Qwen3 tool calls, EAGLE3 k=1. Production Inkling must be down (held by the
# inkling-pair-abl 99-hold drop-in while this runs).
#   serve_hermes.sh up [w4|dwq|ds41|ds41-1214|hy4|glm53|glm53reap|qwen38|qwen4|qwen4bf16|qwen4abl|glimmer15|ernie55|ling31|ling31air|kimi31reap]
#   serve_hermes.sh down
set -uo pipefail
cd /home/caf/vllm-strix
AWQ=/home/caf/models/Qwen3-235B-A22B-Instruct-2507-AWQ
DWQ=/home/caf/models/Qwen3-235B-A22B-Instruct-2507-3bit-DWQ
EAGLE=/home/caf/models/Qwen3-235B-A22B-Instruct-2507-eagle3
DS41=/home/caf/models/DeepSeek-V4.1-Flash-1214-strix
DS41_DSPARK=/home/caf/models/DeepSeek-V4.1-Flash-1214-dspark
HY4=/home/caf/models/Hy4-flash-FP8
GLM53=/home/caf/models/GLM-5.3-Flash-NVFP4
GLM53REAP=/home/caf/models/GLM-5.3-REAP25-MLX-4bit
GLM53REAP_DSPARK=/home/caf/models/GLM-5.3-DSpark
QWEN38=/home/caf/models/Qwen3.8-Flash-Next-FP8
QWEN4=/home/caf/models/Qwen4-35B-A3B-NVFP4
QWEN4_BF16=/home/caf/models/Qwen4-35B-A3B
QWEN4_OBL=/home/caf/models/Qwen4-35B-A3B-OBLITERATED
QWEN4_DFLASH2=/home/caf/models/Qwen4-35B-A3B-Dflash2
ERNIE55=/home/caf/models/ERNIE-5.5-Flash-Preview
LING31=/home/caf/models/LingSante-3.1-flash-MXFP4
LING31AIR=/home/caf/models/LingSante-3.1-air-VL-MXFP4
LING31AIR_MTP=/home/caf/models/LingSante-3.1-air-VL-MXFP4-MTP
KIMI31REAP=/home/caf/models/Kimi-K3.1-Pro-REAP80-q6
KIMI31REAP_DSPARK=/home/caf/models/Kimi-K3.1-Pro-DSpark
GLIMMER15=/home/caf/models/Muse-Glimmer-1.5-30B
GLIMMER15_DFLASH2=/home/caf/models/Muse-Glimmer-1.5-30B-assistant
NEMOCHONK=/home/caf/models/NemoChonk-Nano-95B-A7B-Preview
NAME=qwen3-235b-a22b-strix
LOGDIR=/home/caf/vllm-strix/bench/serve
mkdir -p "$LOGDIR"
log() { echo "[$(date +%T)] $*" | tee -a "$LOGDIR/serve.log"; }

mount_ro() { mkdir -p "$1"; mountpoint -q "$1" || sshfs -o ro,reconnect,ServerAliveInterval=15 amd-halo:"$1" "$1"; }

case "${1:-}" in
  up)
    variant=${2:-w4}
    systemctl --user is-active -q inkling-pair-abl && { log "inkling-pair-abl is running; stop it first"; exit 1; }
    export PORT=8080 TAG=serve LOGDIR VLLM_STRIX_LOAD_CLONE=1
    if [ "$variant" = ds41 ] || [ "$variant" = ds41-1214 ]; then
      NAME=deepseek-v4.1-flash-strix
      export VPY=${DS41_VPY:-/home/caf/vllm-main-venv/bin/python}
      SPEC_K=${DS41_SPEC_K:-4}
      # decoder SWA bounded replay incl. attention side (layers 21-39 prefill only the last 128 tokens): ~1.8x prefill
      export VLLM_STRIX_DS41_REPLAY=${DS41_REPLAY:-2}
      # fused one-kernel all-reduce cutoff (bytes). 64 KB (spec verify rows on the fused path) measured equal to
      # 16 KB once both are warmed up (2026-11-27): keep the C++ default unless DS41_USB4_FUSED_MAX is set.
      [ -n "${DS41_USB4_FUSED_MAX:-}" ] && export VLLM_STRIX_USB4_FUSED_MAX=$DS41_USB4_FUSED_MAX
      # publish both Engram layers' row requests before layer 0, wait at each layer: overlaps cold-row NVMe reads
      # with compute (first-run DSpark step 97.8 -> 90.9 ms; identical output). DS41_ENGRAM_DEFER=0 disables.
      export VLLM_STRIX_DS41_ENGRAM_DEFER=${DS41_ENGRAM_DEFER:-1}
      # FP8 dense rows that are a multiple of 4 KiB (wo_b K=8192, wo_a K=4096) padded by 128 B at load: no DRAM/MALL
      # channel aliasing in the GEMV (160 -> 220 GB/s; DSpark step -6%). DS41_W8_PAD=0 disables.
      export VLLM_STRIX_W8_PAD=${DS41_W8_PAD:-1}
      # Bound prefill indexer logits buffer (reused across chunks in patches.py) and enable expandable
      # HIP allocator segments so long prompts (up to 256K) never fragment GTT on amd-halo.
      export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${DS41_INDEXER_LOGITS_MB:-256}
      export PYTORCH_HIP_ALLOC_CONF=${DS41_HIP_ALLOC_CONF:-expandable_segments:True}
      # Opt-in dense INT4: DS41_DENSE4=gptq -> calibrated target GPTQ (KLD 0.023, ~12% faster decode);
      # DS41_DENSE4=mtp -> DSpark drafter layers only (RTN, zero target KLD; keep off by default because
      # RTN on main_proj/layers.40..42 reduced code acceptance 2.96 -> 2.54 tok/step).
      if [ "${DS41_DENSE4:-}" = gptq ]; then
        export VLLM_STRIX_DS41_DENSE4=gptq:/home/caf/vllm-strix/bench/ds41/gptq
      elif [ -n "${DS41_DENSE4:-}" ] && [ "${DS41_DENSE4:-}" != 0 ]; then
        export VLLM_STRIX_DS41_DENSE4=$DS41_DENSE4
      fi
      MODEL=$DS41
      ARGS="--served-model-name $NAME --max-model-len ${DS41_MAXLEN:-262144} --max-num-seqs 2 --max-num-batched-tokens ${DS41_MNBT:-4096} \
--kv-cache-memory-bytes 2147483648 --limit-mm-per-prompt '{\"image\":${DS41_IMAGES:-32}}' --mm-encoder-tp-mode ${DS41_MM_TP:-data} --mm-encoder-attn-backend ${DS41_MM_ATTN:-TRITON_ATTN} --safetensors-load-strategy eager \
--attention-config '{\"sparse_mla_shard_q_min_tokens\":${DS41_SHARDQ_MIN:-256}}' \
--enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
--override-generation-config '{\"temperature\":0.6,\"top_p\":0.95}' --distributed-timeout-seconds 7200"
      # DS41_SPEC_K=0: no speculative decoding
      # DS41_PROF_DIR=dir: torch profiler (/start_profile, /stop_profile), GPU-only, no stacks. A full CPU+stack trace
      # of a 4K prefill OOM-killed rank 0 (2026-11-26); keep profiled runs short
      [ -n "${DS41_PROF_DIR:-}" ] && ARGS="$ARGS --profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$DS41_PROF_DIR\",\"torch_profiler_with_stack\":false,\"torch_profiler_activities\":[\"CUDA\"]}'"
      # DS41_EXTRA_ARGS: appended verbatim (e.g. --enforce-eager for in-process checks)
      [ -n "${DS41_EXTRA_ARGS:-}" ] && ARGS="$ARGS $DS41_EXTRA_ARGS"
      # DS41_SPEC_JSON='{...}': explicit speculative config (e.g. DFly2), overrides DS41_SPEC_K
      if [ -n "${DS41_SPEC_JSON:-}" ]; then ARGS="$ARGS --speculative-config '$DS41_SPEC_JSON'"; SPEC_K=0; fi
      [ "$SPEC_K" != 0 ] && ARGS="$ARGS --speculative-config '{\"method\":\"dspark\",\"model\":\"$DS41_DSPARK\",\"num_speculative_tokens\":$SPEC_K,\"enable_adaptive_verification\":${DS41_SPEC_ADAPTIVE:-true}}'"
    elif [ "$variant" = hy4 ]; then
      mount_ro "$HY4" || { log "sshfs mount (hy4) failed"; exit 1; }
      NAME=hy4-flash-strix
      export VPY=/home/caf/vllm-main-venv/bin/python
      export VLLM_STRIX_HY4FLASH=1
      export VLLM_STRIX_LMHEAD_W8=0
      export VLLM_STRIX_W8_PAD=${HY4_W8_PAD:-1}
      export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${HY4_INDEXER_LOGITS_MB:-256}
      export PYTORCH_HIP_ALLOC_CONF=${HY4_HIP_ALLOC_CONF:-expandable_segments:True}
      MODEL=$HY4
      ARGS="--served-model-name $NAME --dtype bfloat16 --kv-cache-dtype bfloat16 \
--max-model-len ${HY4_MAXLEN:-65536} --max-num-seqs ${HY4_MAXSEQS:-2} --max-num-batched-tokens ${HY4_MNBT:-1024} \
--kv-cache-memory-bytes ${HY4_KV_BYTES:-6442450944} \
--limit-mm-per-prompt '{\"image\":${HY4_IMAGES:-4},\"video\":0}' --mm-encoder-attn-backend ${HY4_MM_ATTN:-TRITON_ATTN} --safetensors-load-strategy ${HY4_LOAD_STRAT:-lazy} \
--enable-auto-tool-choice --tool-call-parser hy_v4 --reasoning-parser hy_v4 --distributed-timeout-seconds 7200"
      HY4_SPEC_K=${HY4_SPEC_K:-5}
      [ "$HY4_SPEC_K" != 0 ] && ARGS="$ARGS --speculative-config '{\"method\":\"dfly\",\"num_speculative_tokens\":$HY4_SPEC_K}'"
      [ -n "${HY4_EXTRA_ARGS:-}" ] && ARGS="$ARGS $HY4_EXTRA_ARGS"
    elif [ "$variant" = glm53 ]; then
      mount_ro "$GLM53" || { log "sshfs mount (glm53) failed"; exit 1; }
      NAME=glm-5.3-flash-strix
      export VPY=/home/caf/vllm-main-venv/bin/python
      export VLLM_STRIX_GLM53=1
      export VLLM_STRIX_HY4FLASH=1
      export VLLM_STRIX_LMHEAD_W8=${GLM53_LMHEAD_W8:-0}
      export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${GLM53_INDEXER_LOGITS_MB:-256}
      export PYTORCH_HIP_ALLOC_CONF=${GLM53_HIP_ALLOC_CONF:-expandable_segments:True}
      MODEL=$GLM53
      ARGS="--served-model-name $NAME --dtype bfloat16 --kv-cache-dtype bfloat16 \
--max-model-len ${GLM53_MAXLEN:-131072} --max-num-seqs ${GLM53_MAXSEQS:-2} --max-num-batched-tokens ${GLM53_MNBT:-2048} \
--kv-cache-memory-bytes ${GLM53_KV_BYTES:-17179869184} \
--limit-mm-per-prompt '{\"image\":${GLM53_IMAGES:-0},\"video\":0}' --mm-encoder-attn-backend ${GLM53_MM_ATTN:-TRITON_ATTN} \
--attention-backend ROCM_AITER_MLA_SPARSE --safetensors-load-strategy ${GLM53_LOAD_STRAT:-eager} \
--enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 --distributed-timeout-seconds 7200"
      GLM53_SPEC_K=${GLM53_SPEC_K:-5}
      [ "$GLM53_SPEC_K" != 0 ] && ARGS="$ARGS --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$GLM53_SPEC_K}'"
      [ -n "${GLM53_PROF_DIR:-}" ] && ARGS="$ARGS --profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$GLM53_PROF_DIR\",\"torch_profiler_with_stack\":false,\"torch_profiler_activities\":[\"CUDA\"]}'"
      [ -n "${GLM53_EXTRA_ARGS:-}" ] && ARGS="$ARGS $GLM53_EXTRA_ARGS"
    elif [ "$variant" = glm53reap ]; then
      NAME=glm-5.3-reap25-strix
      export VPY=/home/caf/vllm-main-venv/bin/python
      # cfg 1 (BM=64/BN=64/BK=64) is 4.8x faster than cfg 3 on MLX-4bit (bfmt=7) 192E/top-8 prefill.
      export VLLM_STRIX_MOE_WMMA_CFG=${GLM53REAP_MOE_CFG:-1}
      export VLLM_STRIX_W4_DEDUP=${GLM53REAP_W4_DEDUP:-1}
      export VLLM_STRIX_MOE_GU_LPR=${GLM53REAP_GU_LPR:-16}
      export VLLM_STRIX_W4_PAD=${GLM53REAP_W4_PAD:-1}
      export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${GLM53REAP_INDEXER_LOGITS_MB:-256}
      export PYTORCH_HIP_ALLOC_CONF=${GLM53REAP_HIP_ALLOC_CONF:-expandable_segments:True}
      MODEL=$GLM53REAP
      # Split-NVMe shards stream directly over dual USB4 (tbstream0..3); only start HTTP fallback if VLLM_STRIX_USB4_LOAD=0.
      if [ "${VLLM_STRIX_USB4_LOAD:-1}" = 0 ] && [ -f "$GLM53REAP/.strix_remote.json" ]; then
        systemctl --user stop strix-shard-http 2>/dev/null || true
        systemd-run --user --unit=strix-shard-http --collect \
          /usr/bin/python3 -m http.server 18999 --bind 192.168.68.68 -d /home/caf/models/GLM-5.3-REAP25-MLX-4bit-part2 >/dev/null
        ssh amd-halo 'systemctl --user stop strix-shard-http 2>/dev/null || true; systemd-run --user --unit=strix-shard-http --collect /usr/bin/python3 -m http.server 18999 --bind 192.168.68.67 -d /home/caf/models/GLM-5.3-REAP25-MLX-4bit-part1 >/dev/null'
      fi
      ARGS="--served-model-name $NAME --dtype bfloat16 --kv-cache-dtype ${GLM53REAP_KV_DTYPE:-bfloat16} \
--max-model-len ${GLM53REAP_MAXLEN:-65536} --max-num-seqs ${GLM53REAP_MAXSEQS:-2} --max-num-batched-tokens ${GLM53REAP_MNBT:-4096} \
--kv-cache-memory-bytes ${GLM53REAP_KV_BYTES:-7851737088} \
--attention-backend ROCM_AITER_MLA_SPARSE --safetensors-load-strategy ${GLM53REAP_LOAD_STRAT:-lazy} --trust-remote-code \
--enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 --distributed-timeout-seconds 7200"
      GLM53REAP_SPEC_K=${GLM53REAP_SPEC_K:-8}
      GLM53REAP_DSPARK_ADAPTIVE=${GLM53REAP_DSPARK_ADAPTIVE:-true}
      [ "$GLM53REAP_SPEC_K" != 0 ] && ARGS="$ARGS --speculative-config '{\"method\":\"dspark\",\"model\":\"$GLM53REAP_DSPARK\",\"num_speculative_tokens\":$GLM53REAP_SPEC_K,\"enable_adaptive_verification\":$GLM53REAP_DSPARK_ADAPTIVE}'"
      [ -n "${GLM53REAP_EXTRA_ARGS:-}" ] && ARGS="$ARGS $GLM53REAP_EXTRA_ARGS"
    elif [ "$variant" = qwen38 ]; then
      mount_ro "$QWEN38" || { log "sshfs mount (qwen38) failed"; exit 1; }
      NAME=qwen3.8-flash-next-strix
      export VPY=/home/caf/vllm-main-venv/bin/python
      export VLLM_STRIX_LMHEAD_W8=${QWEN38_LMHEAD_W8:-1}
      export PYTORCH_HIP_ALLOC_CONF=${QWEN38_HIP_ALLOC_CONF:-expandable_segments:True}
      MODEL=$QWEN38
      ARGS="--served-model-name $NAME --dtype bfloat16 --kv-cache-dtype bfloat16 \
--max-model-len ${QWEN38_MAXLEN:-131072} --max-num-seqs ${QWEN38_MAXSEQS:-2} --max-num-batched-tokens ${QWEN38_MNBT:-4096} \
--kv-cache-memory-bytes ${QWEN38_KV_BYTES:-17179869184} \
--limit-mm-per-prompt '{\"image\":${QWEN38_IMAGES:-32},\"video\":0}' --mm-encoder-tp-mode data --mm-encoder-attn-backend ${QWEN38_MM_ATTN:-TRITON_ATTN} \
--safetensors-load-strategy ${QWEN38_LOAD_STRAT:-eager} \
--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --distributed-timeout-seconds 7200"
      QWEN38_SPEC_K=${QWEN38_SPEC_K:-5}
      [ "$QWEN38_SPEC_K" != 0 ] && ARGS="$ARGS --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$QWEN38_SPEC_K}'"
      [ -n "${QWEN38_PROF_DIR:-}" ] && ARGS="$ARGS --profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$QWEN38_PROF_DIR\",\"torch_profiler_with_stack\":false,\"torch_profiler_activities\":[\"CUDA\"]}'"
      [ -n "${QWEN38_EXTRA_ARGS:-}" ] && ARGS="$ARGS $QWEN38_EXTRA_ARGS"
    elif [ "$variant" = qwen4 ]; then
      NAME=qwen4-35b-a3b-strix
      export VPY=/home/caf/vllm-main-venv/bin/python
      export VLLM_STRIX_USB4_LOAD=${QWEN4_USB4_LOAD:-1}
      export VLLM_STRIX_LOAD_CLONE=0
      export VLLM_STRIX_LMHEAD_W8=${QWEN4_LMHEAD_W8:-1}
      export VLLM_STRIX_QWEN4_AUX_MODE=${QWEN4_AUX_MODE:-norm_mean}
      # Default 'attn': INT8 (+128B pad, native i8_to_bf16x2) on GDN/QSA only, exact padded BF16 on HC/DFlash2/vision/KV
      # (28.2 ms/step, 181.7 tok/s math, 100.6 tok/s 1K coding). Set QWEN4_DENSE_W8=0 for 100% bit-exact BF16 dense.
      export VLLM_STRIX_QWEN4_DENSE_W8=${QWEN4_DENSE_W8:-attn}
      export PYTORCH_HIP_ALLOC_CONF=${QWEN4_HIP_ALLOC_CONF:-expandable_segments:True}
      MODEL=$QWEN4
      ARGS="--served-model-name $NAME --tokenizer $QWEN4/tokenizer-compat --trust-remote-code \
--dtype bfloat16 --kv-cache-dtype ${QWEN4_KV_DTYPE:-bfloat16} \
--max-model-len ${QWEN4_MAXLEN:-1048576} --max-num-seqs ${QWEN4_MAXSEQS:-8} --max-num-batched-tokens ${QWEN4_MNBT:-4096} \
--kv-cache-memory-bytes ${QWEN4_KV_BYTES:-34359738368} \
--limit-mm-per-prompt '{\"image\":${QWEN4_IMAGES:-32},\"video\":0}' --mm-encoder-tp-mode data --mm-encoder-attn-backend ${QWEN4_MM_ATTN:-TRITON_ATTN} \
--safetensors-load-strategy ${QWEN4_LOAD_STRAT:-lazy} \
--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --distributed-timeout-seconds 7200"
      QWEN4_SPEC=${QWEN4_SPEC:-dflash}
      QWEN4_SPEC_K=${QWEN4_SPEC_K:-7}
      if [ "$QWEN4_SPEC" = dflash ] && [ "$QWEN4_SPEC_K" != 0 ]; then
        ARGS="$ARGS --speculative-config '{\"method\":\"dflash\",\"model\":\"$QWEN4_DFLASH2\",\"num_speculative_tokens\":$QWEN4_SPEC_K,\"attention_backend\":\"TRITON_ATTN\"}'"
      elif [ "$QWEN4_SPEC" = mtp ] && [ "$QWEN4_SPEC_K" != 0 ]; then
        ARGS="$ARGS --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$QWEN4_SPEC_K}'"
      fi
      [ -n "${QWEN4_PROF_DIR:-}" ] && ARGS="$ARGS --profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$QWEN4_PROF_DIR\",\"torch_profiler_with_stack\":false,\"torch_profiler_activities\":[\"CUDA\"]}'"
      [ -n "${QWEN4_EXTRA_ARGS:-}" ] && ARGS="$ARGS $QWEN4_EXTRA_ARGS"
    elif [ "$variant" = qwen4bf16 ] || [ "$variant" = qwen4abl ]; then
      if [ "$variant" = qwen4abl ]; then
        NAME=${QWEN4ABL_NAME:-qwen4-35b-a3b-obliterated-strix}
        SERVED_NAMES="$NAME qwen4-35b-a3b-strix"
        MODEL=$QWEN4_OBL
      else
        NAME=${QWEN4BF16_NAME:-qwen4-35b-a3b-strix}
        SERVED_NAMES="$NAME"
        MODEL=$QWEN4_BF16
      fi
      export VPY=/home/caf/vllm-main-venv/bin/python
      export VLLM_STRIX_USB4_LOAD=${QWEN4BF16_USB4_LOAD:-1}
      export VLLM_STRIX_LOAD_CLONE=0
      export VLLM_STRIX_MOE_BF16=${QWEN4BF16_MOE:-1}
      export VLLM_STRIX_MOE_BF16_PAD=${QWEN4BF16_MOE_PAD:-1}
      export VLLM_STRIX_MOE_BF16_W2_PAD=${QWEN4BF16_W2_PAD:-0}
      export VLLM_STRIX_LMHEAD_W8=${QWEN4BF16_LMHEAD_W8:-0}
      export VLLM_STRIX_QWEN4_AUX_MODE=${QWEN4BF16_AUX_MODE:-norm_mean}
      # Default '0': 100% lossless bit-exact padded BF16 across all weights (MoE, GDN/QSA, HC, shared, PLE, lm_head, DFlash2, KV).
      export VLLM_STRIX_QWEN4_DENSE_W8=${QWEN4BF16_DENSE_W8:-0}
      export PYTORCH_HIP_ALLOC_CONF=${QWEN4BF16_HIP_ALLOC_CONF:-expandable_segments:True}
      ARGS="--served-model-name $SERVED_NAMES --tokenizer $MODEL/tokenizer-compat --trust-remote-code \
--dtype bfloat16 --kv-cache-dtype ${QWEN4BF16_KV_DTYPE:-bfloat16} \
--max-model-len ${QWEN4BF16_MAXLEN:-1048576} --max-num-seqs ${QWEN4BF16_MAXSEQS:-8} --max-num-batched-tokens ${QWEN4BF16_MNBT:-4096} \
--kv-cache-memory-bytes ${QWEN4BF16_KV_BYTES:-34359738368} \
--limit-mm-per-prompt '{\"image\":${QWEN4BF16_IMAGES:-32},\"video\":0}' --mm-encoder-tp-mode data --mm-encoder-attn-backend ${QWEN4BF16_MM_ATTN:-TRITON_ATTN} \
--safetensors-load-strategy ${QWEN4BF16_LOAD_STRAT:-lazy} \
--default-chat-template-kwargs '{\"reasoning_effort\":\"${QWEN4BF16_EFFORT:-off}\"}' \
--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --distributed-timeout-seconds 7200"
      QWEN4BF16_SPEC=${QWEN4BF16_SPEC:-dflash}
      QWEN4BF16_SPEC_K=${QWEN4BF16_SPEC_K:-7}
      if [ "$QWEN4BF16_SPEC" = dflash ] && [ "$QWEN4BF16_SPEC_K" != 0 ]; then
        ARGS="$ARGS --speculative-config '{\"method\":\"dflash\",\"model\":\"$QWEN4_DFLASH2\",\"num_speculative_tokens\":$QWEN4BF16_SPEC_K,\"attention_backend\":\"TRITON_ATTN\"}'"
      elif [ "$QWEN4BF16_SPEC" = mtp ] && [ "$QWEN4BF16_SPEC_K" != 0 ]; then
        ARGS="$ARGS --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$QWEN4BF16_SPEC_K}'"
      fi
      [ -n "${QWEN4BF16_PROF_DIR:-}" ] && ARGS="$ARGS --profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$QWEN4BF16_PROF_DIR\",\"torch_profiler_with_stack\":false,\"torch_profiler_activities\":[\"CUDA\"]}'"
      [ -n "${QWEN4BF16_EXTRA_ARGS:-}" ] && ARGS="$ARGS $QWEN4BF16_EXTRA_ARGS"
    elif [ "$variant" = ernie55 ]; then
      NAME=ernie-5.5-flash-strix
      export VPY=/home/caf/vllm-main-venv/bin/python
      # Lossless: keep native BF16 lm_head + MultiMax (ERNIE-5.5 uses only ~81 GiB weights/node).
      export VLLM_STRIX_LMHEAD_W8=${ERNIE55_LMHEAD_W8:-0}
      # 128 B row padding on K%4096==0 block-FP8 weights avoids MALL/DRAM aliasing (+30-48% GEMV).
      export VLLM_STRIX_W8_PAD=${ERNIE55_W8_PAD:-1}
      # BM=128 WMMA tile (cfg 3) measured 12% faster at 4K / 6% faster at 8K on ERNIE's 512E MXFP4 MoE.
      export VLLM_STRIX_MOE_WMMA_CFG=${ERNIE55_MOE_CFG:-3}
      export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${ERNIE55_INDEXER_LOGITS_MB:-256}
      export PYTORCH_HIP_ALLOC_CONF=${ERNIE55_HIP_ALLOC_CONF:-expandable_segments:True}
      MODEL=$ERNIE55
      # Split-NVMe shards stream directly over dual USB4 (tbstream0..3); only start HTTP fallback if VLLM_STRIX_USB4_LOAD=0.
      if [ "${VLLM_STRIX_USB4_LOAD:-1}" = 0 ] && [ -f "$ERNIE55/.strix_remote.json" ]; then
        systemctl --user stop strix-shard-http 2>/dev/null || true
        systemd-run --user --unit=strix-shard-http --collect \
          /usr/bin/python3 -m http.server 18999 --bind 192.168.68.68 -d /home/caf/models/ERNIE-5.5-Flash-Preview-part2 >/dev/null
        ssh amd-halo 'systemctl --user stop strix-shard-http 2>/dev/null || true; systemd-run --user --unit=strix-shard-http --collect /usr/bin/python3 -m http.server 18999 --bind 192.168.68.67 -d /home/caf/models/ERNIE-5.5-Flash-Preview-part1 >/dev/null'
      fi
      ARGS="--served-model-name $NAME --dtype bfloat16 --kv-cache-dtype ${ERNIE55_KV_DTYPE:-auto} \
--max-model-len ${ERNIE55_MAXLEN:-131072} --max-num-seqs ${ERNIE55_MAXSEQS:-2} --max-num-batched-tokens ${ERNIE55_MNBT:-4096} \
--kv-cache-memory-bytes ${ERNIE55_KV_BYTES:-17179869184} \
--safetensors-load-strategy ${ERNIE55_LOAD_STRAT:-eager} --trust-remote-code \
--enable-auto-tool-choice --tool-call-parser ernie5 --reasoning-parser ernie5 --distributed-timeout-seconds 7200"
      ERNIE55_SPEC_K=${ERNIE55_SPEC_K:-7}
      [ "$ERNIE55_SPEC_K" != 0 ] && ARGS="$ARGS --speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":$ERNIE55_SPEC_K}'"
      [ -n "${ERNIE55_EXTRA_ARGS:-}" ] && ARGS="$ARGS $ERNIE55_EXTRA_ARGS"
    elif [ "$variant" = ling31 ]; then
      NAME=lingsante-3.1-flash-strix
      export VPY=/home/caf/vllm-main-venv/bin/python
      export VLLM_STRIX_USB4_LOAD=${LING31_USB4_LOAD:-1}
      export VLLM_STRIX_LOAD_CLONE=0
      # Per-row INT8 lm_head halves head bandwidth across MTP/DSpark + target calls
      # and saves ~640 MiB/rank; set LING31_LMHEAD_W8=0 for native BF16 lm_head.
      export VLLM_STRIX_LMHEAD_W8=${LING31_LMHEAD_W8:-1}
      export VLLM_STRIX_W8_PAD=${LING31_W8_PAD:-1}
      export VLLM_STRIX_W4_PAD=${LING31_W4_PAD:-1}
      # BM=64 WMMA tile (cfg 0) is +8.6% faster at 4K / +31.7% at 2K than cfg 3 on LingSante's 512E/top-8.
      export VLLM_STRIX_MOE_WMMA_CFG=${LING31_MOE_CFG:-0}
      # Optional calibrated GPTQ INT4 on FP8 dense projections (LING31_DENSE4=gptq or custom path; 0 = lossless FP8).
      if [ "${LING31_DENSE4:-}" = gptq ]; then
        export VLLM_STRIX_DENSE4=gptq:/home/caf/vllm-strix/bench/ling31/gptq
      elif [ -n "${LING31_DENSE4:-}" ] && [ "${LING31_DENSE4:-}" != 0 ]; then
        export VLLM_STRIX_DENSE4=$LING31_DENSE4
      fi
      [ -n "${LING31_DENSE4_SKIP:-}" ] && export VLLM_STRIX_DENSE4_SKIP=$LING31_DENSE4_SKIP
      [ -n "${LING31_GPTQ_CALIB:-}" ] && export VLLM_STRIX_GPTQ_CALIB=$LING31_GPTQ_CALIB
      [ -n "${LING31_GPTQ_TOKENS:-}" ] && export VLLM_STRIX_GPTQ_TOKENS=$LING31_GPTQ_TOKENS
      [ -n "${LING31_GPTQ_LAYERS_PER_PASS:-}" ] && export VLLM_STRIX_GPTQ_LAYERS_PER_PASS=$LING31_GPTQ_LAYERS_PER_PASS
      [ -n "${LING31_GPTQ_MAX_LAYER:-}" ] && export VLLM_STRIX_GPTQ_MAX_LAYER=$LING31_GPTQ_MAX_LAYER
      [ "${LING31_DBO:-0}" = 1 ] && export VLLM_STRIX_TP_DBO=1
      # Optional asymmetric MoE row split (default symmetric 640/640 balances both 188 GiB nodes at ~16.5 GiB free).
      [ -n "${LING31_ROWS0:-}" ] && export VLLM_STRIX_DS41_ROWS0=$LING31_ROWS0
      [ -n "${LING31_EAGLE3_DUMP_DIR:-}" ] && export VLLM_STRIX_EAGLE3_DUMP_DIR=$LING31_EAGLE3_DUMP_DIR
      export PYTORCH_HIP_ALLOC_CONF=${LING31_HIP_ALLOC_CONF:-expandable_segments:True}
      MODEL=$LING31
      # Split-NVMe shards stream directly over dual USB4 (tbstream0..3); only start HTTP fallback if VLLM_STRIX_USB4_LOAD=0.
      if [ "${VLLM_STRIX_USB4_LOAD:-1}" = 0 ] && [ -f "$LING31/.strix_remote.json" ]; then
        systemctl --user stop strix-shard-http 2>/dev/null || true
        systemd-run --user --unit=strix-shard-http --collect \
          /usr/bin/python3 -m http.server 18999 --bind 192.168.68.68 -d /home/caf/models/LingSante-3.1-flash-MXFP4-part2 >/dev/null
        ssh amd-halo 'systemctl --user stop strix-shard-http 2>/dev/null || true; systemd-run --user --unit=strix-shard-http --collect /usr/bin/python3 -m http.server 18999 --bind 192.168.68.67 -d /home/caf/models/LingSante-3.1-flash-MXFP4-part1 >/dev/null'
      fi
      ARGS="--served-model-name $NAME --dtype bfloat16 --kv-cache-dtype ${LING31_KV_DTYPE:-bfloat16} \
--max-model-len ${LING31_MAXLEN:-131072} --max-num-seqs ${LING31_MAXSEQS:-2} --max-num-batched-tokens ${LING31_MNBT:-8192} \
--kv-cache-memory-bytes ${LING31_KV_BYTES:-8589934592} \
--safetensors-load-strategy ${LING31_LOAD_STRAT:-lazy} --trust-remote-code \
--default-chat-template-kwargs '{\"enable_thinking\":false}' \
--enable-auto-tool-choice --tool-call-parser ling3 --reasoning-parser ling3 --distributed-timeout-seconds 7200"
      [ "${LING31_DBO:-0}" = 1 ] && ARGS="$ARGS --enable-dbo"
      if [ -n "${LING31_DSPARK:-}" ] && [ "${LING31_DSPARK:-}" != 0 ]; then
        DSPARK_DIR=$LING31_DSPARK
        [ "$DSPARK_DIR" = 1 ] && DSPARK_DIR=/home/caf/models/LingSante-3.1-flash-MXFP4-DSpark
        LING31_SPEC_K=${LING31_SPEC_K:-5}
        DSPARK_ADAPTIVE=${LING31_DSPARK_ADAPTIVE:-true}
        ARGS="$ARGS --speculative-config '{\"method\":\"dspark\",\"model\":\"$DSPARK_DIR\",\"num_speculative_tokens\":$LING31_SPEC_K,\"enable_adaptive_verification\":$DSPARK_ADAPTIVE}'"
      elif [ -n "${LING31_EAGLE3:-}" ] && [ "${LING31_EAGLE3:-}" != 0 ]; then
        EAGLE3_DIR=$LING31_EAGLE3
        [ "$EAGLE3_DIR" = 1 ] && EAGLE3_DIR=/home/caf/models/LingSante-3.1-flash-EAGLE3
        LING31_SPEC_K=${LING31_SPEC_K:-5}
        ARGS="$ARGS --speculative-config '{\"method\":\"eagle3\",\"model\":\"$EAGLE3_DIR\",\"num_speculative_tokens\":$LING31_SPEC_K}'"
      else
        # MTP k=3 is the measured decode sweet spot on 512E/top-8 (pos[3-4] accept <7% while k=5 adds +32 ms/step).
        LING31_SPEC_K=${LING31_SPEC_K:-3}
        [ "$LING31_SPEC_K" != 0 ] && ARGS="$ARGS --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$LING31_SPEC_K}'"
      fi
      [ -n "${LING31_EXTRA_ARGS:-}" ] && ARGS="$ARGS $LING31_EXTRA_ARGS"
    elif [ "$variant" = ling31air ]; then
      NAME=${LING31AIR_NAME:-lingsante-3.1-air-vl-strix}
      export VPY=/home/caf/vllm-main-venv/bin/python
      export VLLM_STRIX_USB4_LOAD=${LING31AIR_USB4_LOAD:-1}
      export VLLM_STRIX_LOAD_CLONE=0
      export VLLM_STRIX_LMHEAD_W8=${LING31AIR_LMHEAD_W8:-1}
      export VLLM_STRIX_W8_PAD=${LING31AIR_W8_PAD:-1}
      export VLLM_STRIX_MOE_WMMA_CFG=${LING31AIR_MOE_CFG:-0}
      export PYTORCH_HIP_ALLOC_CONF=${LING31AIR_HIP_ALLOC_CONF:-expandable_segments:True}
      if [ -d "$LING31AIR_MTP" ]; then
        LING31AIR_SPEC_K=${LING31AIR_SPEC_K:-2}
      else
        LING31AIR_SPEC_K=${LING31AIR_SPEC_K:-0}
      fi
      if [ "$LING31AIR_SPEC_K" != 0 ] && [ -d "$LING31AIR_MTP" ]; then
        MODEL=$LING31AIR_MTP
      else
        MODEL=$LING31AIR
        LING31AIR_SPEC_K=0
      fi
      ARGS="--served-model-name $NAME --dtype bfloat16 --kv-cache-dtype ${LING31AIR_KV_DTYPE:-bfloat16} \
--max-model-len ${LING31AIR_MAXLEN:-131072} --max-num-seqs ${LING31AIR_MAXSEQS:-4} --max-num-batched-tokens ${LING31AIR_MNBT:-8192} \
--kv-cache-memory-bytes ${LING31AIR_KV_BYTES:-34359738368} \
--limit-mm-per-prompt '{\"image\":${LING31AIR_IMAGES:-16},\"video\":0}' --mm-encoder-tp-mode data --mm-encoder-attn-backend ${LING31AIR_MM_ATTN:-TRITON_ATTN} \
--safetensors-load-strategy ${LING31AIR_LOAD_STRAT:-lazy} --trust-remote-code \
--enable-auto-tool-choice --tool-call-parser ling3 --reasoning-parser ling3 --distributed-timeout-seconds 7200"
      [ "$LING31AIR_SPEC_K" != 0 ] && ARGS="$ARGS --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$LING31AIR_SPEC_K}'"
      [ -n "${LING31AIR_EXTRA_ARGS:-}" ] && ARGS="$ARGS $LING31AIR_EXTRA_ARGS"
    elif [ "$variant" = kimi31reap ]; then
      NAME=kimi-k3.1-reap80-strix
      export VPY=/home/caf/vllm-main-venv/bin/python
      export VLLM_STRIX_USB4_LOAD=${KIMI31REAP_USB4_LOAD:-1}
      export VLLM_STRIX_W8_PAD=0
      export VLLM_STRIX_LOAD_CLONE=0
      export VLLM_STRIX_DEFAULT_ATTN=TRITON_ATTN
      export STRIX_SEG_AUTOTUNE=0
      export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${KIMI31REAP_INDEXER_LOGITS_MB:-256}
      export PYTORCH_HIP_ALLOC_CONF=${KIMI31REAP_HIP_ALLOC_CONF:-expandable_segments:True}
      export R0_MEM_GUARD_MIN_GIB=${KIMI31REAP_R0_GUARD:-8.0}
      export R1_MEM_GUARD_MIN_GIB=${KIMI31REAP_R1_GUARD:-5.0}
      MODEL=$KIMI31REAP
      ARGS="--served-model-name $NAME --dtype bfloat16 --kv-cache-dtype ${KIMI31REAP_KV_DTYPE:-bfloat16} \
--max-model-len ${KIMI31REAP_MAXLEN:-65536} --max-num-seqs ${KIMI31REAP_MAXSEQS:-2} --max-num-batched-tokens ${KIMI31REAP_MNBT:-2048} \
--kv-cache-memory-bytes ${KIMI31REAP_KV_BYTES:-5368709120} \
--limit-mm-per-prompt '{\"image\":0,\"video\":0}' \
--attention-backend ROCM_AITER_MLA_SPARSE --safetensors-load-strategy ${KIMI31REAP_LOAD_STRAT:-lazy} --trust-remote-code \
--enable-auto-tool-choice --tool-call-parser kimi_k3 --reasoning-parser kimi_k3 --distributed-timeout-seconds 7200"
      KIMI31REAP_SPEC_K=${KIMI31REAP_SPEC_K:-7}
      KIMI31REAP_DSPARK_ADAPTIVE=${KIMI31REAP_DSPARK_ADAPTIVE:-false}
      [ "$KIMI31REAP_SPEC_K" != 0 ] && ARGS="$ARGS --speculative-config '{\"method\":\"dspark\",\"model\":\"$KIMI31REAP_DSPARK\",\"num_speculative_tokens\":$KIMI31REAP_SPEC_K,\"enable_adaptive_verification\":$KIMI31REAP_DSPARK_ADAPTIVE,\"attention_backend\":\"TRITON_ATTN\"}'"
      [ -n "${KIMI31REAP_EXTRA_ARGS:-}" ] && ARGS="$ARGS $KIMI31REAP_EXTRA_ARGS"
    elif [ "$variant" = glimmer15 ]; then
      NAME=${GLIMMER15_NAME:-muse-glimmer-1.5-30b-strix}
      export VPY=/home/caf/vllm-main-venv/bin/python
      export VLLM_STRIX_USB4_LOAD=${GLIMMER15_USB4_LOAD:-1}
      export VLLM_STRIX_LOAD_CLONE=0
      # GLIMMER15_OPT: w8 (default: near-lossless Q8 W8A16 WMMA, 0.0019 KLD), lossless (100% BF16 target + W8 draft),
      # q4km (calibrated GPTQ INT4 MLP + W8 attn/lm_head), gptq (full calibrated GPTQ INT4), w4 (RTN), or off.
      if [ "${GLIMMER15_OPT:-w8}" = gptq ]; then
        export VLLM_STRIX_GLIMMER_OPT=gptq:/home/caf/vllm-strix/bench/glimmer15/gptq
      elif [ "${GLIMMER15_OPT:-w8}" = q4km ]; then
        export VLLM_STRIX_GLIMMER_OPT=q4km:/home/caf/vllm-strix/bench/glimmer15/gptq
      else
        export VLLM_STRIX_GLIMMER_OPT=${GLIMMER15_OPT:-w8}
      fi
      [ -n "${GLIMMER15_DRAFT_OPT:-}" ] && export VLLM_STRIX_GLIMMER_DRAFT_OPT=$GLIMMER15_DRAFT_OPT
      [ -n "${GLIMMER15_LMHEAD_OPT:-}" ] && export VLLM_STRIX_GLIMMER_LMHEAD_OPT=$GLIMMER15_LMHEAD_OPT
      [ -n "${GLIMMER15_DRAFT_LMHEAD_OPT:-}" ] && export VLLM_STRIX_GLIMMER_DRAFT_LMHEAD_OPT=$GLIMMER15_DRAFT_LMHEAD_OPT
      [ -n "${GLIMMER15_GPTQ_CALIB:-}" ] && export VLLM_STRIX_GLIMMER_GPTQ_CALIB=$GLIMMER15_GPTQ_CALIB
      [ -n "${GLIMMER15_GPTQ_TOKENS:-}" ] && export VLLM_STRIX_GPTQ_TOKENS=$GLIMMER15_GPTQ_TOKENS
      [ -n "${GLIMMER15_GPTQ_LAYERS_PER_PASS:-}" ] && export VLLM_STRIX_GPTQ_LAYERS_PER_PASS=$GLIMMER15_GPTQ_LAYERS_PER_PASS
      export VLLM_STRIX_PREFILL_AR_PIPE=${GLIMMER15_PREFILL_PIPE:-1}
      export PYTORCH_HIP_ALLOC_CONF=${GLIMMER15_HIP_ALLOC_CONF:-expandable_segments:True}
      MODEL=$GLIMMER15
      ARGS="--served-model-name $NAME --dtype bfloat16 --kv-cache-dtype ${GLIMMER15_KV_DTYPE:-bfloat16} \
--max-model-len ${GLIMMER15_MAXLEN:-1048576} --max-num-seqs ${GLIMMER15_MAXSEQS:-16} --max-num-batched-tokens ${GLIMMER15_MNBT:-8192} \
--kv-cache-memory-bytes ${GLIMMER15_KV_BYTES:-17179869184} \
--limit-mm-per-prompt '{\"image\":${GLIMMER15_IMAGES:-16},\"video\":${GLIMMER15_VIDEOS:-2}}' --mm-encoder-attn-backend ${GLIMMER15_MM_ATTN:-TRITON_ATTN} \
--safetensors-load-strategy ${GLIMMER15_LOAD_STRAT:-lazy} --generation-config auto \
--enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --distributed-timeout-seconds 7200"
      GLIMMER15_SPEC_K=${GLIMMER15_SPEC_K:-15}
      GLIMMER15_SPEC_ADAPTIVE=${GLIMMER15_SPEC_ADAPTIVE:-false}
      if [ "$GLIMMER15_SPEC_K" != 0 ] && [ -d "$GLIMMER15_DFLASH2" ]; then
        ARGS="$ARGS --speculative-config '{\"method\":\"dflash\",\"model\":\"$GLIMMER15_DFLASH2\",\"num_speculative_tokens\":$GLIMMER15_SPEC_K,\"enable_adaptive_verification\":$GLIMMER15_SPEC_ADAPTIVE}'"
      fi
      [ -n "${GLIMMER15_PROF_DIR:-}" ] && ARGS="$ARGS --profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$GLIMMER15_PROF_DIR\",\"torch_profiler_with_stack\":false,\"torch_profiler_activities\":[\"CUDA\"]}'"
      [ -n "${GLIMMER15_EXTRA_ARGS:-}" ] && ARGS="$ARGS $GLIMMER15_EXTRA_ARGS"
    elif [ "$variant" = nemochonk ]; then
      NAME=${NEMOCHONK_NAME:-nemochonk-nano-95b-strix}
      export VPY=/home/caf/vllm-main-venv/bin/python
      export VLLM_ROCM_USE_AITER=0
      export VLLM_STRIX_USB4_LOAD=${NEMOCHONK_USB4_LOAD:-1}
      export VLLM_STRIX_LOAD_CLONE=0
      export VLLM_STRIX_LMHEAD_W8=${NEMOCHONK_LMHEAD_W8:-1}
      export VLLM_STRIX_W8_PAD=${NEMOCHONK_W8_PAD:-1}
      export VLLM_STRIX_NEMOCHONK=${NEMOCHONK_OPT:-1}
      export VLLM_STRIX_NEMOCHONK_DRAFT_LMHEAD=${NEMOCHONK_DRAFT_LMHEAD:-w4}
      export VLLM_STRIX_NEMOCHONK_LOCAL_ARGMAX=${NEMOCHONK_LOCAL_ARGMAX:-1}
      export VLLM_STRIX_NEMOCHONK_SPARSE_MQA_HIP=${NEMOCHONK_SPARSE_MQA_HIP:-1}
      export VLLM_STRIX_NEMOCHONK_DENSE_W8=${NEMOCHONK_DENSE_W8:-w8}
      export VLLM_STRIX_NEMOCHONK_GATE_BF16=${NEMOCHONK_GATE_BF16:-1}
      export VLLM_STRIX_USB4_FUSED_MAX=${NEMOCHONK_USB4_FUSED_MAX:-32768}
      export VLLM_STRIX_MX_MAX_T=${NEMOCHONK_MX_MAX_T:-8}
      export VLLM_STRIX_PREFILL_AR_PIPE=${NEMOCHONK_PREFILL_PIPE:-1}
      [ -n "${NEMOCHONK_MOE_CFG:-}" ] && export VLLM_STRIX_MOE_WMMA_CFG=$NEMOCHONK_MOE_CFG
      [ -n "${NEMOCHONK_MOE_W4A4:-}" ] && export VLLM_STRIX_MOE_W4A4=$NEMOCHONK_MOE_W4A4
      export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${NEMOCHONK_INDEXER_LOGITS_MB:-256}
      export PYTORCH_HIP_ALLOC_CONF=${NEMOCHONK_HIP_ALLOC_CONF:-expandable_segments:True}
      MODEL=$NEMOCHONK
      ARGS="--served-model-name $NAME --config-format mistral --tokenizer-mode mistral --load-format mistral \
--dtype bfloat16 --max-model-len ${NEMOCHONK_MAXLEN:-1048576} --max-num-seqs ${NEMOCHONK_MAXSEQS:-4} \
--max-num-batched-tokens ${NEMOCHONK_MNBT:-8192} --kv-cache-memory-bytes ${NEMOCHONK_KV_BYTES:-17179869184} \
--limit-mm-per-prompt '{\"image\":${NEMOCHONK_IMAGES:-16}}' --mm-encoder-attn-backend ${NEMOCHONK_MM_ATTN:-TRITON_ATTN} \
--safetensors-load-strategy ${NEMOCHONK_LOAD_STRAT:-lazy} \
--enable-auto-tool-choice --tool-call-parser mistral --reasoning-parser mistral --distributed-timeout-seconds 7200"
      [ "${NEMOCHONK_TEXT_ONLY:-0}" = 1 ] && ARGS="$ARGS --language-model-only"
      NEMOCHONK_COMP_CFG=${NEMOCHONK_COMP_CFG:-'{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'}
      [ "$NEMOCHONK_COMP_CFG" != none ] && ARGS="$ARGS --compilation-config '$NEMOCHONK_COMP_CFG'"
      NEMOCHONK_SPEC_K=${NEMOCHONK_SPEC_K:-3}
      [ "$NEMOCHONK_SPEC_K" != 0 ] && ARGS="$ARGS --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$NEMOCHONK_SPEC_K}'"
      [ -n "${NEMOCHONK_PROF_DIR:-}" ] && ARGS="$ARGS --profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$NEMOCHONK_PROF_DIR\",\"torch_profiler_with_stack\":false,\"torch_profiler_activities\":[\"CUDA\"]}'"
      [ -n "${NEMOCHONK_EXTRA_ARGS:-}" ] && ARGS="$ARGS $NEMOCHONK_EXTRA_ARGS"
    else
      mount_ro "$AWQ" || { log "sshfs mount failed"; exit 1; }
      export VLLM_STRIX_MOE_SPLIT=1
      MODEL=$AWQ
      if [ "$variant" = dwq ]; then
        mount_ro "$DWQ" || { log "sshfs mount (dwq) failed"; exit 1; }
        export VLLM_STRIX_W3_MLX=$DWQ
      fi
      ARGS="--served-model-name $NAME --max-model-len 262144 --max-num-seqs 4 --kv-cache-memory-bytes 34359738368 \
--safetensors-load-strategy eager --enable-auto-tool-choice --tool-call-parser hermes --distributed-timeout-seconds 7200 \
--speculative-config '{\"model\":\"$EAGLE\",\"num_speculative_tokens\":1}'"
    fi
    log "starting $variant ($NAME) on :8080"
    scripts/strix_pair.sh up $MODEL $ARGS
    # memory watchdog while loading (a load once grew GPU memory until the OOM killer hit Firefox)
    min_mem=30
    [ "$variant" = ds41 ] || [ "$variant" = ds41-1214 ] || [ "$variant" = hy4 ] || [ "$variant" = ling31 ] && min_mem=${DS41_MIN_MEM:-${LING31_MIN_MEM:-12}}
    [ "$variant" = glm53reap ] && min_mem=${GLM53REAP_MIN_MEM:-4}
    [ "$variant" = kimi31reap ] && min_mem=${KIMI31REAP_MIN_MEM:-8}
    for i in $(seq 3600); do
      if curl -sf localhost:8080/health >/dev/null; then
        systemctl --user stop strix-shard-http 2>/dev/null || true
        ssh amd-halo 'systemctl --user stop strix-shard-http 2>/dev/null || true' 2>/dev/null || true
        log "up after ${i}s"; exit 0
      fi
      systemctl --user is-active -q vllm-strix-r0 || { log "rank 0 exited; see $LOGDIR/serve-r0.log"; exit 1; }
      ma=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
      if [ "$ma" -lt "$min_mem" ]; then log "WATCHDOG: MemAvailable ${ma}G (<${min_mem}G), stopping pair"; TAG=serve LOGDIR=$LOGDIR scripts/strix_pair.sh down; exit 1; fi
      sleep 1
    done
    log "not up after an hour"; exit 1
    ;;
  down)
    systemctl --user stop strix-shard-http 2>/dev/null || true
    ssh amd-halo 'systemctl --user stop strix-shard-http 2>/dev/null || true' 2>/dev/null || true
    TAG=serve LOGDIR=$LOGDIR scripts/strix_pair.sh down
    log "stopped"
    ;;
  *) echo "usage: $0 up [w4|dwq|ds41|ds41-1214|hy4|glm53|glm53reap|qwen38|qwen4|qwen4bf16|qwen4abl|glimmer15|nemochonk|ernie55|ling31|ling31air|kimi31reap] | down"; exit 2 ;;
esac
