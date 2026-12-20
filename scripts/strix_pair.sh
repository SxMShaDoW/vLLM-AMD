#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start or stop a vLLM tensor-parallel pair over USB4: rank 0 on caf-desktop2 (API server),
# rank 1 headless on amd-halo. Both run as transient user units so they stop with SIGTERM,
# which lets vLLM tear down its process groups and the USB4 channel close with its goodbye.
#
#   strix_pair.sh up <model> [extra vllm args...]
#   strix_pair.sh down
set -euo pipefail

VPY=${VPY:-/home/caf/vllm-usb4/venv/bin/python}
ROCM=/home/caf/rocm10.2/lib/python3.12/site-packages/_rocm_sdk_devel
MASTER=${MASTER:-192.168.68.68}
PORT=${PORT:-8000}
LOGDIR=${LOGDIR:-/home/caf/vllm-strix/bench/logs}
TAG=${TAG:-run}

envs() {  # $1 = this node's IP
  echo "--setenv=ROCM_PATH=$ROCM --setenv=HIP_PATH=$ROCM --setenv=PATH=$ROCM/bin:$ROCM/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin \
--setenv=PYTORCH_ROCM_ARCH=gfx1151 --setenv=HIP_DEVICE_LIB_PATH=$ROCM/lib/llvm/amdgcn/bitcode \
--setenv=VLLM_ROCM_USE_AITER=${VLLM_ROCM_USE_AITER:-0} --setenv=VLLM_NO_USAGE_STATS=1 \
--setenv=GLOO_SOCKET_IFNAME=enp191s0 --setenv=VLLM_HOST_IP=$1 \
--setenv=VLLM_STRIX_QUANT=${VLLM_STRIX_QUANT:-1} --setenv=VLLM_STRIX_USB4=${VLLM_STRIX_USB4:-1} \
--setenv=VLLM_STRIX_PLATFORM=${VLLM_STRIX_PLATFORM:-1} \
--setenv=VLLM_TUNED_CONFIG_FOLDER=/home/caf/vllm-strix/vllm_strix/configs \
--setenv=VLLM_STRIX_LMHEAD_W8=${VLLM_STRIX_LMHEAD_W8:-1} --setenv=VLLM_STRIX_ATTN=${VLLM_STRIX_ATTN:-1} \
--setenv=VLLM_STRIX_DEFAULT_ATTN=${VLLM_STRIX_DEFAULT_ATTN-ROCM_SEGMENTED_ATTN} --setenv=VLLM_STRIX_TP_DBO=${VLLM_STRIX_TP_DBO:-0} \
--setenv=VLLM_STRIX_AR_RMS=${VLLM_STRIX_AR_RMS:-1} --setenv=VLLM_DISABLE_COMPILE_CACHE=${VLLM_DISABLE_COMPILE_CACHE:-0} \
--setenv=VLLM_STRIX_MOE_W3=${VLLM_STRIX_MOE_W3:-0} --setenv=VLLM_STRIX_DBO_MIN_BYTES=${VLLM_STRIX_DBO_MIN_BYTES:-1048576} --setenv=VLLM_STRIX_DBO_DEBUG=${VLLM_STRIX_DBO_DEBUG:-0} \
--setenv=VLLM_STRIX_USB4_PROGRESS_CPU=${VLLM_STRIX_USB4_PROGRESS_CPU:-15} \
${GPU_PINNED_MIN_XFER_SIZE:+--setenv=GPU_PINNED_MIN_XFER_SIZE=$GPU_PINNED_MIN_XFER_SIZE} \
${VLLM_STRIX_STACK_DUMP:+--setenv=VLLM_STRIX_STACK_DUMP=$VLLM_STRIX_STACK_DUMP} \
${VLLM_STRIX_LOAD_CLONE:+--setenv=VLLM_STRIX_LOAD_CLONE=$VLLM_STRIX_LOAD_CLONE} \
${VLLM_STRIX_W3_MLX:+--setenv=VLLM_STRIX_W3_MLX=$VLLM_STRIX_W3_MLX} \
${VLLM_STRIX_MOE_SPLIT:+--setenv=VLLM_STRIX_MOE_SPLIT=$VLLM_STRIX_MOE_SPLIT} \
${VLLM_STRIX_MOE_WMMA_CFG:+--setenv=VLLM_STRIX_MOE_WMMA_CFG=$VLLM_STRIX_MOE_WMMA_CFG} \
${VLLM_STRIX_MX_DN_CFG:+--setenv=VLLM_STRIX_MX_DN_CFG=$VLLM_STRIX_MX_DN_CFG} \
${VLLM_STRIX_DS41_SPARSE_PREFILL_HIP:+--setenv=VLLM_STRIX_DS41_SPARSE_PREFILL_HIP=$VLLM_STRIX_DS41_SPARSE_PREFILL_HIP} \
${VLLM_STRIX_DS41_FAST_IROPE:+--setenv=VLLM_STRIX_DS41_FAST_IROPE=$VLLM_STRIX_DS41_FAST_IROPE} \
${VLLM_STRIX_MOE_W4A4:+--setenv=VLLM_STRIX_MOE_W4A4=$VLLM_STRIX_MOE_W4A4} \
${VLLM_STRIX_MOE_W4A4_CACHE:+--setenv=VLLM_STRIX_MOE_W4A4_CACHE=$VLLM_STRIX_MOE_W4A4_CACHE} \
${VLLM_STRIX_DS41:+--setenv=VLLM_STRIX_DS41=$VLLM_STRIX_DS41} \
${VLLM_STRIX_DS41_ENGRAM:+--setenv=VLLM_STRIX_DS41_ENGRAM=$VLLM_STRIX_DS41_ENGRAM} \
${VLLM_STRIX_DS41_ROWS0:+--setenv=VLLM_STRIX_DS41_ROWS0=$VLLM_STRIX_DS41_ROWS0} \
${VLLM_STRIX_MX_MAX_T:+--setenv=VLLM_STRIX_MX_MAX_T=$VLLM_STRIX_MX_MAX_T} \
${VLLM_STRIX_NVFP4_MAX_T:+--setenv=VLLM_STRIX_NVFP4_MAX_T=$VLLM_STRIX_NVFP4_MAX_T} \
${VLLM_STRIX_DS41_DUMP:+--setenv=VLLM_STRIX_DS41_DUMP=$VLLM_STRIX_DS41_DUMP} \
${VLLM_STRIX_DS41_DUMP_T:+--setenv=VLLM_STRIX_DS41_DUMP_T=$VLLM_STRIX_DS41_DUMP_T} \
${VLLM_STRIX_DS41_W8:+--setenv=VLLM_STRIX_DS41_W8=$VLLM_STRIX_DS41_W8} \
${VLLM_STRIX_DS41_ENGRAM_STUB:+--setenv=VLLM_STRIX_DS41_ENGRAM_STUB=$VLLM_STRIX_DS41_ENGRAM_STUB} \
${VLLM_STRIX_DS41_ENGRAM_K7:+--setenv=VLLM_STRIX_DS41_ENGRAM_K7=$VLLM_STRIX_DS41_ENGRAM_K7} \
${VLLM_STRIX_DS41_INDEXER_STUB:+--setenv=VLLM_STRIX_DS41_INDEXER_STUB=$VLLM_STRIX_DS41_INDEXER_STUB} \
${VLLM_STRIX_DS41_SELFBENCH:+--setenv=VLLM_STRIX_DS41_SELFBENCH=$VLLM_STRIX_DS41_SELFBENCH} \
${VLLM_STRIX_DS41_INDEXER_CHECK:+--setenv=VLLM_STRIX_DS41_INDEXER_CHECK=$VLLM_STRIX_DS41_INDEXER_CHECK} \
${VLLM_STRIX_DS41_REPLAY:+--setenv=VLLM_STRIX_DS41_REPLAY=$VLLM_STRIX_DS41_REPLAY} \
${VLLM_STRIX_DS41_DENSE4:+--setenv=VLLM_STRIX_DS41_DENSE4=$VLLM_STRIX_DS41_DENSE4} \
${VLLM_STRIX_DS41_DENSE4_SKIP:+--setenv=VLLM_STRIX_DS41_DENSE4_SKIP=$VLLM_STRIX_DS41_DENSE4_SKIP} \
${VLLM_STRIX_DS41_GPTQ_CALIB:+--setenv=VLLM_STRIX_DS41_GPTQ_CALIB=$VLLM_STRIX_DS41_GPTQ_CALIB} \
${VLLM_STRIX_DS41_GPTQ_TOKENS:+--setenv=VLLM_STRIX_DS41_GPTQ_TOKENS=$VLLM_STRIX_DS41_GPTQ_TOKENS} \
${VLLM_STRIX_DS41_GPTQ_LAYERS_PER_PASS:+--setenv=VLLM_STRIX_DS41_GPTQ_LAYERS_PER_PASS=$VLLM_STRIX_DS41_GPTQ_LAYERS_PER_PASS} \
${VLLM_STRIX_DENSE4:+--setenv=VLLM_STRIX_DENSE4=$VLLM_STRIX_DENSE4} \
${VLLM_STRIX_DENSE4_SKIP:+--setenv=VLLM_STRIX_DENSE4_SKIP=$VLLM_STRIX_DENSE4_SKIP} \
${VLLM_STRIX_GPTQ_CALIB:+--setenv=VLLM_STRIX_GPTQ_CALIB=$VLLM_STRIX_GPTQ_CALIB} \
${VLLM_STRIX_GPTQ_TOKENS:+--setenv=VLLM_STRIX_GPTQ_TOKENS=$VLLM_STRIX_GPTQ_TOKENS} \
${VLLM_STRIX_GPTQ_LAYERS_PER_PASS:+--setenv=VLLM_STRIX_GPTQ_LAYERS_PER_PASS=$VLLM_STRIX_GPTQ_LAYERS_PER_PASS} \
${VLLM_STRIX_GPTQ_MAX_LAYER:+--setenv=VLLM_STRIX_GPTQ_MAX_LAYER=$VLLM_STRIX_GPTQ_MAX_LAYER} \
${VLLM_STRIX_DFLY_W8:+--setenv=VLLM_STRIX_DFLY_W8=$VLLM_STRIX_DFLY_W8} \
${DFLY_DEBUG:+--setenv=DFLY_DEBUG=$DFLY_DEBUG} \
${VLLM_STRIX_USB4_FUSED_MAX:+--setenv=VLLM_STRIX_USB4_FUSED_MAX=$VLLM_STRIX_USB4_FUSED_MAX} \
${VLLM_STRIX_USB4_WEIGHTS:+--setenv=VLLM_STRIX_USB4_WEIGHTS=$VLLM_STRIX_USB4_WEIGHTS} \
${VLLM_STRIX_USB4_DEVICES:+--setenv=VLLM_STRIX_USB4_DEVICES=$VLLM_STRIX_USB4_DEVICES} \
${VLLM_STRIX_USB4_WORKER_CPUS:+--setenv=VLLM_STRIX_USB4_WORKER_CPUS=$VLLM_STRIX_USB4_WORKER_CPUS} \
${VLLM_STRIX_USB4_CRC:+--setenv=VLLM_STRIX_USB4_CRC=$VLLM_STRIX_USB4_CRC} \
${VLLM_STRIX_USB4_SPIN_US:+--setenv=VLLM_STRIX_USB4_SPIN_US=$VLLM_STRIX_USB4_SPIN_US} \
${VLLM_STRIX_USB4_MIN_PART:+--setenv=VLLM_STRIX_USB4_MIN_PART=$VLLM_STRIX_USB4_MIN_PART} \
${VLLM_STRIX_DS41_ENGRAM_DEFER:+--setenv=VLLM_STRIX_DS41_ENGRAM_DEFER=$VLLM_STRIX_DS41_ENGRAM_DEFER} \
${VLLM_STRIX_W8_PAD:+--setenv=VLLM_STRIX_W8_PAD=$VLLM_STRIX_W8_PAD} \
${VLLM_STRIX_DS41_PREFILL_CHUNK:+--setenv=VLLM_STRIX_DS41_PREFILL_CHUNK=$VLLM_STRIX_DS41_PREFILL_CHUNK} \
${VLLM_STRIX_DS41_SPLITK:+--setenv=VLLM_STRIX_DS41_SPLITK=$VLLM_STRIX_DS41_SPLITK} \
${VLLM_STRIX_DS41_MQA_TRITON:+--setenv=VLLM_STRIX_DS41_MQA_TRITON=$VLLM_STRIX_DS41_MQA_TRITON} \
${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:+--setenv=VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=$VLLM_SPARSE_INDEXER_MAX_LOGITS_MB} \
${PYTORCH_HIP_ALLOC_CONF:+--setenv=PYTORCH_HIP_ALLOC_CONF=$PYTORCH_HIP_ALLOC_CONF} \
${VLLM_STRIX_DS41_BF16_SKINNY:+--setenv=VLLM_STRIX_DS41_BF16_SKINNY=$VLLM_STRIX_DS41_BF16_SKINNY} \
${PYTORCH_TUNABLEOP_ENABLED:+--setenv=PYTORCH_TUNABLEOP_ENABLED=$PYTORCH_TUNABLEOP_ENABLED} \
${PYTORCH_TUNABLEOP_TUNING:+--setenv=PYTORCH_TUNABLEOP_TUNING=$PYTORCH_TUNABLEOP_TUNING} \
${PYTORCH_TUNABLEOP_FILENAME:+--setenv=PYTORCH_TUNABLEOP_FILENAME=$PYTORCH_TUNABLEOP_FILENAME} \
${PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS:+--setenv=PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS=$PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS} \
${VLLM_STRIX_HY4FLASH:+--setenv=VLLM_STRIX_HY4FLASH=$VLLM_STRIX_HY4FLASH} \
${VLLM_STRIX_HY4_COMMUTATIVE_UP:+--setenv=VLLM_STRIX_HY4_COMMUTATIVE_UP=$VLLM_STRIX_HY4_COMMUTATIVE_UP} \
${VLLM_STRIX_EAGLE3_DUMP_DIR:+--setenv=VLLM_STRIX_EAGLE3_DUMP_DIR=$VLLM_STRIX_EAGLE3_DUMP_DIR} \
${VLLM_STRIX_GLM53:+--setenv=VLLM_STRIX_GLM53=$VLLM_STRIX_GLM53} \
${VLLM_STRIX_INKLING2:+--setenv=VLLM_STRIX_INKLING2=$VLLM_STRIX_INKLING2} \
${VLLM_STRIX_W4_DEDUP:+--setenv=VLLM_STRIX_W4_DEDUP=$VLLM_STRIX_W4_DEDUP} \
${VLLM_STRIX_MOE_GU_LPR:+--setenv=VLLM_STRIX_MOE_GU_LPR=$VLLM_STRIX_MOE_GU_LPR} \
${VLLM_STRIX_MOE_DN:+--setenv=VLLM_STRIX_MOE_DN=$VLLM_STRIX_MOE_DN} \
${VLLM_STRIX_W4_PAD:+--setenv=VLLM_STRIX_W4_PAD=$VLLM_STRIX_W4_PAD} \
${VLLM_STRIX_USB4_LOAD:+--setenv=VLLM_STRIX_USB4_LOAD=$VLLM_STRIX_USB4_LOAD} \
${VLLM_STRIX_QWEN4_AUX_MODE:+--setenv=VLLM_STRIX_QWEN4_AUX_MODE=$VLLM_STRIX_QWEN4_AUX_MODE} \
${VLLM_STRIX_QWEN4_DENSE_W8:+--setenv=VLLM_STRIX_QWEN4_DENSE_W8=$VLLM_STRIX_QWEN4_DENSE_W8} \
${VLLM_STRIX_MOE_BF16:+--setenv=VLLM_STRIX_MOE_BF16=$VLLM_STRIX_MOE_BF16} \
${VLLM_STRIX_MOE_BF16_PAD:+--setenv=VLLM_STRIX_MOE_BF16_PAD=$VLLM_STRIX_MOE_BF16_PAD} \
${VLLM_STRIX_MOE_BF16_W2_PAD:+--setenv=VLLM_STRIX_MOE_BF16_W2_PAD=$VLLM_STRIX_MOE_BF16_W2_PAD} \
${VLLM_STRIX_MOE_BF16_GU_LPR:+--setenv=VLLM_STRIX_MOE_BF16_GU_LPR=$VLLM_STRIX_MOE_BF16_GU_LPR} \
${VLLM_STRIX_MOE_BF16_DN_LPR:+--setenv=VLLM_STRIX_MOE_BF16_DN_LPR=$VLLM_STRIX_MOE_BF16_DN_LPR} \
${VLLM_STRIX_MOE_BF16_WMMA_CFG:+--setenv=VLLM_STRIX_MOE_BF16_WMMA_CFG=$VLLM_STRIX_MOE_BF16_WMMA_CFG} \
${VLLM_STRIX_DENSE_WMMA:+--setenv=VLLM_STRIX_DENSE_WMMA=$VLLM_STRIX_DENSE_WMMA} \
${VLLM_STRIX_PREFILL_AR_PIPE:+--setenv=VLLM_STRIX_PREFILL_AR_PIPE=$VLLM_STRIX_PREFILL_AR_PIPE} \
${VLLM_STRIX_PREFILL_AR_PIPE_MIN_M:+--setenv=VLLM_STRIX_PREFILL_AR_PIPE_MIN_M=$VLLM_STRIX_PREFILL_AR_PIPE_MIN_M} \
${VLLM_STRIX_PREFILL_AR_PIPE_CHUNKS:+--setenv=VLLM_STRIX_PREFILL_AR_PIPE_CHUNKS=$VLLM_STRIX_PREFILL_AR_PIPE_CHUNKS} \
${VLLM_STRIX_GLIMMER_OPT:+--setenv=VLLM_STRIX_GLIMMER_OPT=$VLLM_STRIX_GLIMMER_OPT} \
${VLLM_STRIX_GLIMMER_DRAFT_OPT:+--setenv=VLLM_STRIX_GLIMMER_DRAFT_OPT=$VLLM_STRIX_GLIMMER_DRAFT_OPT} \
${VLLM_STRIX_GLIMMER_LMHEAD_OPT:+--setenv=VLLM_STRIX_GLIMMER_LMHEAD_OPT=$VLLM_STRIX_GLIMMER_LMHEAD_OPT} \
${VLLM_STRIX_GLIMMER_DRAFT_LMHEAD_OPT:+--setenv=VLLM_STRIX_GLIMMER_DRAFT_LMHEAD_OPT=$VLLM_STRIX_GLIMMER_DRAFT_LMHEAD_OPT} \
${VLLM_STRIX_GLIMMER_GPTQ_CALIB:+--setenv=VLLM_STRIX_GLIMMER_GPTQ_CALIB=$VLLM_STRIX_GLIMMER_GPTQ_CALIB}"
}

case "${1:-}" in
  up)
    model=$2; shift 2
    if [ "${VLLM_STRIX_USB4:-1}" != "0" ]; then
      if [ ! -c /dev/tbstream0 ] || ! ssh -o ConnectTimeout=5 amd-halo 'test -c /dev/tbstream0'; then
        echo "ERROR: /dev/tbstream0 missing on local or amd-halo! Check USB4 XDomain link." >&2
        for p in /sys/class/typec/port0 /sys/class/typec/port1; do
          [ -d "$p" ] && echo "  $p: data=$(cat $p/data_role 2>/dev/null) power=$(cat $p/power_role 2>/dev/null) partner=$(ls -d $p/*-partner 2>/dev/null || echo none)" >&2
        done
        echo "  Tip: If both boxes booted simultaneously, unplug/replug one end of both USB4 cables for 3s." >&2
        exit 1
      fi
    fi
    mkdir -p "$LOGDIR"; ssh amd-halo "mkdir -p $LOGDIR"
    common="serve $model --distributed-executor-backend mp --nnodes 2 --master-addr $MASTER --master-port 29500 \
--tensor-parallel-size 2 $*"
    # segmented-attention launch autotune (persistent per shape; prefill 7K +1.7%), unless the
    # caller passes its own --kernel-config or STRIX_SEG_AUTOTUNE=0
    # long real-checkpoint loads: the desktop rank can take >30 min (sshfs); vLLM's gloo CPU groups
    # default to torch's 30-min timeout (a halo rank timed out in the mq barrier on 2026-11-25)
    case "$*" in *--cpu-distributed-timeout-seconds*) ;; *) common="$common --cpu-distributed-timeout-seconds 7200" ;; esac
    case " $*" in *" --distributed-timeout-seconds"*) ;; *) common="$common --distributed-timeout-seconds 7200" ;; esac
    case "$*" in *--kernel-config*) ;; *)
      [ "${STRIX_SEG_AUTOTUNE:-1}" = 1 ] && common="$common --kernel-config '{\"enable_rocm_segmented_attn_autotune\":true}'" ;;
    esac
    ssh amd-halo "systemd-run --user --unit=vllm-strix-r1 --collect -p KillMode=mixed -p TimeoutStopSec=90 \
$(envs 192.168.68.67) --setenv=VLLM_STRIX_MEM_GUARD_MIN_GIB=${R1_MEM_GUARD_MIN_GIB:-5.0} -p StandardOutput=file:$LOGDIR/$TAG-r1.log -p StandardError=file:$LOGDIR/$TAG-r1.log \
$VPY -m vllm.entrypoints.cli.main $common --node-rank 1 --headless"
    # R0_MEMMAX (e.g. 40G): cap the rank-0 unit's memory so an OOM during loading kills vLLM, not the
    # desktop session (2026-11-25: loading over sshfs OOM-killed a Firefox tab).
    # OOMScoreAdjust=500 + best-effort/6 IO keeps KDE/Wayland/journald responsive during 295 GiB loads.
    memcap="-p OOMScoreAdjust=500 -p IOSchedulingClass=best-effort -p IOSchedulingPriority=6"
    [ -n "${R0_MEMMAX:-}" ] && memcap="$memcap -p MemoryMax=$R0_MEMMAX -p MemorySwapMax=0"
    eval systemd-run --user --unit=vllm-strix-r0 --collect -p KillMode=mixed -p TimeoutStopSec=90 $memcap \
      $(envs "$MASTER") --setenv=VLLM_STRIX_MEM_GUARD_MIN_GIB=${R0_MEM_GUARD_MIN_GIB:-8.0} -p StandardOutput=file:$LOGDIR/$TAG-r0.log -p StandardError=file:$LOGDIR/$TAG-r0.log \
      $VPY -m vllm.entrypoints.cli.main $common --node-rank 0 --host 127.0.0.1 --port $PORT
    ;;
  down)
    # Rank 0 first: its shutdown tells the headless rank to stop; then make sure rank 1 is gone.
    systemctl --user stop vllm-strix-r0 2>/dev/null || true
    for i in $(seq 60); do ssh amd-halo 'systemctl --user is-active -q vllm-strix-r1' || break; sleep 1; done
    ssh amd-halo 'systemctl --user stop vllm-strix-r1 2>/dev/null || true'
    ;;
  *) echo "usage: $0 up <model> [vllm args] | down" >&2; exit 2 ;;
esac
