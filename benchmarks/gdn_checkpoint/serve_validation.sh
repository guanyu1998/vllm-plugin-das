#!/usr/bin/env bash
# Reproduce the 3200-token Mamba / 10240-token batch checkpoint case.
set -Eeuo pipefail
PLUGIN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
: "${VLLM_SOURCE_ROOT:?Set VLLM_SOURCE_ROOT to an unmodified v0.28.1 package root}"
MODEL=${MODEL:-/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp}
VALIDATION_ROOT=${VALIDATION_ROOT:-/tmp/gdn-checkpoint-validation}
VALIDATION_CACHE_ROOT=${VALIDATION_CACHE_ROOT:-$VALIDATION_ROOT/cache}
ROLE=${ROLE:-standalone}
PORT=${PORT:-8942}
VALIDATION_TMP_ROOT=${VALIDATION_TMP_ROOT:-/tmp/gdn-checkpoint-$UID}
mkdir -p "$VALIDATION_ROOT/$ROLE" "$VALIDATION_TMP_ROOT/$ROLE"
export PYTHONPATH="$PLUGIN_ROOT:$VLLM_SOURCE_ROOT:${AITER_GDN_KERNEL_ROOT:-/jsyadmin/guanyu/qwen3_8-next-flash-PD/aiter-kernel}:${BOLTOPS_GDN_KERNEL_ROOT:-/jsyadmin/guanyu/qwen3_8-next-flash-PD/boltops-gdn-kernel}:${PYTHONPATH:-}"
export HIP_VISIBLE_DEVICES=${DEVICES:-2,3}
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_HCU_MAMBA_PREFILL_CHECKPOINT=1
export VLLM_HCU_PLE_PREFETCH_STREAM=1 VLLM_ROCM_USE_AITER_CUSTOM_AR=1
export VLLM_HCU_DP_INT8_ALLGATHER=1 AITER_PTQ_I8_BACKEND=hip
export VLLM_HCU_DISABLE_QSA=0 VLLM_HCU_QSA_BACKEND=cutlass VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_HCU_PREFILL_DELAYER=${VLLM_HCU_PREFILL_DELAYER:-0}
export VLLM_HCU_PREFILL_DELAYER_MAX_WAIT_MS=${VLLM_HCU_PREFILL_DELAYER_MAX_WAIT_MS:-50}
export VLLM_HCU_PREFILL_EP_IDLE=0
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-DEBUG}
export VLLM_SERVER_DEV_MODE=${VLLM_SERVER_DEV_MODE:-0}
export NCCL_GRAPH_MIXING_SUPPORT=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPYCACHEPREFIX="$VALIDATION_CACHE_ROOT/pycache"
export TMPDIR="$VALIDATION_TMP_ROOT/$ROLE"
export VLLM_CACHE_ROOT="$VALIDATION_CACHE_ROOT/vllm"
export TORCHINDUCTOR_CACHE_DIR="$VALIDATION_CACHE_ROOT/$ROLE/inductor"
export VLLM_DP_MASTER_PORT=${DP_PORT:-29762}
export VLLM_MOONCAKE_BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-19062}
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=480
export MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_GID_INDEX=3 NCCL_IB_GID_INDEX=3
export NO_PROXY='*' no_proxy='*'
args=(--tensor-parallel-size 1 --data-parallel-size "${DP:-2}"
    --enable-expert-parallel --enable-ep-weight-filter --moe-backend aiter
    --port "$PORT" --host 127.0.0.1 --api-server-count 1 --served-model-name qwen38-next
    --language-model-only --trust-remote-code --enforce-eager
    --gdn-prefill-backend hcu-aiter
    --engram-config.cpu_offload=true --engram-config.embedding_across_dp=true
    --kv-cache-dtype fp8_e5m2 --max-model-len 262144
    --max-num-seqs 16 --max-num-batched-tokens 10240 --mamba-block-size 3200
    --enable-prefix-caching --mamba-cache-mode align --prefix-match-unit 64
    --enable-mamba-fine-grained-prefix-cache --gpu-memory-utilization 0.93
    --speculative-config.method mtp --speculative-config.num-speculative-tokens 3
    --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$VALIDATION_ROOT/$ROLE/traces\",\"ignore_frontend\":true,\"torch_profiler_record_shapes\":true,\"torch_profiler_with_stack\":false}")
if [[ $ROLE != standalone ]]; then
    args+=(--kv-transfer-config "{\"kv_connector\":\"MooncakeConnector\",\"kv_role\":\"$ROLE\",\"kv_connector_extra_config\":{\"mooncake_protocol\":\"rdma\"}}")
fi
VALIDATION_PYTHON=${VALIDATION_PYTHON:-/jsyadmin/guanyu/_site_v0281/vllm/.venv/bin/python}
printf '%q ' "$VALIDATION_PYTHON" -m vllm.entrypoints.cli.main serve "$MODEL" "${args[@]}" > "$VALIDATION_ROOT/$ROLE/command.txt"
exec "$VALIDATION_PYTHON" -m vllm.entrypoints.cli.main serve "$MODEL" "${args[@]}"
