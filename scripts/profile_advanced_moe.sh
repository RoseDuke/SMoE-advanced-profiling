#!/usr/bin/env bash
set -euo pipefail

if ! type module >/dev/null 2>&1; then
  # qsub non-interactive shells may not initialize Lmod/environment modules.
  if [[ -n "${BASH_ENV:-}" && -f "${BASH_ENV}" ]]; then
    source "${BASH_ENV}"
  elif [[ -f /usr/local/lmod/8.7.12/init/bash ]]; then
    source /usr/local/lmod/8.7.12/init/bash
  elif [[ -f /usr/local/lmod/9.2.4/init/bash ]]; then
    source /usr/local/lmod/9.2.4/init/bash
  elif [[ -f /usr/share/Modules/init/bash ]]; then
    source /usr/share/Modules/init/bash
  elif [[ -f /etc/profile.d/modules.sh ]]; then
    source /etc/profile.d/modules.sh
  fi
fi
if [[ -d /share/module.8/programming ]]; then
  module use /share/module.8/programming
fi
module load cuda/12.8

ROOT_DIR=${ROOT_DIR:-/projectnb/caad/shiningy}
VLLM_ENV=${VLLM_ENV:-${ROOT_DIR}/.conda/envs/vllm_ep}
MODEL_DIR=${MODEL_DIR:-${ROOT_DIR}/models/Mixtral-8x7B-Instruct-v0.1}
OUT_ROOT=${OUT_ROOT:-${ROOT_DIR}/SMoE-advanced-profiling/runs}

GPU_IDS=${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}
TP_SIZE=${TP_SIZE:-2}
DP_SIZE=${DP_SIZE:-2}
DP_LOCAL_SIZE=${DP_LOCAL_SIZE:-${DP_SIZE}}
WORLD_SIZE=$((TP_SIZE * DP_SIZE))
BATCH_SIZE=${BATCH_SIZE:-64}
INPUT_LEN=${INPUT_LEN:-128}
OUTPUT_LEN=${OUTPUT_LEN:-16}
NUM_ITERS=${NUM_ITERS:-1}
NUM_ITERS_WARMUP=${NUM_ITERS_WARMUP:-0}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048}
ALL2ALL_BACKEND=${ALL2ALL_BACKEND:-allgather_reducescatter}
EXPERT_PLACEMENT=${EXPERT_PLACEMENT:-linear}
ENFORCE_EAGER=${ENFORCE_EAGER:-1}
TORCHRUN_PORT=${TORCHRUN_PORT:-29591}
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}
PROFILE_DRIVER=${PROFILE_DRIVER:-routed}
PROMPT_SEED=${PROMPT_SEED:-0}
ROUTED_TOKEN_CSV=${ROUTED_TOKEN_CSV:-1}
HIDDEN_SIZE=${HIDDEN_SIZE:-4096}
DTYPE_BYTES=${DTYPE_BYTES:-2}

RUN_NAME="mixtral_advanced_dp${DP_SIZE}_tp${TP_SIZE}_bs${BATCH_SIZE}_out${OUTPUT_LEN}_${EXPERT_PLACEMENT}_${ALL2ALL_BACKEND}_${RUN_TAG}"
RUN_DIR="${OUT_ROOT}/${RUN_NAME}"
RAW_DIR="${RUN_DIR}/raw"
ANALYSIS_DIR="${RUN_DIR}/analysis"
ROUTED_DIR="${RUN_DIR}/routed"
ROUTED_PREFIX="routed_experts"
mkdir -p "${RAW_DIR}" "${ANALYSIS_DIR}" "${ROUTED_DIR}"

export PATH="${VLLM_ENV}/bin:${PATH}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-LOC}"

# Use one parent range source to avoid duplicate vllm_mixtral_moe ranges.
export VLLM_MIXTRAL_MOE_NVTX=1
export VLLM_MIXTRAL_MOE_NVTX_COUNTS=1
export VLLM_MIXTRAL_MOE_NVTX_PHASES=1
export VLLM_MIXTRAL_MOE_NVTX_WRAPPER=0
export VLLM_MIXTRAL_MOE_NVTX_FUSED_LAYER=0

LOG_FILE="${RUN_DIR}/profile.log"
NSYS_BASE="${RAW_DIR}/${RUN_NAME}"
SQLITE_PATH="${RAW_DIR}/${RUN_NAME}.sqlite"

{
echo "Advanced MoE profile"
echo "RUN_DIR=${RUN_DIR}"
echo "DP_SIZE=${DP_SIZE} TP_SIZE=${TP_SIZE} WORLD_SIZE=${WORLD_SIZE}"
echo "BATCH_SIZE=${BATCH_SIZE} INPUT_LEN=${INPUT_LEN} OUTPUT_LEN=${OUTPUT_LEN}"
echo "ALL2ALL_BACKEND=${ALL2ALL_BACKEND} EXPERT_PLACEMENT=${EXPERT_PLACEMENT}"
echo "PROFILE_DRIVER=${PROFILE_DRIVER} PROMPT_SEED=${PROMPT_SEED}"
echo "ROUTED_DIR=${ROUTED_DIR}"
echo "VLLM_MIXTRAL_MOE_NVTX=${VLLM_MIXTRAL_MOE_NVTX}"
echo "VLLM_MIXTRAL_MOE_NVTX_COUNTS=${VLLM_MIXTRAL_MOE_NVTX_COUNTS}"
echo "VLLM_MIXTRAL_MOE_NVTX_PHASES=${VLLM_MIXTRAL_MOE_NVTX_PHASES}"
} | tee "${LOG_FILE}"

COMMON_ARGS=(
  --model "${MODEL_DIR}"
  --dtype bfloat16
  --tensor-parallel-size "${TP_SIZE}"
  --data-parallel-size "${DP_SIZE}"
  --data-parallel-size-local "${DP_LOCAL_SIZE}"
  --distributed-executor-backend external_launcher
  --enable-expert-parallel
  --all2all-backend "${ALL2ALL_BACKEND}"
  --expert-placement-strategy "${EXPERT_PLACEMENT}"
  --max-model-len "${MAX_MODEL_LEN}"
  --batch-size "${BATCH_SIZE}"
  --input-len "${INPUT_LEN}"
  --output-len "${OUTPUT_LEN}"
  --num-iters "${NUM_ITERS}"
  --num-iters-warmup "${NUM_ITERS_WARMUP}"
  --disable-log-stats
  --output-json "${RUN_DIR}/${RUN_NAME}.json"
)

if [[ "${ENFORCE_EAGER}" == "1" ]]; then
  COMMON_ARGS+=(--enforce-eager)
fi

if [[ "${PROFILE_DRIVER}" == "routed" ]]; then
  COMMON_ARGS+=(--enable-return-routed-experts)
  RUN_CMD=(
    "${ROOT_DIR}/SMoE-advanced-profiling/scripts/profile_moe_routed_experts.py"
    --routed-output-dir "${ROUTED_DIR}"
    --routed-prefix "${ROUTED_PREFIX}"
    --prompt-seed "${PROMPT_SEED}"
    --hidden-size "${HIDDEN_SIZE}"
    --dtype-bytes "${DTYPE_BYTES}"
  )
  if [[ "${ROUTED_TOKEN_CSV}" == "1" ]]; then
    RUN_CMD+=(--routed-token-csv)
  else
    RUN_CMD+=(--no-routed-token-csv)
  fi
elif [[ "${PROFILE_DRIVER}" == "bench" ]]; then
  RUN_CMD=("${VLLM_ENV}/bin/vllm" bench latency)
else
  echo "Unsupported PROFILE_DRIVER=${PROFILE_DRIVER}; expected routed or bench" >&2
  exit 2
fi

nsys profile \
  --force-overwrite=true \
  --trace=cuda,nvtx,osrt,cublas \
  --sample=none \
  --cpuctxsw=none \
  --trace-fork-before-exec=true \
  --cuda-graph-trace=node \
  --output="${NSYS_BASE}" \
  torchrun \
    --standalone \
    --nnodes=1 \
    --nproc-per-node="${WORLD_SIZE}" \
    --master-addr=127.0.0.1 \
    --master-port="${TORCHRUN_PORT}" \
    "${RUN_CMD[@]}" "${COMMON_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"

nsys export \
  --force-overwrite=true \
  --type=sqlite \
  --output="${SQLITE_PATH}" \
  "${NSYS_BASE}.nsys-rep" 2>&1 | tee -a "${LOG_FILE}"

ROUTED_MANIFEST=""
if [[ "${PROFILE_DRIVER}" == "routed" ]]; then
  "${VLLM_ENV}/bin/python" "${ROOT_DIR}/SMoE-advanced-profiling/scripts/combine_routed_expert_profiles.py" \
    --routed-dir "${ROUTED_DIR}" \
    --out "${ANALYSIS_DIR}" \
    --prefix "${ROUTED_PREFIX}" 2>&1 | tee -a "${LOG_FILE}"
  ROUTED_MANIFEST="${ANALYSIS_DIR}/routed_profile_manifest.json"
fi

ANALYZE_ARGS=(
  --sqlite "${SQLITE_PATH}"
  --out "${ANALYSIS_DIR}"
  --num-ranks "${WORLD_SIZE}"
  --placement "${EXPERT_PLACEMENT}"
  --hidden-size "${HIDDEN_SIZE}"
  --dtype-bytes "${DTYPE_BYTES}"
)
if [[ -n "${ROUTED_MANIFEST}" && -f "${ROUTED_MANIFEST}" ]]; then
  ANALYZE_ARGS+=(--routed-manifest "${ROUTED_MANIFEST}")
fi

"${VLLM_ENV}/bin/python" "${ROOT_DIR}/SMoE-advanced-profiling/scripts/analyze_advanced_moe_profile.py" \
  "${ANALYZE_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"

"${VLLM_ENV}/bin/python" "${ROOT_DIR}/mixtral_inference/analyze_nsys_moe_nvtx_skew.py" \
  "${SQLITE_PATH}" \
  --output-csv "${ANALYSIS_DIR}/moe_parent_skew.csv" 2>&1 | tee "${ANALYSIS_DIR}/moe_parent_skew.txt" | tee -a "${LOG_FILE}"

"${VLLM_ENV}/bin/python" "${ROOT_DIR}/mixtral_inference/analyze_nsys_moe_phase_skew.py" \
  "${SQLITE_PATH}" \
  --output-csv "${ANALYSIS_DIR}/moe_phase_kernel_skew.csv" 2>&1 | tee "${ANALYSIS_DIR}/moe_phase_kernel_skew.txt" | tee -a "${LOG_FILE}"

echo "Advanced profiling complete: ${RUN_DIR}" | tee -a "${LOG_FILE}"
