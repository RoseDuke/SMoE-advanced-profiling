#!/usr/bin/env bash
# qsub template for advanced 4-GPU Mixtral MoE profiling.
#
# Submit from the workspace root:
#   qsub SMoE-advanced-profiling/qsub_advanced_moe.sh

#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -o /projectnb/caad/shiningy/SMoE-advanced-profiling/qsub.log
#$ -l gpus=4
#$ -l gpu_c=8.0
#$ -pe omp 32
#$ -l h_rt=01:00:00

cd /projectnb/caad/shiningy

GPU_IDS=${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}} \
BATCH_SIZE=${BATCH_SIZE:-64} \
INPUT_LEN=${INPUT_LEN:-128} \
OUTPUT_LEN=${OUTPUT_LEN:-16} \
NUM_ITERS=${NUM_ITERS:-1} \
NUM_ITERS_WARMUP=${NUM_ITERS_WARMUP:-0} \
ALL2ALL_BACKEND=${ALL2ALL_BACKEND:-allgather_reducescatter} \
EXPERT_PLACEMENT=${EXPERT_PLACEMENT:-linear} \
PROFILE_DRIVER=${PROFILE_DRIVER:-routed} \
ROUTED_TOKEN_CSV=${ROUTED_TOKEN_CSV:-1} \
bash SMoE-advanced-profiling/scripts/profile_advanced_moe.sh
