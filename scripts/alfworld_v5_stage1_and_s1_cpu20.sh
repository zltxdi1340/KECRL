#!/usr/bin/env bash
set -euo pipefail

readonly FREEZE_SHA='d48c033a00b10b251ea7dd0d71513658a5750d2c49aa63fd1791bccb00c34593'
readonly BIND_PATH='configs/alfworld_kecrl_v5_stage1_binding.json'
readonly BIND_SHA='e25827ca9509455004e01fc0633fa44c915617d460f3d7b5cbf42cb32948a6ed'
readonly V5_ROOT='/home/zl202621/kecrl_ssd/KECRL'
readonly V5_LOG='logs/alfworld-kecrl-v5/stage1-and-s1-cpu20-launch.log'
cd -- "$V5_ROOT"
[[ $(pwd -P) == "$V5_ROOT" && ! -L logs && ! -L logs/alfworld-kecrl-v5 ]]
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set -o noclobber
exec > "$V5_LOG" 2>&1

printf '[%s] Starting S1 for 10 seeds on 20 CPU workers\n' "$(date -Is)"
bash scripts/alfworld_v5_formal_fanout.sh s1 "$FREEZE_SHA" "$BIND_PATH" "$BIND_SHA"

printf '[%s] S1 finished. Starting 510-cell Stage 1 on 20 CPU shards\n' "$(date -Is)"
bash scripts/alfworld_v5_formal_fanout.sh stage1 "$FREEZE_SHA" "$BIND_PATH" "$BIND_SHA"
printf '[%s] Stage 1 aggregate seal completed\n' "$(date -Is)"
