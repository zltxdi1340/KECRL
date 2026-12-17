#!/usr/bin/env bash
set -euo pipefail

readonly V5_ROOT='/home/zl202621/kecrl_ssd/KECRL'
readonly FREEZE_SHA='d48c033a00b10b251ea7dd0d71513658a5750d2c49aa63fd1791bccb00c34593'
readonly STAGE1_BINDING_SHA='e25827ca9509455004e01fc0633fa44c915617d460f3d7b5cbf42cb32948a6ed'
readonly STAGE1_SEAL_SHA='752932301b7f1cf907bfc282d59c7cf851f75d976ce68c3a2d64c055224d57f7'
readonly S1_SHA='9a5eb7e252380123663ea1995b04fd804bb2343fa2eb8460f51c4f516e64a2a3'
readonly FINAL_MANIFEST_SHA='0e64de219f765b608009f3be6a5a83c62b1afac1e5a7de13c9b4c1ea8dfd08c2'
readonly STAGE2_PERMIT_SHA='5a19c4b639979e9733696dc7f67a94adda4bdc651ed2c3704362ac91dbd20571'
readonly STAGE2_PERMIT='configs/alfworld_kecrl_v5_stage2_permit.json'
readonly SCOPE="logs/alfworld-kecrl-v5/formal-2026-12-17/$FREEZE_SHA"
readonly V5_LOG='logs/alfworld-kecrl-v5/stage2-cpu20-launch.log'

cd -- "$V5_ROOT"
[[ $(pwd -P) == "$V5_ROOT" && ! -L logs && ! -L logs/alfworld-kecrl-v5 ]]
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set -o noclobber
exec > "$V5_LOG" 2>&1
for path in configs third_party third_party/alfworld-v5-20261216 \
    third_party/alfworld-v5-20261216/sealed-scoring logs/alfworld-kecrl-v5/formal-2026-12-17 \
    "$SCOPE" "$SCOPE/s1"; do
  [[ -d $path && ! -L $path ]]
done
[[ ! -e $SCOPE/score && ! -L $SCOPE/score && ! -e $SCOPE/stage2-seal.json && ! -L $SCOPE/stage2-seal.json ]]

sha256sum --strict --check <<PINS
$FREEZE_SHA  configs/alfworld_kecrl_v5_formal_freeze_2026-12-17.json
$STAGE1_BINDING_SHA  configs/alfworld_kecrl_v5_stage1_binding.json
$STAGE1_SEAL_SHA  $SCOPE/stage1-seal.json
$S1_SHA  $SCOPE/s1/summary.json
$FINAL_MANIFEST_SHA  third_party/alfworld-v5-20261216/sealed-scoring/final-manifest.json
$STAGE2_PERMIT_SHA  $STAGE2_PERMIT
PINS

printf '[%s] Starting Stage 2 for 510 cells on 20 CPU shards\n' "$(date -Is)"
bash scripts/alfworld_v5_formal_fanout.sh stage2 "$FREEZE_SHA" "$STAGE2_PERMIT" "$STAGE2_PERMIT_SHA"
printf '[%s] Stage 2 aggregate seal completed\n' "$(date -Is)"
