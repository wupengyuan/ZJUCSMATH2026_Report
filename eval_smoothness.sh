#!/usr/bin/env bash
set -euo pipefail

: "${DDPM_CKPT:?Set DDPM_CKPT to the DDPM checkpoint path.}"
: "${FM_CKPT:?Set FM_CKPT to the Flow Matching checkpoint path.}"

STEPS="${STEPS:-100,90,80,70,60,50,40,30,20,10,5,1}"
OUTPUT_DIR="${OUTPUT_DIR:-data/eval_action_smoothness_epoch600}"
DEVICE="${DEVICE:-cuda:0}"

python eval_action_smoothness.py \
  --ddpm-checkpoint "${DDPM_CKPT}" \
  --fm-checkpoint "${FM_CKPT}" \
  --steps "${STEPS}" \
  --output-dir "${OUTPUT_DIR}" \
  --device "${DEVICE}" \
  --disable-videos
