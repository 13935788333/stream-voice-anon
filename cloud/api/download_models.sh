#!/usr/bin/env bash
# 下载 Stream-Voice-Anon 预训练权重到 pretrained_checkpoints/（hf-mirror）
set -euo pipefail

REVISION="3684dff8e8706b306e6d1f0217a1f79968bbb966"
BASE="https://hf-mirror.com/Plachta/StreamVoiceAnon/resolve/${REVISION}"

mkdir -p pretrained_checkpoints
cd pretrained_checkpoints

FILES=(
  asr_s2s_bsq_8192_causal_down_whisper.pth
  campplus_cn_common.bin
  dual_ar_delay_0_8.pth
  firefly-gan-vq-fsq-8x1024-21hz-generator.pth
  spark_speaker_encoder.pth
)

for f in "${FILES[@]}"; do
  echo ">> downloading $f"
  wget -c -q "${BASE}/${f}" && echo "   ok $f"
done

echo ">> all models downloaded"
ls -la
