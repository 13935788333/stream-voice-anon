#!/usr/bin/env bash
# ============================================================
# 首次推理验证：离线推理 + 模拟流式推理
# 前置：已运行 setup.sh；已放好 test_waves/src_0.wav、ref_A.wav
# 用法：bash run_first_infer.sh
# ============================================================
set -euo pipefail
cd "$HOME/StreamVoiceAnon"

if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate sva; PY=python
else
  source .venv/bin/activate; PY=python
fi

SRC="${1:-test_waves/src_0.wav}"
REF="${2:-test_waves/ref_A.wav}"

echo "==== [1/2] 离线推理（格式基准） ===="
$PY evaluations/infer_arvc.py --model base \
  --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
  --src_path "$SRC" --ref_path "$REF" \
  --out_dir audio_outputs --delay 2 --compile

echo "==== [2/2] 模拟流式推理（chunk-by-chunk） ===="
/usr/bin/time -v $PY evaluations/infer_arvc.py --model base \
  --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
  --src_path "$SRC" --ref_path "$REF" \
  --out_dir audio_outputs_stream --delay 2 --compile \
  --simulate_streaming --decode_chunk_frames 1 2>&1 | tee streaming_log.txt

echo "==== 输出文件 ===="
ls -la audio_outputs/ audio_outputs_stream/ 2>&1
