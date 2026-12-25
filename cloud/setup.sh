#!/usr/bin/env bash
# ============================================================
# StreamVoiceAnon 云端一键环境搭建（Linux + NVIDIA CUDA GPU）
# 适用：AutoDL / 阿里云 / 腾讯云 / Colab 等 Linux GPU 实例
# 用法：bash setup.sh
# ============================================================
set -euo pipefail

echo "==== [1/6] 克隆仓库 ===="
REPO_DIR="$HOME/StreamVoiceAnon"
if [ ! -d "$REPO_DIR" ]; then
  # 优先直连；失败则走 gh-proxy 镜像
  git clone --depth 1 https://github.com/Plachtaa/StreamVoiceAnon.git "$REPO_DIR" 2>/dev/null \
    || git clone --depth 1 https://gh-proxy.com/https://github.com/Plachtaa/StreamVoiceAnon.git "$REPO_DIR"
fi
cd "$REPO_DIR"

echo "==== [2/6] 创建 Python 3.10 环境 ===="
if command -v conda >/dev/null 2>&1; then
  conda create -n sva python=3.10 -y
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate sva
  PY=python
else
  python3.10 -m venv .venv
  source .venv/bin/activate
  PY=python
fi

echo "==== [3/6] 安装 PyTorch (cu124) ===="
$PY -m pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
  --index-url https://download.pytorch.org/whl/cu124

echo "==== [4/6] 安装其余依赖并本地安装 ===="
$PY -m pip install -r environment/requirements-inference.txt
$PY -m pip install --no-deps .

echo "==== [5/6] 验证 CUDA ===="
$PY -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0), '| CUDA:', torch.version.cuda)"

echo "==== [6/6] 下载预训练模型（走 hf-mirror 加速） ===="
$PY -m pip install -q "huggingface_hub[cli]"
export HF_ENDPOINT=https://hf-mirror.com
hf download Plachta/StreamVoiceAnon \
  --revision 3684dff8e8706b306e6d1f0217a1f79968bbb966 \
  --local-dir pretrained_checkpoints

echo "==== 完成 ===="
echo "确认 pretrained_checkpoints/ 下含 dual_ar_delay_0_8.pth + 4 个共享组件："
ls -1 pretrained_checkpoints/
