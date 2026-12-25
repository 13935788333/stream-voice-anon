#!/usr/bin/env bash
# 华为云 ECS 一键部署脚本（裸机方案，无需 Docker）
# 用法：在已装好 NVIDIA 驱动 + CUDA 12.x 的 GPU ECS 上，以 root 执行：
#   bash deploy.sh
set -euo pipefail

echo "==> 1/8 克隆仓库"
cd /root
if [ ! -d StreamVoiceAnon ]; then
  git clone --depth 1 https://github.com/Plachtaa/StreamVoiceAnon.git
fi
cd StreamVoiceAnon

echo "==> 2/8 创建 Python 虚拟环境（py3.10）"
if [ ! -d venv ]; then
  python3.10 -m venv venv || python3 -m venv venv
fi
source venv/bin/activate
pip install --upgrade pip -i https://pypi.org/simple

echo "==> 3/8 安装 PyTorch 2.4.0 + cu124"
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
  --index-url https://download.pytorch.org/whl/cu124

echo "==> 4/8 安装推理依赖"
pip install -r environment/requirements-inference.txt -i https://pypi.org/simple
pip install --no-deps .

echo "==> 5/8 安装 API 依赖"
pip install fastapi "uvicorn[standard]" python-multipart -i https://pypi.org/simple

echo "==> 6/8 下载模型权重（hf-mirror，约 1.45GB）"
bash cloud/api/download_models.sh || bash download_models.sh

echo "==> 7/8 放置 API 主程序"
cp cloud/api/app.py ./app.py

echo "==> 8/8 启动服务（后台）"
nohup uvicorn app:app --host 0.0.0.0 --port 8000 > /root/sva_api.log 2>&1 &
sleep 5
echo "部署完成，健康检查："
curl -s http://127.0.0.1:8000/health || echo "（curl 未装或服务未就绪，查看 /root/sva_api.log）"
echo ""
echo "日志：/root/sva_api.log"
echo "对外访问：http://<ECS公网IP>:8000"
