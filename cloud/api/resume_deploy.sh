#!/usr/bin/env bash
# Stream-Voice-Anon 匿名化 API —— 断点续跑部署脚本（幂等，可反复执行）
# 在华为云 GPU ECS 上以 root 执行： bash resume_deploy.sh
# 所有输出同时写入 /root/sva_deploy.log
set -uo pipefail
LOG=/root/sva_deploy.log
exec > >(tee -a "$LOG") 2>&1
echo "================= $(date) deploy resume start ================="

REPO=/root/StreamVoiceAnon
WHEELDIR=/root/wheels
PIP_MIRROR=https://mirrors.aliyun.com/pypi/simple/
TORCH_BASE=https://mirrors.aliyun.com/pytorch-wheels/cu124/

# 1) 仓库
if [ ! -d "$REPO" ]; then
  echo "==> clone repo"
  git clone --depth 1 https://github.com/Plachtaa/StreamVoiceAnon.git "$REPO"
fi
cd "$REPO"

# 2) venv
if [ ! -x venv/bin/python ]; then
  echo "==> create venv"
  (python3.10 -m venv venv || python3 -m venv venv)
fi
# shellcheck disable=SC1091
source venv/bin/activate
python -m pip install -U pip -i "$PIP_MIRROR" || true

# 3) torch / torchvision / torchaudio (cu124)
if ! python -c "import torch,sys; sys.exit(0 if torch.__version__.startswith('2.4') else 1)" 2>/dev/null; then
  echo "==> install torch trio (cu124)"
  mkdir -p "$WHEELDIR"
  for w in \
    torch-2.4.0+cu124-cp310-cp310-linux_x86_64.whl \
    torchvision-0.19.0+cu124-cp310-cp310-linux_x86_64.whl \
    torchaudio-2.4.0+cu124-cp310-cp310-linux_x86_64.whl ; do
    if [ ! -s "$WHEELDIR/$w" ]; then
      wget -c "$TORCH_BASE$w" -O "$WHEELDIR/$w" || echo "WARN: fail $w"
    fi
  done
  # 优先用已下载的本地 wheel，失败再回退 aliyun index
  if ls "$WHEELDIR"/torch-2.4.0*.whl >/dev/null 2>&1; then
    python -m pip install "$WHEELDIR"/torch-2.4.0*.whl "$WHEELDIR"/torchvision-0.19.0*.whl "$WHEELDIR"/torchaudio-2.4.0*.whl \
      || python -m pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url "$TORCH_BASE"
  else
    python -m pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url "$TORCH_BASE"
  fi
fi
python -c "import torch;print('[check] torch', torch.__version__, 'cuda_available=', torch.cuda.is_available())"

# 4) 推理依赖
echo "==> install inference requirements"
python -m pip install -r environment/requirements-inference.txt -i "$PIP_MIRROR" || echo "WARN: some inference deps failed"
python -m pip install --no-deps . || true

# 5) API 依赖
echo "==> install api deps"
python -m pip install fastapi "uvicorn[standard]" python-multipart -i "$PIP_MIRROR"

# 6) 模型权重（约1.45GB，hf-mirror）
echo "==> download model weights"
if [ -f cloud/api/download_models.sh ]; then bash cloud/api/download_models.sh || true
else bash download_models.sh || true; fi
ls -lh pretrained_checkpoints/ 2>/dev/null || true

# 7) 放置 API 主程序
if [ -f cloud/api/app.py ]; then cp cloud/api/app.py ./app.py; fi
echo "==> app.py ready: $(ls -l app.py 2>/dev/null)"

# 8) 启动服务
echo "==> (re)start uvicorn"
pkill -f "uvicorn app:app" 2>/dev/null || true
sleep 1
nohup uvicorn app:app --host 0.0.0.0 --port 8000 > /root/sva_api.log 2>&1 &
sleep 8
echo "==> health check:"
curl -s http://127.0.0.1:8000/health || echo "(curl 未安装或尚未就绪，稍后看 /root/sva_api.log)"
echo ""
echo "================= $(date) deploy resume DONE ================="
echo "日志: /root/sva_deploy.log  |  服务日志: /root/sva_api.log  |  对外: http://<公网IP>:8000"
