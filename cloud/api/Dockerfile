# 基于 CUDA 12.4 + Ubuntu 20.04（glibc 2.31，可用新版依赖，无需降级）
FROM nvidia/cuda:12.4.0-runtime-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# 基础工具 + Python 3.10 + ffmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3-pip git wget ffmpeg \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

RUN python3.10 -m pip install --upgrade pip

# PyTorch 2.4.0 + cu124（官方源）
RUN python3.10 -m pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    --index-url https://download.pytorch.org/whl/cu124

WORKDIR /app

# 复制仓库代码（模型/大文件经 .dockerignore 排除，构建时单独下载）
COPY . /app

# 推理依赖（Ubuntu 20.04 无需降级 numba/llvmlite/soxr）
RUN python3.10 -m pip install -r environment/requirements-inference.txt

# 装包本身 + API 依赖
RUN python3.10 -m pip install --no-deps . \
    && python3.10 -m pip install fastapi "uvicorn[standard]" python-multipart

# 下载模型权重（hf-mirror，5 个文件约 1.45GB）
RUN bash cloud/api/download_models.sh

EXPOSE 8000

# 启动 API（app.py 需在 /app 根目录，COPY 后 cloud/api/app.py 需拷贝到 /app）
RUN cp cloud/api/app.py /app/app.py
CMD ["python3.10", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
