# Stream-Voice-Anon 模型运行与部署 README

> 面向对象：需要在本机或云端 GPU 上**复现推理**、**批量生成匿名音频**，并把模型**部署为 HTTP API 服务**的同学 / 评审。
> 更新日期：2026-12-17。命令默认在仓库根目录 `StreamVoiceAnon/` 执行；本项目脚本位于 `cloud/` 与 `cloud/api/`。
> 详细实验数据与结论见 `experiments/`；效用分析材料见 `analysis/`（CSV/表/图）。

---

## 一、介绍

`Stream-Voice-Anon`（Plus v0.2.0）把一个**源说话人**的语音，转换成**参考说话人**的音色，同时通过可控随机化实现**匿名化**。本项目把它封装成：

- **推理能力**：`InferenceWrapper`（Python API）+ `evaluations/infer_arvc.py`（命令行）；
- **服务能力**：FastAPI 服务（`POST /anonymize` 上传音频 → 返回匿名音频），带同源前端页面。

核心参数：

| 参数      | 范围    | 说明                                                                             |
| ------- | ----- | ------------------------------------------------------------------------------ |
| `alpha` | 0 – 1 | **越小匿名化越强**；`1.0` 为纯音色转换（无匿名化），`0.0` ≈ 随机噪声；明显拐点约 `0.7`                        |
| `delay` | 0 – 8 | 流式帧延迟。**演示建议 ≥ 2**；`delay=0` 配 `--compile` 会触发 ~30s JIT 重编译，RTF 飙到 ~4.44，不建议组合 |

> 匿名化是**随机化**的：同一 `alpha` 每次输出都不同（`torch.randn_like` 无固定种子），这是论文"随机性"证据，不是 bug。

---

## 二、环境要求

### 硬件

| 项   | 要求                                                                                |
| --- | --------------------------------------------------------------------------------- |
| GPU | NVIDIA GPU，显存 **≥ 16GB**（权重 1.45GB + 推理 activations/KV-cache 约 4–6GB）             |
| 推荐  | 华为云 T4（`pi2.2xlarge.4`）/ V100-32GB / A100-40GB 均可；本项目实测用 A100-40GB 与华为云 V100-32GB |
| 磁盘  | ≥ 30GB（模型 1.45GB + 依赖 ~8GB + 数据）                                                  |

### 软件

| 项         | 版本                                                    |
| --------- | ----------------------------------------------------- |
| OS        | Ubuntu 20.04 / 22.04（或同代 Linux）                       |
| NVIDIA 驱动 | ≥ 525（支持 CUDA 12.4）                                   |
| Python    | 3.10                                                  |
| PyTorch   | `2.4.0+cu124`（自带 CUDA runtime，**无需单独装 CUDA toolkit**） |
| 其他        | ffmpeg、git、wget                                       |

> **glibc 差异提示**：若系统较旧（glibc 2.23，如部分 AutoDL 镜像），`environment/requirements-inference.txt` 里需降级：
> `numpy==1.23.5, numba==0.56.4, llvmlite==0.39.1, soxr==0.3.7`。
> Ubuntu 20.04（glibc 2.31）及以上**无需降级**。

---

## 三、目录结构（与本 README 相关的文件）

```
StreamVoiceAnon/
├─ app.py                         # ★ FastAPI 服务主程序（/health、/anonymize、托管 /app 前端）
├─ frontend/index.html            # ★ 前端页面（挂载在 /app/）
├─ pretrained_checkpoints/        # ★ 5 个模型权重（约 1.45GB）
├─ test_waves/                    # 参考/测试音频（trump_0.wav、azuma_0.wav 等）
├─ evaluations/infer_arvc.py      # ★ 命令行推理入口
├─ environment/requirements-inference.txt
└─ cloud/
   ├─ setup.sh                    # 通用 Linux 一键环境搭建（conda/venv）
   ├─ run_first_infer.sh          # 首次推理验证（离线 + 流式）
   ├─ batch_anon.py               # ★ 批量生成匿名音频
   ├─ build_from_hf_full.py       # 从 HF parquet 构建测试集（整句，不裁剪）
   ├─ compute_metrics.py          # ★ 统一指标计算（SECS/EER/WER）
   └─ api/                        # ★ API 部署套件
      ├─ app.py                   #   FastAPI 主程序（复制到仓库根目录）
      ├─ deploy.sh                #   裸机一键部署
      ├─ resume_deploy.sh         #   断点续跑/幂等部署
      ├─ Dockerfile / .dockerignore
      ├─ download_models.sh       #   模型权重下载（hf-mirror）
      └─ requirements-api.txt     #   API 额外依赖
```

---

## 四、安装（三选一）

### 方式 A：通用 Linux 一键脚本（conda/venv，推荐做实验）

```bash
bash cloud/setup.sh
# 自动：clone 仓库 → 建 py3.10 环境 → 装 torch2.4.0+cu124 → 装推理依赖 → 验证 CUDA → hf-mirror 下模型
```

### 方式 B：手动

```bash
git clone --depth 1 https://github.com/Plachtaa/StreamVoiceAnon.git
cd StreamVoiceAnon
python3.10 -m venv venv && source venv/bin/activate
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    --index-url https://download.pytorch.org/whl/cu124
pip install -r environment/requirements-inference.txt
pip install --no-deps .
# API 依赖（仅部署服务时需要）
pip install fastapi "uvicorn[standard]" python-multipart
```

### 方式 C：Docker（部署推荐）

```bash
# 1) 装 Docker + NVIDIA Container Toolkit（华为云 GPU ECS 提供脚本）
# 2) 把 cloud/api/ 下 Dockerfile、.dockerignore、download_models.sh、app.py 放到仓库根目录
git clone --depth 1 https://github.com/Plachtaa/StreamVoiceAnon.git && cd StreamVoiceAnon
cp /path/to/cloud/api/{Dockerfile,.dockerignore,download_models.sh,app.py} .
# 3) 构建并运行
docker build -t sva-api .
docker run -d --gpus all -p 8000:8000 --name sva sva-api
```

---

## 五、模型权重（约 1.45GB）

5 个权重需放到 `pretrained_checkpoints/`：

```
dual_ar_delay_0_8.pth                                  # 主匿名化模型
asr_s2s_bsq_8192_causal_down_whisper.pth               # ASR 语义编码
campplus_cn_common.bin                                 # 说话人嵌入（SECS 也用）
firefly-gan-vq-fsq-8x1024-21hz-generator.pth           # 声码器
spark_speaker_encoder.pth                              # 说话人编码
```

推荐用国内镜像下载（约 1.1MB/s）：

```bash
bash cloud/api/download_models.sh
# 或：HF_ENDPOINT=https://hf-mirror.com hf download Plachta/StreamVoiceAnon \
#       --revision 3684dff8e8706b306e6d1f0217a1f79968bbb966 --local-dir pretrained_checkpoints
```

**本组已把 5 个权重上传到魔搭（ModelScope），可直接下载（国内直连、推荐）：**

- 模型主页：<https://www.modelscope.cn/models/L13935788333/stream-voice-anon>
- 命令行下载到 `pretrained_checkpoints/`（任选其一）：

```bash
# 方式一：modelscope SDK（推荐）
pip install modelscope
modelscope download --model L13935788333/stream-voice-anon --local_dir pretrained_checkpoints

# 方式二：git-lfs
git lfs install
git clone https://www.modelscope.cn/L13935788333/stream-voice-anon.git pretrained_checkpoints
```

5 个权重文件（`dual_ar_delay_0_8.pth` / `asr_s2s_bsq_8192_causal_down_whisper.pth` / `campplus_cn_common.bin` / `firefly-gan-vq-fsq-8x1024-21hz-generator.pth` / `spark_speaker_encoder.pth`）均在仓库根目录，下载后直接得到完整 `pretrained_checkpoints/`。

---

## 六、运行推理

### 6.1 命令行单条（离线）

```bash
python evaluations/infer_arvc.py --model base \
  --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
  --src_path test_waves/azuma_0.wav --ref_path test_waves/trump_0.wav \
  --out_dir audio_outputs --delay 2 --compile
```

- 加 `--alpha 0.8` 指定匿名强度（默认 1.0，即纯音色转换）。
- 流式：追加 `--simulate_streaming --decode_chunk_frames 1`。

### 6.2 alpha 梯度

```bash
for a in 1.0 0.9 0.8 0.7 0.6; do
  python evaluations/infer_arvc.py --model base \
    --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
    --src_path test_waves/azuma_0.wav --ref_path test_waves/trump_0.wav \
    --out_dir experiments/alpha_gradient/alpha_${a} --delay 2 --alpha ${a}
done
```

### 6.3 Python API

```python
from streamvoiceanonplus.legacy import InferenceWrapper

w = InferenceWrapper(None, "pretrained_checkpoints/dual_ar_delay_0_8.pth",
                     compile_ar=True, model="base")
w.infer("test_waves/azuma_0.wav", "test_waves/trump_0.wav",
        out_dir="audio_outputs", delay=2, alpha=0.8)
w.close()
```

> `ref` 可传列表（多参考，`concat_mel` 拼接策略）。

### 6.4 批量匿名（本项目用）

```bash
python cloud/batch_anon.py
# 一次加载模型，对 experiments/metrics/test_set.csv 每句生成 alpha=0.8/0.6 两档，
# 参考固定 trump_0.wav，delay=2；输出 experiments/metrics/anonymous_audio/alpha_{a}/{utt}/
```

### 6.5 （可选）指标计算

```bash
python cloud/compute_metrics.py
# 输出 metrics_secs/eer/wer/wer_detail/wer_baseline/combined_privacy_utility.csv
# WER 的 reference = LibriSpeech 官方人工转写，另报 Whisper 源音频基线 WER
# 依赖：CAMPPlus 权重 + whisper base 模型
```

---

## 七、部署为 API 服务（FastAPI）

### 7.1 服务接口

| 方法   | 路径           | 说明                                                                      |
| ---- | ------------ | ----------------------------------------------------------------------- |
| GET  | `/health`    | 健康检查，返回 `status / model_loaded / default_ref / compile / auth_required` |
| POST | `/anonymize` | 上传 `src`（必填）+ `ref`（可选，可多个）+ `alpha` + `delay`，返回 `audio/wav`           |
| GET  | `/`          | 服务信息 JSON                                                               |
| GET  | `/app/`      | 同源前端页面（`frontend/index.html`）                                           |

`POST /anonymize` 参数：

| 字段      | 类型            | 必填  | 默认            | 说明                |
| ------- | ------------- | --- | ------------- | ----------------- |
| `src`   | 文件(multipart) | ✅   | —             | 源音频（wav/flac/mp3） |
| `ref`   | 文件(可多个)       | ❌   | `trump_0.wav` | 参考音频；不传用默认        |
| `alpha` | float         | ❌   | 0.8           | [0,1]，越小匿名化越强     |
| `delay` | int           | ❌   | 2             | [0,8]             |

成功返回 `audio/wav` 二进制；错误返回 JSON `{"detail": "..."}`（400 参数越界 / 503 模型未加载 / 500 推理失败）。

### 7.2 裸机一键部署

```bash
scp cloud/api/app.py cloud/api/deploy.sh cloud/api/download_models.sh root@<EIP>:/root/
ssh root@<EIP>
chmod +x deploy.sh download_models.sh && bash deploy.sh
```

`deploy.sh` 自动完成 8 步：clone → venv → torch cu124 → 推理依赖 → API 依赖 → 下模型 → 放 app.py → `nohup uvicorn` 启动并健康检查。日志：`/root/sva_api.log`。

> 若中途失败，可反复执行**幂等**脚本 `bash cloud/api/resume_deploy.sh`（自动跳过已完成步骤、断点续传 wheel/模型）。

### 7.3 手动启动

```bash
# 在仓库根目录（app.py 与 frontend/ 同级）
uvicorn app:app --host 0.0.0.0 --port 8000
```

### 7.4 systemd 托管（开机自启 + 崩溃重启，生产/演示推荐）

`/etc/systemd/system/sva-api.service`：

```ini
[Unit]
Description=Stream-Voice-Anon API
After=network.target

[Service]
Type=simple
WorkingDirectory=/root/StreamVoiceAnon
Environment=COMPILE=1
Environment=WARMUP=1
ExecStart=/root/StreamVoiceAnon/venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

API Key 用 drop-in 注入（避免写进主 unit）：

```bash
mkdir -p /etc/systemd/system/sva-api.service.d
printf '[Service]\nEnvironment=API_KEY=your-api-key\n' \
  > /etc/systemd/system/sva-api.service.d/apikey.conf
systemctl daemon-reload
systemctl enable --now sva-api
systemctl status sva-api --no-pager
```

### 7.5 环境变量

| 变量            | 默认                                             | 说明                                                                |
| ------------- | ---------------------------------------------- | ----------------------------------------------------------------- |
| `CKPT_PATH`   | `pretrained_checkpoints/dual_ar_delay_0_8.pth` | 主模型路径                                                             |
| `DEFAULT_REF` | `test_waves/trump_0.wav`                       | 未上传 ref 时的默认参考                                                    |
| `COMPILE`     | `1`                                            | 是否 `torch.compile`（开启后 RTF 1.40→0.162，约 8.6×）                     |
| `WARMUP`      | `1`                                            | 启动时预热一次，触发 JIT（首次约 30s，之后秒回）                                      |
| `API_KEY`     | 空                                              | 若设置，`/anonymize` 需请求头 `X-API-Key` 匹配，否则 401；`/health`、`/app/` 不鉴权 |

---

## 八、验证（curl）

```bash
# 健康检查
curl http://<EIP>:8000/health

# 匿名化（默认参考，alpha=0.8）
curl -X POST http://<EIP>:8000/anonymize \
  -H "X-API-Key: your-api-key" \
  -F "src=@azuma_0.wav" -F "alpha=0.8" -F "delay=2" -o anon.wav

# 自定义/多参考
curl -X POST http://<EIP>:8000/anonymize \
  -H "X-API-Key: your-api-key" \
  -F "src=@my_src.wav" \
  -F "ref=@ref_A.wav" -F "ref=@ref_B.wav" \
  -F "alpha=0.6" -F "delay=2" -o anon.wav
```

浏览器访问 `http://<EIP>:8000/app/` 可用前端页面（内置 API Token 输入框，演示默认预填）。

---

## 九、网络与安全

- **安全组入方向**放行：`22`（SSH，建议限自己 IP）、`8000`（API，演示可 0.0.0.0/0）。
- `CORS` 为 `allow_origins=["*"]`（不使用 Cookie/凭证）。
- **`X-API-Key` 鉴权**仅保护 `/anonymize`，Key 由环境变量 `API_KEY` 配置。
- 当前为**演示环境**：无文件大小限制、无并发锁——建议上传 ≤30s WAV、一次一个请求；演示后**关闭或限制 8000 端口**。

---

## 十、常见问题（FAQ）

| 现象                              | 原因 / 处理                                                                  |
| ------------------------------- | ------------------------------------------------------------------------ |
| 首次请求很慢（~30s）                    | `torch.compile` 触发 JIT；`WARMUP=1` 已在启动时预热，后续请求秒回                         |
| `delay=0` 每次都要 ~30s             | delay=0 改变 KV-cache shape 导致 compile 缓存失效，**不要与 compile 组合**，演示用 delay≥2 |
| 输出每次都不一样                        | 匿名化是随机化的（无固定种子），正常现象                                                     |
| 匿名化太弱/太强                        | 调 `alpha`：越小越强；`1.0` 无匿名化，`0.0` ≈ 噪声                                     |
| 显存不足                            | 确认 GPU ≥16GB；同实例并发多请求时串行化                                                |
| 多参考返回 500                       | 前端/文档改为单参考，或检查后端 `concat_mel` 多参考拼接                                      |
| `import streamvoiceanonplus` 失败 | 需在仓库根目录且执行过 `pip install --no-deps .`                                    |
| 依赖装不上（numba/llvmlite 报错）        | 旧 glibc 系统按第二节降级；或直接用 Ubuntu 20.04 / Docker                              |
| 服务起不来                           | 看 `/root/sva_api.log`（裸机）或 `docker logs -f sva`（Docker）                  |

---

## 附：最小可用清单（TL;DR）

```bash
# 1) 环境
bash cloud/setup.sh                          # 或手动/ Docker
# 2) 模型
bash cloud/api/download_models.sh            # 5 个权重 → pretrained_checkpoints/
# 3) 试跑一条
python evaluations/infer_arvc.py --model base \
  --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
  --src_path test_waves/azuma_0.wav --ref_path test_waves/trump_0.wav \
  --out_dir audio_outputs --delay 2 --alpha 0.8 --compile
# 4) 部署服务
cp cloud/api/app.py . && API_KEY=your-api-key \
  uvicorn app:app --host 0.0.0.0 --port 8000
# 5) 验证
curl http://127.0.0.1:8000/health
```
