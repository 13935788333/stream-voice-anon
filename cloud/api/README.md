# Stream-Voice-Anon 华为云部署文档

> 目标：把匿名化推理部署为 HTTP API 服务（POST 音频 → 返回匿名音频）
> 更新：2026-12-16

---

## 一、实例选型（推荐）

**推理加速型 Pi2（NVIDIA Tesla T4，16GB 显存）** —— 华为云官方定位就是"轻量推理 + 高校教学实验"，与本项目完美匹配。

| 项 | 推荐配置 |
|---|---|
| 规格 | `pi2.2xlarge.4`（8 vCPU / 32 GiB / 1×Tesla T4 / 16GB 显存） |
| 镜像 | Ubuntu 22.04（或 20.04）64bit |
| 系统盘 | 通用型 SSD 100GB（模型 1.5GB + 依赖 ~8GB，够用） |
| 计费 | 按需约 ¥12/小时（演示几小时，用完关机即可，成本可控） |

> 显存核算：模型权重 1.45GB + 推理时 activations/KV-cache，约 4–6GB，**T4 16GB 富余**。
> 若控制台 Pi2 无货，备选 `P2s`（V100 16GB，`p2s.2xlarge.8`）或 `P2v`（V100 16GB）。

## 二、开通实例

1. 登录华为云控制台 → 弹性云服务器 ECS → 购买 ECS。
2. 计费模式选**按需计费**（演示用途，用完释放省钱）。
3. 规格选 **GPU 加速型 → 推理加速型 Pi2 → pi2.2xlarge.4**。
4. 镜像选 **Ubuntu 22.04**；系统盘 100GB SSD。
5. 购买 **弹性公网 IP（EIP）**，带宽按需（测试用 10–20 Mbit/s 即可）。
6. 创建后，在 ECS 详情页"显卡"处**安装 Tesla 驱动**（华为云提供一键安装，选 ≥525 版本，支持 CUDA 12.4）。

> 说明：PyTorch cu124 wheel 自带 CUDA runtime，**只需装 NVIDIA 驱动 ≥525，无需单独装 CUDA toolkit**。

## 三、安全组配置

在安全组入方向规则放行：

| 协议 | 端口 | 来源 | 用途 |
|---|---|---|---|
| TCP | 22 | 你的 IP/32（或 0.0.0.0/0） | SSH 登录 |
| TCP | 8000 | 0.0.0.0/0 | API 访问 |

## 四、部署（两种方案，任选）

### 方案 A：裸机一键脚本（推荐，最简单）

把本目录的 `app.py`、`deploy.sh`、`download_models.sh` 上传到 ECS（scp 或直接粘贴），然后：

```bash
scp cloud/api/app.py cloud/api/deploy.sh cloud/api/download_models.sh root@<EIP>:/root/
ssh root@<EIP>
chmod +x deploy.sh download_models.sh
bash deploy.sh
```

脚本自动完成：clone 仓库 → 建 venv → 装 PyTorch cu124 + 依赖 + API 依赖 → 下载模型 → 启动 uvicorn。

### 方案 B：Docker

```bash
# 1. 装 Docker + NVIDIA Container Toolkit（华为云 GPU ECS 有脚本）
# 2. clone 仓库，把 cloud/api/ 下的 Dockerfile、.dockerignore、download_models.sh、app.py 放到仓库根目录
git clone --depth 1 https://github.com/Plachtaa/StreamVoiceAnon.git
cd StreamVoiceAnon
cp /path/to/cloud/api/{Dockerfile,.dockerignore,download_models.sh} .
cp /path/to/cloud/api/app.py .

# 3. 构建 + 运行
docker build -t sva-api .
docker run -d --gpus all -p 8000:8000 --name sva sva-api
```

## 五、API 验证

```bash
# 健康检查
curl http://<EIP>:8000/health

# 匿名化（上传 src 音频，用默认参考 trump_0.wav，alpha=0.8）
curl -X POST http://<EIP>:8000/anonymize \
  -F "src=@azuma_0.wav" -F "alpha=0.8" -F "delay=2" \
  -o anon.wav

# 指定自定义参考 + 多参考（可传多个 ref）
curl -X POST http://<EIP>:8000/anonymize \
  -F "src=@my_src.wav" \
  -F "ref=@ref_A.wav" -F "ref=@ref_B.wav" \
  -F "alpha=0.6" -F "delay=2" \
  -o anon.wav
```

接口说明：

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `src` | 文件 | ✅ | 源音频（wav/flac/mp3） |
| `ref` | 文件（可多个） | ❌ | 参考音频；不传则用默认 `trump_0.wav` |
| `alpha` | float | ❌ | 匿名化强度，默认 0.8，范围 [0,1]，越小匿名化越强 |
| `delay` | int | ❌ | 帧延迟，默认 2，范围 [0,8] |

返回：`audio/wav` 匿名音频。

## 六、成本与注意事项

- **按需 Pi2 约 ¥12/小时**；演示/测试几小时约几十元，**用完务必「关机」或「释放」实例**（关机不收费算力，释放彻底停止计费）。
- 首次请求会触发 torch.compile（若未预热），慢约 30s；`deploy.sh` 已带预热（warmup），后续请求秒回。
- `alpha` 语义：越小匿名化越强（α=1.0 是纯音色转换）。
- 日志：裸机方案见 `/root/sva_api.log`；Docker 方案 `docker logs -f sva`。

## 附：本目录文件清单

| 文件 | 作用 |
|---|---|
| `app.py` | FastAPI 主程序（/health、/anonymize） |
| `deploy.sh` | 裸机一键部署 |
| `Dockerfile` + `.dockerignore` | Docker 构建 |
| `download_models.sh` | 模型权重下载（hf-mirror） |
| `requirements-api.txt` | API 额外依赖 |
