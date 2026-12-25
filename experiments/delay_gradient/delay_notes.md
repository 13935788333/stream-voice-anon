# 延迟配置实验 · 记录

> 核心任务三｜同学 A（隐私保护侧）｜Stream-Voice-Anon 复现  
> 实验日期：2026-12-14｜云端：AutoDL A100-40GB

## 一、delay 合法取值范围

`legacy.py:47` 的 `validate_controls`：

```python
def validate_controls(delay, alpha):
    if delay is not None and delay not in range(9):
        raise ValueError('delay must be between 0 and 8 frames')
    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be between 0 and 1')
```

- **delay 合法值：0–8 的整数**（`range(9)`），即 {0,1,2,3,4,5,6,7,8}。
- 论文提到的"1–8 tokens 帧延迟"，仓库实际下限为 0（无延迟）。本实验取 **0 / 2 / 4** 三个代表值。

## 二、checkpoint 与 delay 的匹配

- 使用 `dual_ar_delay_0_8.pth`（`--model base`），文件名里的 `delay_0_8` 表示该权重在 delay 0–8 范围内训练，因此 `--delay 0/2/4` 均在训练分布内。
- 更底层的模型配置 `firefly_arvc_bsq_8192_delay0_8.yaml`（runtime 自动加载）也确认是 delay 0–8 的训练配置。

## 三、实验命令

固定：源 `azuma_0.wav`、参考 `trump_0.wav`、`alpha=0.8`、`dual_ar_delay_0_8.pth`，只变 `--delay`。

```bash
cd /root/autodl-tmp/StreamVoiceAnon

# 离线推理（无 compile），delay=0/2/4
python measure_delay.py              # 计时脚本，内部调用 InferenceWrapper.infer

# 离线推理（compile），delay=0/2/4
python measure_delay.py --compile

# 流式模拟（decode_chunk_frames=1），delay=2/4/0
python measure_stream.py             # monkey-patch process_one_chunk 计时
```

> 本实验用自写计时脚本 `measure_delay.py` / `measure_stream.py` 精确区分"模型加载"与"纯推理"，并直接调用 `InferenceWrapper`（`model='base'`）。

## 四、RTF 测量方法与结果

RTF（Real-Time Factor）= 纯推理耗时 / 音频时长（7.105 s）。

| delay | RTF（无 compile） | RTF（compile） | 备注                |
| ----- | -------------- | ------------ | ----------------- |
| 0     | 1.855          | 4.439*       | *含每次 ~30s JIT 重编译 |
| 2     | 1.401          | **0.162**    | 编译缓存命中            |
| 4     | 1.390          | **0.162**    | 编译缓存命中            |

关键结论：

1. **`torch.compile` 加速显著**：RTF 从 ~1.40 降到 0.162（约 8.6×），**快于实时 6 倍**（7.105s 音频推理仅 ~1.15s）。
2. **无 compile 时 RTF > 1**（比实时慢 1.4–1.9×），因此论文默认需要 `--compile` 才能满足实时要求。
3. **delay=0 的边界坑（重要发现）**：在 compile 模式下，delay=0 每次推理都会触发 ~30s 的 JIT 重编译（两次实测均如此），因为 delay=0 改变了 AR 解码的 KV-cache/注意力 shape，导致 torch.compile 缓存 miss。delay≥2 则缓存命中、RTF 稳定在 0.162。**这是"延迟配置边界"的直接证据**：delay=0 不适合与 compile 组合使用。

## 五、流式行为

| delay | chunk 数 | 首包耗时      | 平均 chunk | 理论首包延迟   |
| ----- | ------- | --------- | -------- | -------- |
| 0     | 154     | 25463 ms* | 226 ms   | 0 ms     |
| 2     | 154     | 170 ms    | 249 ms   | 92.9 ms  |
| 4     | 154     | 26 ms     | 225 ms   | 185.8 ms |

- chunk 数固定 154（由 `src 长度 / (SAMPLES_PER_FRAME × decode_chunk_frames)` 决定，与 delay 无关）。
- 理论首包延迟 = delay × 单帧时长（2048/44100 ≈ 46.4ms）→ 0 / 92.9 / 185.8 ms，delay 越大首包延迟越高。
- `*delay=0` 首包 25.5s 仍是 compile 重编译所致，非真实流式延迟。
- 稳态 chunk 处理 ~225–249ms/chunk（与 delay 无关），说明 delay 主要影响首包延迟与编译行为，不影响稳态吞吐。

## 六、RTF 测量方法说明

- **区分加载与推理**：`InferenceWrapper.__init__` 加载模型（含 sha256 校验，约 28s 无 compile / 19s compile），`infer()` 才是纯推理。RTF 只用 `infer()` 计时，避免模型加载虚高。
- **compile 首次开销**：首次 `--compile` 会触发 JIT 编译，delay=0 更是每次重编译；测 RTF 时应取"缓存命中后"的稳定值（delay 2/4 的 0.162）。
- **无 compile vs compile**：两者都测了，便于报告"优化前/优化后"RTF。
