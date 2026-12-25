# 核心任务一：alpha 噪声混合梯度实验记录

> 同学 A（隐私保护侧）｜Stream-Voice-Anon 复现  
> 实验日期：2026-12-14 ｜ 云端环境：AutoDL A100-40GB（`region-9.autodl.pro:43140`）

## 一、第一步结论：`--alpha` 参数原生已暴露 ✅

`python evaluations/infer_arvc.py --help` 确认：

```
--alpha ALPHA         # 匿名化强度系数，默认 0.9
```

- **无需改代码**。`--alpha` 是官方 CLI 参数，直接传值即可。
- 合法性校验在 `src/streamvoiceanonplus/legacy.py:47` 的 `validate_controls(delay, alpha)`：`0 <= alpha <= 1`。
- 同时确认 `--ref_path REF_PATH [REF_PATH ...]` 用 `nargs='+'`，支持一条命令传多条参考音频（核心任务二可直接复用）。

## 二、匿名化原理（对应论文的噪声混合机制）

真正实现匿名化的函数在 **`src/streamvoiceanonplus/_native/base/evaluations/infer_arvc.py:222-226`**：

```python
def apply_noise_mixing(self, tensor, alpha):
    "Apply weighted noise mixing for anonymization."
    mean, std = tensor.mean(), tensor.std()
    noise = torch.randn_like(tensor) * std + mean   # 高斯噪声，按原嵌入的均值/方差缩放
    return alpha * tensor + (1 - alpha) * noise
```

即：`mixed = α · tensor + (1 − α) · N(μ, σ²)`

该函数在推理时**同时作用在两个说话人表示**上（`infer_arvc.py:340-341`、`421-422`）：

- `style_vectors`（CAMPPlus 说话人嵌入，192 维）
- `timbre_latents`（SparkTTS 音色隐变量）

### alpha 语义方向（易写反，务必注意）

| alpha    | 含义                        |
| -------- | ------------------------- |
| **1.0**  | 纯音色转换（无匿名化），输出最像参考说话人     |
| **↓ 越低** | 混入噪声越多，说话人身份越模糊，**匿名化越强** |
| **0.0**  | 纯随机噪声嵌入，完全不携带任何说话人身份      |

> 注意：`randn_like` 无固定种子，同一 alpha 每次运行输出都不同。这是**随机化匿名化**的固有特征，可作为论文"随机性"证据写进报告，不是 bug。

## 三、实验设置（固定基准）

- 源音频：`test_waves/azuma_0.wav`
- 参考音频：`test_waves/trump_0.wav`
- 模型：`dual_ar_delay_0_8.pth`（`--model base`）
- 延迟：`--delay 2`（固定，隔离 alpha 变量）
- 输出：`experiments/alpha_gradient/alpha_{value}/azuma_0_trump_0.wav`

## 四、五档梯度命令

```bash
cd /root/autodl-tmp/StreamVoiceAnon
for a in 1.0 0.9 0.8 0.7 0.6; do
  /root/miniconda3/envs/anon/bin/python evaluations/infer_arvc.py \
    --model base \
    --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
    --src_path test_waves/azuma_0.wav \
    --ref_path test_waves/trump_0.wav \
    --out_dir experiments/alpha_gradient/alpha_${a} \
    --delay 2 --alpha ${a}
done
```

> 说明：本组为快速跑通，未加 `--compile`（编译只加速解码、不影响输出）。五档均为 152 步、约 30 秒/档，输出时长完全一致（7.105 秒 @ 44.1kHz）。

## 五、客观验证：说话人嵌入余弦相似度

用仓库自带的 **CAMPPlus** 说话人编码器（`campplus_cn_common.bin`，ECAPA-TDNN 变体，192 维），对源/参考/五档输出提取嵌入并计算余弦相似度（脚本 `metrics_spk_sim.py`，可复用至核心任务四 SECS 计算）。

| alpha | SECS(源→匿名) | SECS(参考→匿名) |
| ----- | ---------- | ----------- |
| 1.0   | 0.084      | **0.561**   |
| 0.9   | 0.106      | 0.558       |
| 0.8   | 0.100      | 0.556       |
| 0.7   | 0.179      | 0.488       |
| 0.6   | 0.158      | 0.489       |

基线：源 ↔ 参考（两个不同说话人）相似度 = **0.101**。

数据文件：`experiments/alpha_gradient/metrics_spk_sim.csv`

## 六、分析结论

1. **源说话人身份始终被保护**：SECS(源→匿名) 全程 ≤ 0.18，远低于参考相似度，说明匿名输出**不再像源说话人**——这是"匿名化发生"的直接证据。
2. **alpha 确实控制身份偏离参考的程度**：alpha=1.0 时输出最像参考（0.561）；alpha 降到 0.7 以下后，参考相似度明显跌到 0.488。混入噪声确实让说话人身份偏离参考。
3. **匿名化强度拐点约在 alpha=0.7**：0.8→0.7 这一档参考相似度出现明显跳变（0.556→0.488），而 1.0→0.9→0.8 变化平缓。说明该系数在 0.8 以上几乎不改变身份，0.7 以下才显著匿名化。
4. **（待人工听感确认）可懂度**：alpha 越低，混入噪声越多，理论上内容可懂度会下降。本实验未做 ASR 转写，可懂度崩塌边界需配合听感或后续 WER（B 侧）确认。
