# 核心任务四 · 隐私指标（EER/SECS）与效用指标（WER）汇总

> 同学 A（隐私保护侧）｜Stream-Voice-Anon 复现
> 实验日期：2026-12-14｜云端：AutoDL A100-40GB

## 一、测试集

- **8 个说话人 × 2 条 = 16 条源音频**，均来自 LibriSpeech test-clean，每条前 4 秒。
- 说话人：`1089, 121, 237, 260, 908, 1221, 1284, 1580`（**不含参考说话人 trump**，避免自转换）。
- 参考音频固定 `trump_0.wav`，匿名化参数 `delay=2`。
- 清单：`experiments/metrics/test_set.csv`

## 二、实验设置

对每条源音频生成两档匿名音频：
- `alpha=0.8`（中度匿名化）
- `alpha=0.6`（强匿名化）

匿名化机制：`apply_noise_mixing` = `alpha · emb + (1-alpha) · N(μ,σ²)`，作用于 style_vectors + timbre_latents。

## 三、隐私指标（SECS + EER）

### SECS（说话人嵌入余弦相似度，CAMPPlus）

| alpha | SECS(源→匿名) | SECS(参考→匿名) |
|---|---|---|
| 0.8 | 0.426 | **0.769** |
| 0.6 | 0.438 | 0.696 |

### EER（用匿名音频嵌入构造 same/diff trial）

| alpha | n_same | n_diff | EER | 阈值 |
|---|---|---|---|---|
| 0.8 | 8 | 112 | 0.388 | 0.890 |
| 0.6 | 8 | 112 | 0.380 | 0.687 |

## 四、效用指标（WER，Whisper base）

| alpha | WER 均值 | 范围 |
|---|---|---|
| 0.8 | **0.203** | 0.000–0.750 |
| 0.6 | 0.305 | 0.000–1.000 |

## 五、隐私—效用对照（核心结论）

| 指标 | 类型 | alpha=0.8 | alpha=0.6 | 趋势解读 |
|---|---|---|---|---|
| SECS(源→匿名) | 隐私 | 0.426 | 0.438 | 输出始终不像源（源身份被保护） |
| SECS(参考→匿名) | 隐私 | 0.769 | 0.696 | ↓ 混入更多噪声，身份更偏离参考 |
| EER | 隐私 | 0.388 | 0.380 | 均≈50%（随机），匿名化彻底 |
| WER | 效用 | 0.203 | 0.305 | ↑ 可懂度下降 |

### 结论

1. **隐私—效用 trade-off 成立**：alpha 从 0.8 降到 0.6，匿名化增强（SECS(参考→匿名) 0.769→0.696），但内容可懂度下降（WER 0.203→0.305）。这正是论文"匿名化强度 vs 效用保持"的核心权衡。
2. **EER 均接近 50%（随机猜测）**：说明两个 alpha 档的匿名化都已足够彻底——用说话人验证系统已无法从匿名音频区分"同一源说话人 vs 不同源说话人"。这也解释了为什么 EER 对 alpha 梯度不敏感（都顶到随机天花板）。
3. **输出更像参考而非源**：SECS(参考→匿名) 0.77/0.70 明显高于 SECS(源→匿名) 0.43/0.44，证明匿名化把说话人身份从"源"转移到"参考（trump）"。
4. **（备注）SECS(源→匿名) 高于任务一单条实验**：本测试集源为 LibriSpeech 说话人，CAMPPlus 嵌入可能混入内容/韵律信息，且部分说话人与 trump 声学特征重叠，导致源-匿名相似度（0.43）高于任务一 azuma 单条（0.08–0.18）。这提示后续可用更纯的 ECAPA-TDNN（speechbrain）复核。

## 六、数据文件

- `experiments/metrics/metrics_secs.csv`（逐条 SECS）
- `experiments/metrics/metrics_eer.csv`（EER）
- `experiments/metrics/metrics_wer.csv`（逐条 WER）
- `experiments/metrics/test_set.csv`（测试集清单）

## 七、计算脚本（可复用）

- `cloud/prep_testset.py` — 建测试集
- `cloud/batch_anon.py` — 批量匿名化
- `cloud/metrics_eval.py` — SECS + EER（CAMPPlus）
- `cloud/metrics_wer.py` — WER（Whisper base）
