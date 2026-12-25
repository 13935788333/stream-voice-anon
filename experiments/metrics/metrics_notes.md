# 核心任务四 · 指标计算说明（metrics_notes）

> 同学 A（隐私保护侧）｜Stream-Voice-Anon 复现｜2026-12-14

## 一、测试集构造

- 来源：LibriSpeech test-clean，选 8 个说话人 `{1089, 121, 237, 260, 908, 1221, 1284, 1580}`，每人 2 条不同 utterance，每条裁剪前 4 秒、重采样 44.1kHz。
- **约束满足**：8 说话人 ≥ 8，每人 2 条 ≥ 2（可构造 same-speaker trial）。
- **参考说话人 trump 不在测试集内**（仅作匿名化参考），避免"自转换"导致 SECS 虚高。
- 清单：`test_set.csv`（`utt_id, speaker_id, src_wav_path`）。

## 二、匿名化设置

- 参考音频：`test_waves/trump_0.wav`；模型 `dual_ar_delay_0_8.pth`（base）；`delay=2`。
- 每个源音频生成两档：`alpha=0.8`（中度）、`alpha=0.6`（强匿名化），共 16×2 = 32 条匿名音频。
- 机制：`apply_noise_mixing` → `alpha·emb + (1-alpha)·N(μ,σ²)`，作用于 style_vectors + timbre_latents。

## 三、SECS（说话人嵌入余弦相似度）

- 编码器：仓库自带 **CAMPPlus**（`campplus_cn_common.bin`，192 维，ECAPA-TDNN 变体），与任务一/二完全一致。
- 计算：对每条匿名音频，提取嵌入后分别与源音频嵌入、参考音频嵌入求余弦相似度：
  - `secs_src_anon = cos(emb(src), emb(anon))`
  - `secs_ref_anon = cos(emb(ref), emb(anon))`
- 输出：`metrics_secs.csv`。

## 四、EER（等错误率）

### 1. trial 构造规则

EER 用**匿名音频的嵌入**（不是源音频嵌入）构造 trial：

- **Same-speaker trial（正样本）**：同一 `speaker_id` 的**两条不同 `utt_id`** 的匿名音频配对（如 `(spk1089_0, spk1089_1)` 的 alpha=0.8 匿名版）。
- **Diff-speaker trial（负样本）**：不同 `speaker_id` 的匿名音频配对。
- **禁止**：同一条 `utt_id` 的匿名音频与自己配对（trivial same，会人为抬高 same 分数）。

本测试集每档 alpha 得到：n_same = 8（每说话人 1 对 × 8），n_diff = C(8,2)×2×2 = 112。

### 2. 阈值扫描逻辑

1. 对所有 same/diff trial 计算余弦相似度，得到 `same_scores`、`diff_scores`。
2. 取所有分数的排序值作为候选阈值 t，逐个扫描：
   - **FAR**（误接受率）= `P(diff_score ≥ t)`（不同说话人被误判为相同）
   - **FRR**（误拒绝率）= `P(same_score < t)`（相同说话人被误判为不同）
3. **EER** = 使 `(FAR + FRR) / 2` 最小的点，返回对应的 `(EER, threshold)`。

```python
def compute_eer(same_scores, diff_scores):
    best_eer, best_thr = 1.0, 0.0
    for t in sorted(set(same_scores + diff_scores)):
        far = sum(s >= t for s in diff_scores) / len(diff_scores)
        frr = sum(s <  t for s in same_scores) / len(same_scores)
        eer = (far + frr) / 2
        if eer < best_eer:
            best_eer, best_thr = eer, t
    return best_eer, best_thr
```

- 输出：`metrics_eer.csv`（`alpha, n_same, n_diff, EER, threshold`）。

## 五、WER（效用，Whisper base）

- 模型：`openai/whisper-base`（经 `~/.cache/whisper/base.pt` 缓存，curl 直连下载）。
- 计算：源音频转写作 reference，匿名音频转写作 hypothesis，`WER = jiwer.wer(ref, hyp)`。
- 用 librosa 读 16kHz、喂 numpy 数组，绕过 ffmpeg 依赖。
- 输出：`metrics_wer.csv`（`utt_id, alpha, wer`）。

## 六、combined_privacy_utility.csv（join）

以 `(utt_id, alpha)` 为主键，join `metrics_secs.csv`（secs_src_anon, secs_ref_anon）与 `metrics_wer.csv`（wer）：

```
utt_id, speaker_id, alpha, secs_src_anon, secs_ref_anon, wer
```

共 32 行，0 个 NaN/空单元格。

## 七、脚本对应关系

| 用户清单名 | 实际脚本 | 作用 |
|---|---|---|
| `compute_metrics.py` | `cloud/metrics_eval.py` + `cloud/metrics_wer.py` | 隐私指标（SECS+EER）+ 效用指标（WER） |
| — | `cloud/prep_testset.py` | 建测试集 |
| — | `cloud/batch_anon.py` | 批量匿名化 |

> 说明：SECS/EER 与 WER 依赖不同模型（CAMPPlus vs Whisper），故拆成两个脚本分别跑，再由 join 合并。`cloud/compute_metrics.py` 为整合上述流程的统一入口（见脚本文件）。

## 八、EER 趋势的如实说明 ⚠️

- 实测：`alpha=0.8 → EER=0.3884`，`alpha=0.6 → EER=0.3795`。
- 即 **0.6 的 EER 略低于 0.8**，与"alpha 降低 → EER 上升"的朴素预期**不完全一致**。原因（与报告 3.3.4 一致）：
  1. **EER 未达 50% 天花板**：0.388/0.380 仍显著低于 50%，说明说话人验证系统对匿名音频仍保留一定区分能力，只是被大幅削弱。
  2. **trial 规模过小导致方差大**：same trial 仅 8 对，单个 pair 的分数变化即可影响 EER 约 0.125，0.009 的差异落在统计噪声内。
  3. **α=0.6 可能存在过度匿名化**：噪声过强时同一说话人的匿名嵌入更不稳定，same 分数下降，EER 不一定继续上升。
- 更敏感的隐私趋势由 **SECS(参考→匿名)** 体现：0.769（0.8）→ 0.696（0.6），方向正确（alpha 降低、身份更偏离参考）。
