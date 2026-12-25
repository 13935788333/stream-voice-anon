# 多参考匿名化 · 实现与实验记录

> 核心任务二｜同学 A（隐私保护侧）｜Stream-Voice-Anon 复现  
> 实验日期：2026-12-14｜云端：AutoDL A100-40GB

## 一、多参考在代码里的真实处理逻辑

### 1. 入口与参数

- CLI `--ref_path` 用 `nargs='+'`（`legacy.py:113`），**原生支持一条命令传多条参考音频**，无需改代码。
- `process_ref_paths`（`_native/base/evaluations/infer_arvc.py:228`）把 `ref_path` 归一化为列表。

### 2. 组合策略：`spk_emb_collate_type`（两种）

多参考如何合成说话人表示，由 `spk_emb_collate_type` 决定，代码位置 `infer_arvc.py:278-306`（`infer` 内）与 `infer_arvc.py:383-408`（`calculate_prompt` 内）：

| 策略                   | 实现                                                                                             | 说明                     |
| -------------------- | ---------------------------------------------------------------------------------------------- | ---------------------- |
| **`concat_mel`（默认）** | 把多条参考**先拼接成一段长音频**，再一次性送入 CAMPPlus/SparkTTS 编码器，得到**一个**混合的 `style_vectors` + `timbre_latents` | 并非"逐条提取再平均"，而是"拼接后提嵌入" |
| **`avg`**            | 对每条参考**分别**提取嵌入，再 `torch.mean(torch.stack(...))` 平均                                            | 论文里更直观的"平均多说话人"        |

关键代码（`infer_arvc.py`）：

```python
if spk_emb_collate_type == "avg" and len(ref_wav_list) > 1:
    # 分别提取 -> torch.mean 平均
    ...
    style_vectors = torch.mean(torch.stack(style_vectors_list, dim=0), dim=0)
    timbre_latents = torch.mean(torch.stack(timbre_latents_list, dim=0), dim=0)
else:
    # concat_mel: 先拼接再提取一个嵌入
    ref_wav = np.concatenate(ref_wav_list)
    ...
    style_vectors = self.calculate_style_vec(ref_wav_16k_tensor, ref_wave_lens_16k)
```

### 3. 重要发现：CLI 未暴露该开关

`legacy.py:129` **硬编码 `'concat_mel'`**：

```python
references_for_model(args.model, args.ref_path, args.ref_crop_lengths, 'concat_mel')
```

即命令行多参考**固定走 concat_mel（拼接）策略**。`avg` 策略只存在于 Python API 层（`InferenceWrapper.infer(..., spk_emb_collate_type="avg")`）。本实验直接使用默认 `concat_mel`，未改代码。

## 二、随机性处理

任务一已确认 `apply_noise_mixing` 里的 `torch.randn_like` 无固定种子，同一配置每次输出不同。本实验采用**方案 A：每配置跑 3 次，SECS 取均值 ± 标准差**，不做种子固定（保留"随机化匿名化"的论文特征）。

## 三、实验命令（固定 alpha=0.8，delay=2）

```bash
cd /root/autodl-tmp/StreamVoiceAnon

# 3.1 单参考（对照组），跑 3 次
for i in 1 2 3; do
  python evaluations/infer_arvc.py --model base \
    --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
    --src_path test_waves/azuma_0.wav \
    --ref_path test_waves/trump_0.wav \
    --out_dir experiments/multiref/single_ref_alpha0.8/run_${i} \
    --delay 2 --alpha 0.8
done

# 3.2 多参考（实验组），跑 3 次
for i in 1 2 3; do
  python evaluations/infer_arvc.py --model base \
    --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
    --src_path test_waves/azuma_0.wav \
    --ref_path test_waves/trump_0.wav test_waves/libri_8555_spk8555.wav test_waves/libri_121_female.wav \
    --out_dir experiments/multiref/multi_ref_alpha0.8/run_${i} \
    --delay 2 --alpha 0.8
done
```

## 四、SECS 结果（3 次 mean ± std）

| 指标                  | 单参考（refA）         | 多参考（refA+B+C） |
| ------------------- | ----------------- | ------------- |
| SECS(源→输出)          | 0.151 ± 0.018     | 0.113 ± 0.062 |
| SECS(refA/trump→输出) | **0.607 ± 0.008** | 0.313 ± 0.047 |
| SECS(refB/8555→输出)  | 0.075 ± 0.006     | 0.199 ± 0.059 |
| SECS(refC/121→输出)   | 0.071 ± 0.026     | 0.425 ± 0.022 |
| **max(参考相似度)**      | **0.607**         | **0.425**     |

数据文件：`experiments/multiref/metrics_multiref.csv`

## 五、结论

1. **多参考确实增强了匿名化**：max(参考相似度) 从单参考的 0.607 降到多参考的 0.425，输出不再偏向任何一个单一参考说话人。
2. **源身份始终被保护**：两种配置下 SECS(源→输出) 都保持低位（0.151 / 0.113），远低于参考相似度。
3. **concat_mel 策略的副作用**：多参考输出对 refC（女声 121）的相似度最高（0.425），说明"拼接后提嵌入"的混合结果并非均匀分布，而是更偏向拼接序列中声学特征更突出的说话人。这是 concat_mel 策略的固有特性，可作为"策略分析"写进报告。
4. **（可扩展）**：如需更均匀的混合，可改用 `avg` 策略（Python API 层，或给 CLI 增加 `--spk_emb_collate_type` 参数），作为对论文中"多参考平均"策略的补充对照。
