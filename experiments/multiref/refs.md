# 多参考实验 · 参考音频清单

> 核心任务二｜固定 alpha=0.8，delay=2

## 源音频与参考音频

| 角色 | 文件 | 说话人 | 来源 |
|---|---|---|---|
| 源 | `test_waves/azuma_0.wav` | azuma（原仓库示例） | 原仓库 git 历史 |
| ref_A | `test_waves/trump_0.wav` | Trump | 原仓库 git 历史 |
| ref_B | `test_waves/libri_8555_spk8555.wav` | LibriSpeech 说话人 8555 | LibriSpeech test-clean |
| ref_C | `test_waves/libri_121_female.wav` | LibriSpeech 说话人 121（女声） | LibriSpeech test-clean |

> 音频参数：均为 44.1kHz / 16bit 单声道 WAV。时长：azuma ≈ 7.1s、trump ≈ 15.6s、libri_8555 = 4.0s、libri_121 = 4.0s（LibriSpeech 两条裁剪前 4 秒，重采样至 44.1kHz）。

## 说话人独立性验证（CAMPPlus 嵌入两两余弦相似度）

| | src_azuma | refA_trump | refB_8555 | refC_121 |
|---|---|---|---|---|
| src_azuma | 1.000 | 0.101 | 0.126 | 0.078 |
| refA_trump | 0.101 | 1.000 | 0.149 | 0.221 |
| refB_8555 | 0.126 | 0.149 | 1.000 | 0.155 |
| refC_121 | 0.078 | 0.221 | 0.155 | 1.000 |

**所有非对角相似度 < 0.25**，确认 4 条音频是 4 个互不相同的说话人，满足"源与 3 条参考彼此不同人"的约束。

> 选型说明：最初选的 ref_C=libri_61 与 trump 相似度高达 0.571（音色过近，会污染实验），已通过批量扫描 40 个 LibriSpeech 说话人（`batch_select_refs.py`）替换为与 trump 相似度最低的 8555(sim=0.167)、121(sim=0.235)。
