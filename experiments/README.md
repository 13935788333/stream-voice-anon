# 复现命令与配置汇总（README）

> Stream-Voice-Anon 复现 · 全部运行命令与关键配置，保证评分老师可复现
> 云端：AutoDL A100-40GB / CUDA 12.4 / Ubuntu 16.04 / conda 环境 `anon`（py3.10）
> 各实验详细记录见对应子目录的 `*.md`

---

## 0. 环境搭建（一次性）

```bash
# 仓库（云端直连 GitHub）
git clone --depth 1 https://github.com/Plachtaa/StreamVoiceAnon.git
cd StreamVoiceAnon

# conda 环境 py3.10（复用已有 anon 环境）
conda create -n anon python=3.10 -y && conda activate anon

# PyTorch 2.4.0 + cu124（官方 wheel 手动装，国内镜像失效）
wget https://download.pytorch.org/whl/cu124/torch-2.4.0%2Bcu124-cp310-cp310-linux_x86_64.whl
wget https://download.pytorch.org/whl/cu124/torchvision-0.19.0%2Bcu124-cp310-cp310-linux_x86_64.whl
wget https://download.pytorch.org/whl/cu124/torchaudio-2.4.0%2Bcu124-cp310-cp310-linux_x86_64.whl
pip install torch-*.whl torchvision-*.whl torchaudio-*.whl -i https://pypi.org/simple

# 依赖（glibc 2.23 需降级 numba/llvmlite/soxr/numpy）
# 已改好：numpy==1.23.5, numba==0.56.4, llvmlite==0.39.1, soxr==0.3.7
pip install -r environment/requirements-inference.txt -i https://pypi.org/simple
pip install --no-deps .

# 模型（hf-mirror，5 个权重共 1.45GB → pretrained_checkpoints/）
# speech_tokenizer / style_encoder(campplus) / firefly / timbre_encoder / dual_ar_delay_0_8.pth
```

## 1. 首次推理（离线 + 流式，格式基准）

```bash
# 离线
python evaluations/infer_arvc.py --model base \
  --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
  --src_path test_waves/azuma_0.wav --ref_path test_waves/trump_0.wav \
  --out_dir audio_outputs --delay 2 --compile

# 流式模拟（chunk-by-chunk）
python evaluations/infer_arvc.py --model base \
  --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
  --src_path test_waves/azuma_0.wav --ref_path test_waves/trump_0.wav \
  --out_dir audio_outputs_stream --delay 2 --compile \
  --simulate_streaming --decode_chunk_frames 1
```

## 2. alpha 梯度实验（核心任务一）

固定源 azuma_0、参考 trump_0、delay=2，五档 alpha：

```bash
for a in 1.0 0.9 0.8 0.7 0.6; do
  python evaluations/infer_arvc.py --model base \
    --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
    --src_path test_waves/azuma_0.wav --ref_path test_waves/trump_0.wav \
    --out_dir experiments/alpha_gradient/alpha_${a} --delay 2 --alpha ${a}
done
```

- 客观验证：`python metrics_spk_sim.py`（CAMPPlus 嵌入余弦相似度）→ `metrics_spk_sim.csv`
- 详见 `experiments/alpha_gradient/alpha_config.md`

## 3. 多参考实验（核心任务二）

固定 alpha=0.8，单参考 vs 多参考各 3 次（随机性处理：3 次平均）：

```bash
# 单参考（对照组）
for i in 1 2 3; do
  python evaluations/infer_arvc.py --model base \
    --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
    --src_path test_waves/azuma_0.wav --ref_path test_waves/trump_0.wav \
    --out_dir experiments/multiref/single_ref_alpha0.8/run_${i} --delay 2 --alpha 0.8
done

# 多参考（实验组，nargs='+' 直接传 3 条）
for i in 1 2 3; do
  python evaluations/infer_arvc.py --model base \
    --checkpoint_path pretrained_checkpoints/dual_ar_delay_0_8.pth \
    --src_path test_waves/azuma_0.wav \
    --ref_path test_waves/trump_0.wav test_waves/libri_8555_spk8555.wav test_waves/libri_121_female.wav \
    --out_dir experiments/multiref/multi_ref_alpha0.8/run_${i} --delay 2 --alpha 0.8
done
```

- 参考音频准备：`python prep_refs.py`；独立性验证：`python verify_refs.py`
- SECS：`python metrics_multiref.py` → `metrics_multiref.csv`
- 详见 `experiments/multiref/multiref_implementation.md`、`refs.md`

## 4. delay 实验（核心任务三）

固定 alpha=0.8，delay=0/2/4，测 RTF + 流式行为：

```bash
python measure_delay.py              # 无 compile，delay 0/2/4，测纯推理 RTF
python measure_delay.py --compile    # compile 版（delay=0 会每次重编译）
python measure_stream.py             # 流式，monkey-patch 测首包/chunk 耗时
```

- RTF：`delay_rtf.csv`；听感：`delay_listening.md`；说明：`delay_notes.md`

## 5. 指标计算（核心任务四：SECS/EER/WER）

```bash
# 建测试集（8 说话人 × 2 条）
python prep_testset.py                      # → experiments/metrics/test_set.csv

# 批量匿名化（16 源 × alpha 0.8/0.6 = 32 条）
python batch_anon.py                        # → experiments/metrics/anonymous_audio/

# 隐私指标（SECS + EER，CAMPPlus）
python metrics_eval.py                      # → metrics_secs.csv + metrics_eer.csv

# 效用指标（WER，Whisper base；tiktoken 0.7.0，base.pt curl 直连下载）
python metrics_wer.py                       # → metrics_wer.csv

# 一键整合入口（等价于上面两步 + join）
python compute_metrics.py                   # → 全部 4 个 CSV 含 combined_privacy_utility.csv
```

- trial 构造规则 / EER 阈值扫描 / WER 管线详见 `experiments/metrics/metrics_notes.md`

## 6. 关键结论速览

| 实验 | 关键结论 |
|---|---|
| alpha 梯度 | SECS(参考→匿名) 0.561(α1.0)→0.489(α0.6)，拐点 α≈0.7；源相似度始终低位 |
| 多参考 | max(参考相似度) 0.607→0.425（降幅约 30%），concat_mel 偏向女声 |
| delay | RTF 无 compile 1.39–1.86，compile 后 0.162（快于实时 6×）；delay=0 会重编译 |
| 指标 | SECS_ref 0.769→0.696、WER 0.203→0.305（隐私↑效用↓）；EER 0.388/0.380 未达 50% 天花板 |

---

> 完整踩坑与边界分析见 `HANDOFF_TO_B.md` 与各实验目录 `*.md`。
