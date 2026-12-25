#!/usr/bin/env python
"""准备 3 条不同说话人的参考音频（核心任务二）。

- ref_A: test_waves/trump_0.wav（原仓库示例，Trump）
- ref_B: LibriSpeech test-clean 说话人 8555（与 trump 相似度最低 0.167）
- ref_C: LibriSpeech test-clean 说话人 121（女声，与 trump 相似度 0.235）
重采样到 44.1kHz，裁剪前 4 秒，输出到 test_waves/。
"""
import glob
import os
import librosa
import soundfile as sf

OUT_DIR = "/root/autodl-tmp/StreamVoiceAnon/test_waves"
TARGET_SR = 44100
CROP = 4.0
SPEAKERS = {"8555": "spk8555", "121": "female"}

for spk, gender in SPEAKERS.items():
    files = sorted(glob.glob(
        f"/root/autodl-tmp/data/LibriSpeech/test-clean/{spk}/*/*.flac"))
    if not files:
        print(f"[warn] no files for speaker {spk}")
        continue
    f = files[0]
    wav, _ = librosa.load(f, sr=TARGET_SR)
    wav = wav[: int(CROP * TARGET_SR)]
    out = os.path.join(OUT_DIR, f"libri_{spk}_{gender}.wav")
    sf.write(out, wav, TARGET_SR)
    print(f"spk={spk} ({gender}) src={f} dur={len(wav)/TARGET_SR:.2f}s -> {out}")

print("DONE")
