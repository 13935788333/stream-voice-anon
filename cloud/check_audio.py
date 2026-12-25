#!/usr/bin/env python
"""核心任务三：输出音频客观检查（时长/能量/静音段，作为断续的代理）。

对 delay 梯度（离线 + 流式）输出统计：时长、RMS 能量、静音帧占比、静音段数量。
静音段多/占比高 → 可能存在断续。
"""
import glob
import librosa
import numpy as np

PATTERNS = [
    "experiments/delay_gradient/delay_*/*.wav",
    "experiments/delay_gradient_stream/delay_*/*.wav",
]

THRESH = 0.005  # 静音 RMS 阈值

for pat in PATTERNS:
    for p in sorted(glob.glob(pat)):
        w, sr = librosa.load(p, sr=None)
        rms = librosa.feature.rms(y=w, frame_length=1024, hop_length=256)[0]
        silent = float((rms < THRESH).mean())
        mask = rms < THRESH
        segments = 0
        prev = False
        for m in mask:
            if m and not prev:
                segments += 1
            prev = m
        parts = p.split("/")
        tag = f"{parts[1]}/{parts[2]}"
        print(f"{tag:34} dur={len(w)/sr:.2f}s rms={rms.mean():.4f} "
              f"silent_ratio={silent:.3f} silent_segments={segments}")
