#!/usr/bin/env python
"""验证源 + 3 条参考确实是不同说话人（核心任务二前置检查）。

提取 4 条音频的 CAMPPlus 说话人嵌入，打印两两余弦相似度矩阵。
对角（同一条音频自己）应接近 1；非对角（不同说话人）应明显偏低。
"""
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi
import librosa
import numpy as np
import hydra
from omegaconf import OmegaConf

CKPT = "pretrained_checkpoints/campplus_cn_common.bin"
CFG = "src/streamvoiceanonplus/resources/configs/base/campplus.yaml"

FILES = {
    "src_azuma": "test_waves/azuma_0.wav",
    "refA_trump": "test_waves/trump_0.wav",
    "refB_libri8555": "test_waves/libri_8555_spk8555.wav",
    "refC_libri121": "test_waves/libri_121_female.wav",
}


def load_encoder(device="cuda"):
    cfg = OmegaConf.load(CFG)
    enc = hydra.utils.instantiate(cfg).to(device).eval()
    enc.load_state_dict(torch.load(CKPT, map_location="cpu"), strict=False)
    return enc


@torch.no_grad()
def extract(enc, wav_path, device="cuda"):
    wav, _ = librosa.load(wav_path, sr=16000)
    t = torch.from_numpy(wav).unsqueeze(0).float().to(device)
    feat = kaldi.fbank(t, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    feat_lens = torch.tensor([feat.size(0)], dtype=torch.int32).to(device) // 2
    emb = enc(feat.unsqueeze(0), feat_lens)
    return F.normalize(emb, dim=-1).squeeze(0).cpu().numpy()


def main():
    enc = load_encoder()
    embs = {k: extract(enc, v) for k, v in FILES.items()}
    names = list(FILES.keys())
    print("=== 两两余弦相似度（对角≈1，非对角应低）===")
    print("            " + "".join(f"{n:>15}" for n in names))
    for a in names:
        row = f"{a:12}"
        for b in names:
            row += f"{float(np.dot(embs[a], embs[b])):15.4f}"
        print(row)


if __name__ == "__main__":
    main()
