#!/usr/bin/env python
"""批量筛选与 trump 相似度最低的 LibriSpeech 说话人作为多参考。

遍历 test-clean 全部说话人，各取第一条音频前 4 秒提取嵌入，
计算与 trump_0.wav 的余弦相似度并排序，输出最低的 10 个。
"""
import glob
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi
import librosa
import numpy as np
import hydra
from omegaconf import OmegaConf

CKPT = "pretrained_checkpoints/campplus_cn_common.bin"
CFG = "src/streamvoiceanonplus/resources/configs/base/campplus.yaml"
TRUMP = "test_waves/trump_0.wav"
DATA = "/root/autodl-tmp/data/LibriSpeech/test-clean"


def load_encoder(device="cuda"):
    cfg = OmegaConf.load(CFG)
    enc = hydra.utils.instantiate(cfg).to(device).eval()
    enc.load_state_dict(torch.load(CKPT, map_location="cpu"), strict=False)
    return enc


@torch.no_grad()
def extract(enc, wav, sr, device="cuda"):
    t = torch.from_numpy(wav).unsqueeze(0).float().to(device)
    feat = kaldi.fbank(t, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    feat_lens = torch.tensor([feat.size(0)], dtype=torch.int32).to(device) // 2
    emb = enc(feat.unsqueeze(0), feat_lens)
    return F.normalize(emb, dim=-1).squeeze(0).cpu().numpy()


def main():
    enc = load_encoder()
    tw, _ = librosa.load(TRUMP, sr=16000)
    trump_emb = extract(enc, tw, 16000)

    results = []
    for spk_dir in sorted(glob.glob(f"{DATA}/*/")):
        spk = spk_dir.rstrip("/").split("/")[-1]
        files = sorted(glob.glob(f"{spk_dir}*/*.flac"))
        if not files:
            continue
        wav, _ = librosa.load(files[0], sr=16000)
        wav = wav[: int(4.0 * 16000)]
        emb = extract(enc, wav, 16000)
        sim = float(np.dot(trump_emb, emb))
        results.append((sim, spk, files[0]))

    results.sort()
    print("=== 与 trump 相似度最低的 12 个说话人 ===")
    for sim, spk, f in results[:12]:
        print(f"  sim={sim:+.4f}  spk={spk:>5}  {f.split('/test-clean/')[-1]}")


if __name__ == "__main__":
    main()
