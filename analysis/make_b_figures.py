#!/usr/bin/env python3
"""Generate B-side summary tables and figures from A's handoff CSV."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[1] / "handoff_from_A" / "给B的交接包"
DATA = BASE / "数据" / "combined_privacy_utility.csv"
OUT_TABLES = Path(__file__).resolve().parent / "tables"
OUT_FIGS = Path(__file__).resolve().parent / "figures"
OUT_TABLES.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(DATA.open(encoding="utf-8-sig")))
for r in rows:
    r["alpha"] = float(r["alpha"])
    for key in ("secs_src_anon", "secs_ref_anon", "wer"):
        r[key] = float(r[key])

alphas = [0.8, 0.6]
metrics = ["secs_src_anon", "secs_ref_anon", "wer"]

# Overall summary
overall = []
for alpha in alphas:
    ar = [r for r in rows if r["alpha"] == alpha]
    overall.append(
        {
            "alpha": alpha,
            "n": len(ar),
            **{key: np.mean([r[key] for r in ar]) for key in metrics},
        }
    )

with (OUT_TABLES / "b_overall_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["alpha", "n", "secs_src_anon", "secs_ref_anon", "wer"],
    )
    writer.writeheader()
    writer.writerows(overall)

# Speaker summary
speakers = sorted({r["speaker_id"] for r in rows})
speaker_rows = []
for spk in speakers:
    item = {"speaker_id": spk}
    for alpha in alphas:
        ar = [r for r in rows if r["speaker_id"] == spk and r["alpha"] == alpha]
        item[f"wer_{alpha}"] = np.mean([r["wer"] for r in ar])
        item[f"secs_src_{alpha}"] = np.mean([r["secs_src_anon"] for r in ar])
        item[f"secs_ref_{alpha}"] = np.mean([r["secs_ref_anon"] for r in ar])
    speaker_rows.append(item)

with (OUT_TABLES / "b_speaker_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "speaker_id",
            "wer_0.8",
            "wer_0.6",
            "secs_src_0.8",
            "secs_src_0.6",
            "secs_ref_0.8",
            "secs_ref_0.6",
        ],
    )
    writer.writeheader()
    writer.writerows(speaker_rows)

# Paired WER delta
paired = []
for utt in sorted({r["utt_id"] for r in rows}):
    r8 = next(r for r in rows if r["utt_id"] == utt and r["alpha"] == 0.8)
    r6 = next(r for r in rows if r["utt_id"] == utt and r["alpha"] == 0.6)
    paired.append(
        {
            "utt_id": utt,
            "wer_0.8": r8["wer"],
            "wer_0.6": r6["wer"],
            "wer_delta_0.6_minus_0.8": r6["wer"] - r8["wer"],
        }
    )

with (OUT_TABLES / "b_paired_wer_delta.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "utt_id",
            "wer_0.8",
            "wer_0.6",
            "wer_delta_0.6_minus_0.8",
        ],
    )
    writer.writeheader()
    writer.writerows(paired)

# Figure 1: speaker-level WER
x = np.arange(len(speakers))
width = 0.36
fig, ax = plt.subplots(figsize=(11, 5.2))
ax.bar(x - width / 2, [r["wer_0.8"] for r in speaker_rows], width, label="alpha=0.8", color="#4C78A8")
ax.bar(x + width / 2, [r["wer_0.6"] for r in speaker_rows], width, label="alpha=0.6", color="#F58518")
ax.set_xticks(x)
ax.set_xticklabels([s.replace("spk", "") for s in speakers], rotation=0)
ax.set_ylabel("WER")
ax.set_title("Speaker-level WER: alpha 0.8 vs 0.6 (16 utterances)")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT_FIGS / "b_speaker_wer.png", dpi=220)
plt.close(fig)

# Figure 2: paired WER change
ordered = sorted(paired, key=lambda r: r["wer_delta_0.6_minus_0.8"])
labels = [r["utt_id"].replace("spk", "") for r in ordered]
values = [r["wer_delta_0.6_minus_0.8"] for r in ordered]
colors = ["#E45756" if v > 0 else "#54A24B" if v < 0 else "#9E9E9E" for v in values]
fig, ax = plt.subplots(figsize=(10, 6.2))
ax.barh(labels, values, color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("WER change (alpha 0.6 - alpha 0.8)")
ax.set_title("Per-utterance WER change when anonymization is strengthened")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_FIGS / "b_paired_wer_delta.png", dpi=220)
plt.close(fig)

# Figure 3: privacy-utility scatter
fig, ax = plt.subplots(figsize=(8.2, 5.6))
for alpha, color in [(0.8, "#4C78A8"), (0.6, "#E45756")]:
    ar = [r for r in rows if r["alpha"] == alpha]
    ax.scatter(
        [r["secs_ref_anon"] for r in ar],
        [r["wer"] for r in ar],
        s=58,
        alpha=0.78,
        color=color,
        label=f"alpha={alpha}",
    )
ax.set_xlabel("SECS(reference -> anonymized)")
ax.set_ylabel("WER")
ax.set_title("Privacy-utility distribution by utterance")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT_FIGS / "b_privacy_utility_scatter.png", dpi=220)
plt.close(fig)

print("generated:")
for p in sorted(OUT_TABLES.glob("*.csv")) + sorted(OUT_FIGS.glob("*.png")):
    print(p)
