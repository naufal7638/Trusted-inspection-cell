"""Dataset statistics + figures for the MCTA4364 progress report.
Usage: python report_figs.py <group_repo> <out_dir>"""

import json
import sys
from collections import Counter
from pathlib import Path

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo))
out.mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from cell import quality
from cell.config import CellConfig, PART_QUALITY

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#6b6a64", "axes.labelcolor": "#2b2a27",
                     "xtick.color": "#4a4945", "ytick.color": "#4a4945"})
CLASSES = ["good", "missing_screw", "crack", "scratch", "dark", "blurry"]
COLOR = dict(zip(CLASSES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
MARK = dict(zip(CLASSES, ["o", "X", "^", "s", "D", "P"]))


def label(p):
    s = p.stem.lower()
    return next(c for c in CLASSES if s.startswith(c))


stats = {}
# ---- counts
for name in ["real", "synthetic"]:
    for split in ["train", "test"]:
        d = repo / "data" / name / split
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        c = Counter(label(p) for p in files)
        stats[f"{name}_{split}"] = {"n": len(files), "per_class": dict(c),
                                     "size": list(Image.open(files[0]).size)}
calib = sorted((repo / "data/live_calib").glob("*.jpg"))
stats["live_calib"] = {"n": len(calib)}

# ---- image quality on real photos (the cell's own measurement, same code path)
rows = []
for split in ["train", "test"]:
    for p in sorted((repo / "data/real" / split).iterdir()):
        q = quality.measure(p)
        rows.append({"split": split, "label": label(p), "brightness": q.brightness, "sharpness": q.sharpness})
stats["real_quality"] = rows
lim = PART_QUALITY["cardboard_board"]
summary = {}
for c in CLASSES:
    r = [x for x in rows if x["label"] == c]
    summary[c] = {"n": len(r), "brightness_mean": round(sum(x["brightness"] for x in r) / len(r), 1),
                  "sharpness_mean": round(sum(x["sharpness"] for x in r) / len(r), 1)}
stats["real_quality_summary"] = summary
(out / "dataset_stats.json").write_text(json.dumps(stats, indent=1))

fig, ax = plt.subplots(figsize=(6.4, 3.0))
for c in CLASSES:
    r = [x for x in rows if x["label"] == c]
    ax.scatter([x["brightness"] for x in r], [x["sharpness"] for x in r], s=46, c=COLOR[c], marker=MARK[c],
               edgecolors="white", linewidths=1.2, label=f"{c.replace('_', ' ')} ({len(r)})", zorder=3)
ax.axvline(lim["min_brightness"], color="#6b6a64", lw=1, ls="--", zorder=1)
ax.axhline(lim["min_sharpness"], color="#6b6a64", lw=1, ls="--", zorder=1)
ax.text(lim["min_brightness"] - 1, ax.get_ylim()[1] * 0.97, "min brightness 142", ha="right", va="top", fontsize=8, color="#4a4945")
ax.text(ax.get_xlim()[1], lim["min_sharpness"] + 8, "min sharpness 230", ha="right", va="bottom", fontsize=8, color="#4a4945")
ax.set_xlabel("Mean brightness (0-255)")
ax.set_ylabel("Sharpness (Laplacian variance)")
ax.grid(color="#e6e5e0", lw=0.6, zorder=0)
ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
plt.tight_layout()
fig.savefig(out / "fig_quality.png", dpi=220)
plt.close(fig)

# ---- sample images
def square(p, size=360):
    im = Image.open(p).convert("RGB")
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size))

real_pick = {c: sorted((repo / "data/real/train").glob(f"{c}_*"))[0] for c in CLASSES}
syn_pick = {c: sorted((repo / "data/synthetic/train").glob(f"{c}_*"))[0] for c in CLASSES[:4]}
fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.7))
for ax, c in zip(axes[0], CLASSES):
    ax.imshow(square(real_pick[c])); ax.set_title(c.replace("_", " "), fontsize=8); ax.axis("off")
for ax, c in zip(axes[1], CLASSES):
    if c in syn_pick:
        ax.imshow(square(syn_pick[c])); ax.set_title(c.replace("_", " "), fontsize=8)
    ax.axis("off")
axes[0][0].text(-0.12, 0.5, "Real", transform=axes[0][0].transAxes, rotation=90, va="center", ha="right", fontsize=9, fontweight="bold")
axes[1][0].text(-0.12, 0.5, "Synthetic", transform=axes[1][0].transAxes, rotation=90, va="center", ha="right", fontsize=9, fontweight="bold")
axes[1][4].text(0.5, 0.5, "dark / blurry:\nreal set only", ha="center", va="center", fontsize=8, color="#6b6a64", transform=axes[1][4].transAxes)
plt.tight_layout(pad=0.4)
fig.savefig(out / "fig_samples.png", dpi=220)
plt.close(fig)

# (the pipeline diagram, fig_pipeline.png, is drawn by pipeline_fig.py)

# ---- copy result figures
Image.open(repo / "results/real/comparison.png").save(out / "fig_comparison.png")
fr = Image.open(repo / "results/real/flagged_regions.jpg")
fr.crop((0, 0, 1920, 540)).save(out / "fig_flagged.jpg", quality=90)
print(json.dumps({k: v for k, v in stats.items() if k != "real_quality"}, indent=1))
