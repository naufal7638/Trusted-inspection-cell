# Progress report (MCTA 4364 Machine Vision)

Source of the group's Project Progress Report: `report.html` plus the figures in `fig/`.
The submitted PDF is printed from `report.html`, so every number in it can be traced to this repository.

## Where each figure comes from

| Figure | File | Made by |
|---|---|---|
| 1. Sample images per class | `fig/fig_samples.png` | `scripts/report_figs.py` (from `data/real/train`, `data/synthetic/train`) |
| 2. Brightness vs sharpness of all 40 real photos | `fig/fig_quality.png` | `scripts/report_figs.py`, using the cell's own quality gate (`cell/quality.py`) |
| 3. Baseline pipeline diagram | `fig/fig_pipeline.png` | `scripts/pipeline_fig.py` |
| 4. Kaggle entry (team NOPAL, Writeup) | `fig/fig_kaggle.png` | screenshots of the competition page |
| 5. Real-photo results chart | `fig/fig_comparison.png` | copied from `results/real/comparison.png` (`experiment.py`) |
| 6. Regions Gemma flagged | `fig/fig_flagged.jpg` | cropped from `results/real/flagged_regions.jpg` |

`fig/dataset_stats.json` holds the dataset counts and per-image quality measurements quoted in Section 2.

## Rebuild

From the repository root:

```bash
python report/scripts/report_figs.py . report/fig      # dataset stats + figures 1, 2, 5, 6
python report/scripts/pipeline_fig.py report/fig/fig_pipeline.png
```

Then print `report/report.html` to an A4 PDF, for example with Chrome:

```bash
chrome --headless --no-pdf-header-footer --print-to-pdf=MCTA4364_Progress_NaufalHakimi.pdf report/report.html
```
