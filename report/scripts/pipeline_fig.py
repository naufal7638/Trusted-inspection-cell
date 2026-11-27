import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans"})
out = sys.argv[1]
DET, AI, HUM, IO = "#dbeafe", "#fde68a", "#fed7aa", "#eeeeea"
fig, ax = plt.subplots(figsize=(7.2, 3.15))
ax.set_xlim(0, 16); ax.set_ylim(0, 7); ax.axis("off")
W, H = 3.3, 1.35
def box(x, y, t, fc, w=W, h=H, bold=False, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec="#475569", lw=0.9))
    ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color="#1f1f1d")
def arr(a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1))
xs = [0.2, 4.15, 8.1, 12.05]
row1 = [("1  Webcam frame\n1920x1080, fixed jig", IO), ("2  E-stop clear?", DET), ("3  Image-quality gate\nbrightness, sharpness", DET), ("4  Locate regions\n4 screws + 5 surface tiles", DET)]
row2 = [("8  E-stop re-check,\ndiverter + audit log", DET), ("7  Validator +\nfixed decision rules", DET), ("6  Gemma 3 4B close-up\n(local Ollama)", AI), ("5  Screw-presence check\nlogistic reg., 3 features", DET)]
y1, y2 = 5.2, 2.85
for x, (t, c) in zip(xs, row1): box(x, y1, t, c)
for x, (t, c) in zip(xs, row2): box(x, y2, t, c, bold=(c == AI))
for i in range(3):
    arr((xs[i] + W, y1 + H/2), (xs[i+1], y1 + H/2))
    arr((xs[i+1], y2 + H/2), (xs[i] + W, y2 + H/2))
arr((xs[3] + W/2, y1), (xs[3] + W/2, y2 + H))
box(4.15, 0.55, "Human review shelf: bad image, UNSURE screw, model timeout, invalid answer", HUM, w=11.2, h=1.0, fs=7.8)
for x in (xs[2], xs[3], xs[1]):
    arr((x + W/2, y1 if x == xs[2] else y2), (x + W/2, 1.55)) if x != xs[2] else None
arr((xs[3] + W/2, y2), (xs[3] + W/2, 1.55)); arr((xs[2] + W/2, y2), (xs[2] + W/2, 1.55)); arr((xs[1] + W/2, y2), (xs[1] + W/2, 1.55))
ax.text(0.2, 1.3, "Blue: deterministic\nYellow: AI (only step)\nOrange: human fallback", fontsize=7.2, va="center", color="#2b2a27")
ax.text(8, 0.08, "An empty hole found in step 5 is rejected at once (0.1 s, no AI). A screw is OK only if steps 5 and 6 agree.", fontsize=7, ha="center", color="#4a4945")
plt.tight_layout(pad=0.15)
fig.savefig(out, dpi=220)
