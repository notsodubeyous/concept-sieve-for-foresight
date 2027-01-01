"""
Figure 1: checklist phrases found as each list grows.

Inputs (plain text files, one phrase per line):
  - the checklist
  - one ranked list per method, in the order the method produces it
  - one ranked list per random set (20 files in one folder)

Set the paths in the PATHS section below, then run:
    python figure1_phrases_found.py

Output: figure1_phrases_found.png (and .pdf) next to this script.
"""

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent

# ---------------- PATHS (edit these) ----------------
CHECKLIST = HERE / "data" / "checklist_975.txt"
METHOD_LISTS = {
    "Baseline 1": HERE / "data" / "baseline1_list.txt",
    "Baseline 2": HERE / "data" / "baseline2_list.txt",
    "Proposed method": HERE / "data" / "proposed_list.txt",
}
RANDOM_FOLDER = HERE / "data" / "random_lists"   # 20 files, *.txt
SHOW_BASELINE2_END = True                        # light vertical line where Baseline 2's list ends
OUT = HERE / "figure1_phrases_found"


# ---------------- MATCHING ----------------
# Replace this with the normalise function from your own code, so the
# end points match Table 3 exactly.
def normalise(phrase):
    p = phrase.lower().replace("-", " ")
    p = re.sub(r"\s+", " ", p).strip()
    words = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
             for w in p.split(" ")]
    return " ".join(words)


def read_list(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [normalise(x) for x in lines if x.strip()]


def cumulative_found(ranked, checklist):
    """Number of distinct checklist phrases found after each position in the list."""
    seen = set()
    counts = np.zeros(len(ranked), dtype=int)
    for i, phrase in enumerate(ranked):
        if phrase in checklist:
            seen.add(phrase)
        counts[i] = len(seen)
    return counts


# ---------------- DATA ----------------
checklist = set(read_list(CHECKLIST))
curves = {name: cumulative_found(read_list(p), checklist) for name, p in METHOD_LISTS.items()}

random_curves = [cumulative_found(read_list(p), checklist)
                 for p in sorted(Path(RANDOM_FOLDER).glob("*.txt"))]
if random_curves:
    n = min(len(c) for c in random_curves)          # common length across the random sets
    stack = np.vstack([c[:n] for c in random_curves])
    rand_mean, rand_sd = stack.mean(axis=0), stack.std(axis=0, ddof=1)

for name, c in curves.items():
    print(f"{name}: {len(c):,} phrases, {c[-1]} found")
if random_curves:
    print(f"Random groups: {n:,} phrases, {rand_mean[-1]:.1f} found (SD {rand_sd[-1]:.1f})")


# ---------------- STYLE ----------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

# Okabe-Ito colours (safe for common colour-vision deficiencies),
# plus a different line style per series so they also read in greyscale.
STYLE = {
    "Baseline 1":      dict(color="#6B6B6B", linestyle=(0, (1, 1.5)), linewidth=1.6),
    "Baseline 2":      dict(color="#0072B2", linestyle="--",           linewidth=1.6),
    "Proposed method": dict(color="#D55E00", linestyle="-",            linewidth=2.2),
}
RANDOM_STYLE = dict(color="#000000", linestyle="-.", linewidth=1.3)
RANDOM_BAND = "#BDBDBD"


# ---------------- FIGURE ----------------
fig, ax = plt.subplots(figsize=(6.3, 3.6), layout="constrained")   # 16 cm: A4 text width

if random_curves:
    x = np.arange(1, n + 1)
    ax.fill_between(x, rand_mean - rand_sd, rand_mean + rand_sd,
                    color=RANDOM_BAND, alpha=0.5, linewidth=0, zorder=1)
    ax.plot(x, rand_mean, label="Random groups (mean ± 1 SD of 20 sets)", zorder=2, **RANDOM_STYLE)

for name, c in curves.items():
    x = np.arange(1, len(c) + 1)
    ax.plot(x, c, label=name, zorder=3, **STYLE[name])
    ax.plot(x[-1], c[-1], marker="o", markersize=4.5, color=STYLE[name]["color"],
            zorder=4, linestyle="none")                                # end of each list

if SHOW_BASELINE2_END and "Baseline 2" in curves:
    ax.axvline(len(curves["Baseline 2"]), color="#BDBDBD", linewidth=0.8,
               linestyle=":", zorder=0)

ax.set_xlabel("Phrases listed")
ax.set_ylabel("Checklist phrases found (of %d)" % len(checklist))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v/1000:g}k"))
ax.margins(x=0.02, y=0.06)
ax.set_xlim(left=0)
ax.set_ylim(bottom=-2)          # keeps a line at zero clear of the axis
ax.grid(axis="y", color="#E5E5E5", linewidth=0.6, zorder=0)
ax.set_axisbelow(True)

handles, labels = ax.get_legend_handles_labels()
order = [labels.index(k) for k in list(curves) if k in labels] + \
        [i for i, l in enumerate(labels) if l not in curves]          # methods first, random last
fig.legend([handles[i] for i in order], [labels[i] for i in order],
           loc="outside lower center", ncols=2, frameon=False, handlelength=2.8)

fig.savefig(OUT.with_suffix(".png"))
fig.savefig(OUT.with_suffix(".pdf"))
print("Saved", OUT.with_suffix(".png"))
