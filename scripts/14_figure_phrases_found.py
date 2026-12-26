"""Stage 14: figure of the checklist phrases found as each list grows (Figure 1 of the paper).

For every method, the cleaned list is read in the order its score gives (highest first),
and the number of checklist phrases among its first n phrases is counted for growing n.
Matching and ties follow stage 12 (src/evaluation.py): phrases are compared by their
match keys, and candidates that share the score at a cut divide the places left, so a
count can be a decimal number. The end of each line therefore equals the whole-list row
of stage 12.

Paper names: B2 = Baseline 1, B3 = Baseline 2, E1 = proposed method, E1_random = random
groups (mean and one standard deviation over the 20 lists).

Input:  data/processed/checklist_<run>.parquet
        data/processed/candidates_clean_<method>_<run>.parquet   (B2, B3, E1, E1_random_01 ... 20)
Output: outputs/figures/phrases_found_<run>.png and .pdf
        outputs/figures/phrases_found_<run>.csv    the plotted values

Usage:
    python scripts/14_figure_phrases_found.py [--late-min 51] [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from src.config import (DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, random_list_names,
                        repo_path, run_label)
from src.evaluation import phrase_key
from src.io import read_parquet
from src.logging_setup import setup_logging

STAGE = "14_figure_phrases_found"
POINTS = 400                     # list sizes at which each line is evaluated

NAMES = {"B2": "Baseline 1", "B3": "Baseline 2", "E1": "Proposed method"}
# Okabe-Ito colours (safe for common colour-vision deficiencies), and a different line
# style per series, so the lines can also be told apart in greyscale.
STYLE = {
    "B2": dict(color="#6B6B6B", linestyle=(0, (1, 1.5)), linewidth=1.6),
    "B3": dict(color="#0072B2", linestyle="--", linewidth=1.6),
    "E1": dict(color="#D55E00", linestyle="-", linewidth=2.2),
}
RANDOM_STYLE = dict(color="#000000", linestyle="-.", linewidth=1.3)
RANDOM_BAND = "#BDBDBD"


def found_curve(candidates, checklist_keys, sizes):
    """Checklist phrases among the first n candidates, for every n in sizes.

    Same rule as src.evaluation.chance_in_list: above the cut a phrase counts fully, and
    the phrases tied at the cut share the places left equally."""
    keys = np.array([phrase_key(phrase) for phrase in candidates["phrase"]])
    scores = candidates["score"].to_numpy(dtype=float)
    hit = np.isin(keys, list(checklist_keys)).astype(float)
    order = np.argsort(-scores, kind="stable")
    scores, hit = scores[order], hit[order]
    hits_before = np.concatenate([[0.0], np.cumsum(hit)])
    found = []
    for size in sizes:
        cut = scores[size - 1]
        first = np.searchsorted(-scores, -cut, side="left")      # first phrase with the cut score
        last = np.searchsorted(-scores, -cut, side="right")      # one past the last
        tied_hits = hits_before[last] - hits_before[first]
        found.append(hits_before[first] + tied_hits * (size - first) / (last - first))
    return np.array(found)


def sizes_for(length):
    return np.unique(np.linspace(1, length, POINTS).round().astype(int))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--late-min", type=int, default=None,
                        help="Use only checklist phrases in at least this many late abstracts (e.g. 51).")
    parser.add_argument("--force", action="store_true", help="Run even if the outputs already exist.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(STAGE, repo_path(config["paths"]["logs"]))
    start_time = time.time()

    suffix = f"_late_min{args.late_min}" if args.late_min else ""
    out_dir = repo_path(config["paths"].get("figures", "outputs/figures"))
    out = out_dir / f"phrases_found_{run_label(config)}{suffix}"
    if out.with_suffix(".png").exists() and not args.force:
        logger.info("Outputs exist, skipping (use --force to rerun): %s", out.with_suffix(".png"))
        return

    checklist = read_parquet(data_file(config, "processed", "checklist"))
    if args.late_min:
        checklist = checklist[checklist["late_abstracts"] >= args.late_min]
    checklist_keys = {phrase_key(phrase) for phrase in checklist["phrase"]}
    logger.info("Checklist phrases: %d", len(checklist_keys))

    rows, curves = [], {}
    for method in NAMES:
        candidates = read_parquet(candidates_file(config, method, "clean"), columns=["phrase", "score"])
        sizes = sizes_for(len(candidates))
        curves[method] = (sizes, found_curve(candidates, checklist_keys, sizes))
        rows += [{"method": method, "phrases_listed": n, "found": f} for n, f in zip(*curves[method])]
        logger.info("%s (%s): %d phrases, %.1f found", method, NAMES[method], len(candidates), curves[method][1][-1])

    random_names = [name for name in random_list_names(config) if candidates_file(config, name, "clean").exists()]
    random_curve = None
    if random_names:
        tables = [read_parquet(candidates_file(config, name, "clean"), columns=["phrase", "score"])
                  for name in random_names]
        length = min(len(table) for table in tables)        # the random lists differ slightly in length
        sizes = sizes_for(length)
        stack = np.vstack([found_curve(table, checklist_keys, sizes) for table in tables])
        random_curve = (sizes, stack.mean(axis=0), stack.std(axis=0, ddof=1))
        rows += [{"method": "E1_random", "phrases_listed": n, "found": m, "found_sd": s}
                 for n, m, s in zip(*random_curve)]
        full = [found_curve(table, checklist_keys, [len(table)])[0] for table in tables]
        logger.info("E1_random: %d lists, shortest %d phrases; whole lists %.1f found on average (SD %.1f)",
                    len(tables), length, np.mean(full), np.std(full, ddof=1))
    else:
        logger.warning("No random lists found; the figure is drawn without them")

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 10, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(6.3, 3.6), layout="constrained")     # 16 cm: A4 text width

    if random_curve is not None:
        sizes, mean, sd = random_curve
        ax.fill_between(sizes, mean - sd, mean + sd, color=RANDOM_BAND, alpha=0.5, linewidth=0, zorder=1)
        ax.plot(sizes, mean, label="Random groups (mean ± 1 SD of %d sets)" % len(random_names),
                zorder=2, **RANDOM_STYLE)
    for method, (sizes, found) in curves.items():
        ax.plot(sizes, found, label=NAMES[method], zorder=3, **STYLE[method])
        ax.plot(sizes[-1], found[-1], marker="o", markersize=4.5, color=STYLE[method]["color"],
                linestyle="none", zorder=4)                                 # end of each list
    ax.axvline(curves["B3"][0][-1], color="#BDBDBD", linewidth=0.8, linestyle=":", zorder=0)

    ax.set_xlabel("Phrases listed")
    ax.set_ylabel("Checklist phrases found (of %d)" % len(checklist_keys))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1000:g}k"))
    ax.margins(x=0.02, y=0.06)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=-2 if not args.late_min else -1)      # keeps a line at zero clear of the axis
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(NAMES[m]) for m in NAMES] + [i for i, l in enumerate(labels) if l not in NAMES.values()]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="outside lower center", ncols=2, frameon=False, handlelength=2.8)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".pdf"))
    pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False, float_format="%.4f")
    logger.info("Rows out: figure and values written to %s.{png,pdf,csv}", out)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
