"""Stage 15: funnel figure of rare concepts among B2's outlier papers (Figure 1 of the paper).

For every checklist phrase (stage 05), its early papers that B2 left without a topic are
taken, counting a copy and its original as one paper (the copies that stage 06 found).
Concepts with at least two such papers are followed through two steps, for B3 and E1:

  brought together   one group (B3 topic or E1 group, not -1) holds at least two of them
  named              brought together, and the phrase is in the method's cleaned list
                     (exact match, as in stage 12)

Paper names: B3 = Baseline 2, E1 = proposed method.

Input:  data/processed/checklist_<run>.parquet and outputs/tables/absorption_<run>/phrases.csv
        data/interim/bertopic_doc_topics_B2_<run>.parquet, bertopic_doc_topics_B3_<run>.parquet
        data/interim/e1_doc_groups_<run>.parquet
        data/processed/candidates_clean_<B3, E1>_<run>.parquet
Output: outputs/figures/funnel_<run>.png and .pdf
        outputs/figures/funnel_<run>.csv     the plotted counts, with 95% intervals

Usage:
    python scripts/15_figure_funnel.py [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, repo_path, run_label
from src.evaluation import phrase_key
from src.io import read_parquet
from src.logging_setup import setup_logging

STAGE = "15_figure_funnel"
NO_GROUP = -1
TEXT_COLOURS = {"B3": "#0072B2", "E1": "#A84300"}   # Okabe-Ito blue and a darker vermilion, readable as text
TITLES = {"B3": "Baseline 2", "E1": "Proposed method"}
STEPS = ["Rare concepts that could be grouped", "Papers on the concept placed together",
         "Concept named in the list"]


def wilson(k, n, z=1.959964):
    """95% Wilson interval of the share k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def together(docs, group_of):
    groups = [group_of.get(doc, NO_GROUP) for doc in docs]
    groups = [g for g in groups if g != NO_GROUP]
    return len(groups) > len(set(groups))       # some group holds two or more of the papers


def listed_keys(config, method):
    table = read_parquet(candidates_file(config, method, "clean"), columns=["phrase"])
    return {phrase_key(phrase) for phrase in table["phrase"]}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="Run even if the outputs already exist.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(STAGE, repo_path(config["paths"]["logs"]))
    start_time = time.time()
    out_dir = repo_path(config["paths"].get("figures", "outputs/figures"))
    out = out_dir / f"funnel_{run_label(config)}"
    if out.with_suffix(".png").exists() and not args.force:
        logger.info("Outputs exist, skipping (use --force to rerun): %s", out.with_suffix(".png"))
        return

    b2 = read_parquet(data_file(config, "interim", "bertopic_doc_topics_B2"))
    b3 = read_parquet(data_file(config, "interim", "bertopic_doc_topics_B3"))
    e1 = read_parquet(data_file(config, "interim", "e1_doc_groups"))
    phrases = pd.read_csv(repo_path(config["paths"]["tables"]) / f"absorption_{run_label(config)}" / "phrases.csv")
    b2_topic = dict(zip(b2["doc_id"], b2["topic"]))
    copy_of = {doc: original for doc, original in zip(e1["doc_id"], e1["copy_of"])
               if isinstance(original, str) and original}

    # Concepts with at least two distinct papers among B2's outliers
    reachable = {}
    for phrase, ids in zip(phrases["phrase"], phrases["early_doc_ids"]):
        docs = sorted({copy_of.get(doc, doc) for doc in str(ids).split(";") if b2_topic.get(doc) == NO_GROUP})
        if len(docs) >= 2:
            reachable[phrase] = docs
    total = len(reachable)
    logger.info("Checklist phrases: %d; with at least two distinct outlier papers: %d", len(phrases), total)

    counts = {}
    for method, group_of in (("B3", dict(zip(b3["doc_id"], b3["topic"]))),
                             ("E1", dict(zip(e1["doc_id"], e1["group"])))):
        keys = listed_keys(config, method)
        grouped = [p for p, docs in reachable.items() if together(docs, group_of)]
        counts[method] = (len(grouped), sum(phrase_key(p) in keys for p in grouped))

    rows = []
    for method, (grouped, named) in counts.items():
        for step, value in zip(STEPS, (total, grouped, named)):
            low, high = wilson(value, total)
            rows.append({"method": method, "step": step.replace("\n", " "), "concepts": value,
                         "share_of_reachable": value / total, "low_95": low, "high_95": high})
        logger.info("%s: %d reachable, %d brought together, %d named", method, total, grouped, named)

    # ---------------- figure ----------------
    # One funnel of equal steps (its widths do not show the counts), step labels on the left,
    # each method's counts in its own column on the right.
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9.5, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    edges = [1.0, 0.74, 0.48, 0.22]                  # half-widths at the top of each step and at the bottom
    fills = ["#DCE3EA", "#B9C6D3", "#94A7BA"]        # one soft hue, darker towards the bottom
    columns = {"B3": 1.75, "E1": 3.35}                # x of each method's column of counts
    for i, step in enumerate(STEPS):
        top, bottom = -i, -(i + 1)
        w_top, w_bottom = edges[i], edges[i + 1]
        ax.fill([-w_top, w_top, w_bottom, -w_bottom], [top, top, bottom, bottom], color=fills[i],
                edgecolor="white", linewidth=1.5)
        middle = (top + bottom) / 2
        ax.text(-1.1, middle, step, ha="right", va="center")
        for method, x in columns.items():
            value = total if i == 0 else counts[method][i - 1]
            share = "100%" if value == total else f"{100 * value / total:.1f}%"
            ax.text(x, middle, f"{value} ({share})", ha="center", va="center", color=TEXT_COLOURS[method])
    for method, x in columns.items():
        ax.text(x, 0.25, TITLES[method], ha="center", va="bottom", fontweight="bold", color=TEXT_COLOURS[method])
    ax.set_xlim(-3.0, 4.1)
    ax.set_ylim(-len(STEPS) - 0.05, 0.7)
    ax.axis("off")

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False, float_format="%.4f")
    logger.info("Rows out: figure and counts written to %s.{png,pdf,csv}", out)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
