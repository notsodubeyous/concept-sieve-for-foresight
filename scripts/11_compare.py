"""Stage 11: compare the methods' candidate lists at equal sizes.

For every list size k in config (compare.list_sizes), each method's list is cut
to its k highest-scoring cleaned phrases (ties in a seeded random order). Then:
- overlap between every pair of methods (Jaccard index = shared / combined phrases)
- phrases unique to each method (in its top k and in no other compared method's top k)

Input:  data/processed/candidates_clean_<method>_<run>.parquet
Output: outputs/tables/compare_<run>/list_sizes_<methods>.csv
        outputs/tables/compare_<run>/jaccard_k<k>_<methods>.csv
        outputs/tables/compare_<run>/unique_k<k>_<methods>.csv   method, phrase, rank, score

Usage:
    python scripts/11_compare.py [--methods B2 B3 ...] [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import (DEFAULT_CONFIG_PATH, candidates_file, load_config, methods_with_input, repo_path,
                        run_label, selected_methods)
from src.io import read_parquet
from src.logging_setup import setup_logging
from src.text import rank_phrases

STAGE = "11_compare"


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def top_k(candidates, k, seed):
    """The k highest-scoring phrases, ties in a seeded random order (src/text.py, rank_phrases)."""
    ordered = rank_phrases(candidates, seed)
    ordered["rank"] = range(1, len(ordered) + 1)
    return ordered.head(k)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", help="Methods to compare (default: methods.default in config).")
    parser.add_argument("--force", action="store_true", help="Run even if the outputs already exist.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(STAGE, repo_path(config["paths"]["logs"]))
    start_time = time.time()
    methods = selected_methods(args.methods, config)
    methods = methods_with_input(config, methods, "clean", logger, explicit=bool(args.methods))
    list_sizes = config["compare"]["list_sizes"]
    logger.info("Starting %s for methods %s", STAGE, methods)
    logger.info("Settings: list_sizes=%s", list_sizes)

    out_dir = repo_path(config["paths"]["tables"]) / f"compare_{run_label(config)}"
    tag = "-".join(methods)
    sizes_path = out_dir / f"list_sizes_{tag}.csv"
    if sizes_path.exists() and not args.force:
        logger.info("Outputs exist, skipping (use --force to rerun): %s", out_dir)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = {method: read_parquet(candidates_file(config, method, "clean"), columns=["phrase", "score"])
                  for method in methods}
    for method, table in candidates.items():
        logger.info("Rows in: %s has %d cleaned phrases", method, len(table))

    size_rows = []
    for k in list_sizes:
        lists = {method: top_k(table, k, config["project"]["seed"]) for method, table in candidates.items()}
        sets = {method: set(table["phrase"]) for method, table in lists.items()}
        for method, phrases in sets.items():
            size_rows.append({"k": k, "method": method, "phrases_in_list": len(phrases)})
            if len(phrases) < k:
                logger.warning("k=%d: %s has only %d phrases", k, method, len(phrases))

        jaccard_table = pd.DataFrame(
            [[jaccard(sets[a], sets[b]) for b in methods] for a in methods], index=methods, columns=methods)
        jaccard_table.to_csv(out_dir / f"jaccard_k{k}_{tag}.csv", float_format="%.4f")

        unique_rows = []
        for method in methods:
            others = set().union(*(sets[other] for other in methods if other != method))
            unique = lists[method][~lists[method]["phrase"].isin(others)]
            unique_rows.append(unique.assign(method=method)[["method", "phrase", "rank", "score"]])
        unique_table = pd.concat(unique_rows, ignore_index=True)
        unique_table.to_csv(out_dir / f"unique_k{k}_{tag}.csv", index=False)

        logger.info("k=%d: Jaccard\n%s", k, jaccard_table.round(3).to_string())
        logger.info("k=%d: unique phrases per method %s", k, unique_table["method"].value_counts().to_dict())

    pd.DataFrame(size_rows).to_csv(sizes_path, index=False)
    logger.info("Rows out: tables for %d list sizes written to %s", len(list_sizes), out_dir)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
