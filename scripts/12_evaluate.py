"""Stage 12: how many checklist phrases had each method already listed?

The checklist (stage 05) holds phrases that were rare in the early window and common in
the late one. Every method read the early window only. The result is the share of the
checklist that a method's cleaned list contains (recall).

List sizes: a longer list finds more by its size alone, so lists are compared at equal
size. The lists of evaluate.full_list_methods (B2 and B3) are used whole, because
BERTopic ranks words within a topic and not across topics. The other methods are cut to
the size of each of them, and are also compared with each other at
evaluate.extra_list_sizes. The whole list of every method is also reported; those rows
have different sizes and must not be compared with each other.

Two phrases are the same when their match keys are equal (src/normalise.py): case,
singular and plural, hyphens and spacing make no difference. A part of a phrase does
not count. When the cut falls between candidates with the same score, the average over
all ways of breaking the tie is used, so 'found' can be a decimal number.

Input:  data/processed/checklist_<run>.parquet
        data/processed/candidates_clean_<method>_<run>.parquet
Output: outputs/tables/evaluate_<run>/results_<methods>.csv         one row per list size and method
        outputs/tables/evaluate_<run>/results_by_early_count_<methods>.csv   the same, split by
                                                                    evaluate.early_groups
        outputs/tables/evaluate_<run>/phrases_<methods>.csv         every checklist phrase and whether each
                                                                    method's whole list contains it

Columns of the results
  size_from         the list that set the size (a full-list method, 'top <n>' or 'whole list')
  phrases_in_list   phrases of the method that were compared
  found             checklist phrases among them
  share_found       found / size of the checklist (the main result)
  low_95, high_95   95% interval of share_found (bootstrap over checklist phrases)
  highest_possible  the largest share_found a list of this size could reach
  share_of_list     found / phrases_in_list

Usage:
    python scripts/12_evaluate.py [--methods B1 B2 ...] [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import (DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, repo_path, run_label,
                        selected_methods)
from src.evaluation import phrase_key, score_list
from src.io import read_parquet
from src.logging_setup import setup_logging

STAGE = "12_evaluate"
WHOLE_LIST = "whole list"


def comparisons(methods, sizes, full_list_methods, extra_sizes):
    """(size_from, method, size) for every row of the results; size None = the whole list."""
    rows = []
    for reference in (method for method in methods if method in full_list_methods):
        rows.append((reference, reference, None))
        rows.extend((reference, method, sizes[reference]) for method in methods if method not in full_list_methods)
    rows.extend((f"top {size}", method, size) for size in extra_sizes for method in methods
                if method not in full_list_methods and sizes[method] >= size)
    rows.extend((WHOLE_LIST, method, None) for method in methods)
    return rows


def evaluate(candidates, checklist, settings, seed):
    """Returns (results, results by early count) as DataFrames."""
    sizes = {method: len(table) for method, table in candidates.items()}
    keys = [phrase_key(phrase) for phrase in checklist["phrase"]]
    results, by_group = [], []
    for size_from, method, size in comparisons(list(candidates), sizes, settings["full_list_methods"],
                                             settings["extra_list_sizes"]):
        row, found = score_list(candidates[method], size, keys, settings["bootstrap_samples"], seed)
        results.append({"size_from": size_from, "method": method, **row})
        for name, (low, high) in settings["early_groups"].items():
            in_group = checklist["early_abstracts"].between(low, high).to_numpy()
            by_group.append({"size_from": size_from, "method": method, "early_abstracts": name,
                             "checklist_phrases": int(in_group.sum()), "found": found[in_group].sum(),
                             "share_found": found[in_group].mean() if in_group.any() else float("nan")})
    return pd.DataFrame(results), pd.DataFrame(by_group)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", help="Methods to evaluate (default: methods.default in config).")
    parser.add_argument("--force", action="store_true", help="Run even if the outputs already exist.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(STAGE, repo_path(config["paths"]["logs"]))
    start_time = time.time()
    methods = selected_methods(args.methods, config)
    settings = config["evaluate"]
    logger.info("Starting %s for methods %s", STAGE, methods)
    logger.info("Settings: %s", settings)

    out_dir = repo_path(config["paths"]["tables"]) / f"evaluate_{run_label(config)}"
    tag = "-".join(methods)
    results_path = out_dir / f"results_{tag}.csv"
    if results_path.exists() and not args.force:
        logger.info("Outputs exist, skipping (use --force to rerun): %s", out_dir)
        return

    checklist_path = data_file(config, "processed", "checklist")
    if not checklist_path.exists():
        raise SystemExit("No checklist yet. Run first: python scripts/05_checklist.py")
    checklist = read_parquet(checklist_path)
    if checklist.empty:
        raise SystemExit("The checklist is empty, so there is nothing to evaluate. See the log of stage 05.")
    if len(checklist) < config["checklist"]["min_phrases_warning"]:
        logger.warning("Only %d phrases on the checklist: these results are unstable", len(checklist))
    candidates = {method: read_parquet(candidates_file(config, method, "clean"), columns=["phrase", "score"])
                  for method in methods}
    logger.info("Rows in: %d checklist phrases; cleaned phrases per method %s", len(checklist),
                {method: len(table) for method, table in candidates.items()})

    results, by_group = evaluate(candidates, checklist, settings, config["project"]["seed"])
    phrases = checklist.copy()
    for method, table in candidates.items():
        listed = {phrase_key(phrase) for phrase in table["phrase"]}
        phrases[f"in_{method}"] = [phrase_key(phrase) in listed for phrase in phrases["phrase"]]

    out_dir.mkdir(parents=True, exist_ok=True)
    by_group.to_csv(out_dir / f"results_by_early_count_{tag}.csv", index=False, float_format="%.4f")
    phrases.to_csv(out_dir / f"phrases_{tag}.csv", index=False, float_format="%.2f")
    results.to_csv(results_path, index=False, float_format="%.4f")

    logger.info("Results\n%s", results.round(4).to_string(index=False))
    logger.info("By number of early abstracts\n%s", by_group.round(4).to_string(index=False))
    logger.info("Rows out: tables written to %s", out_dir)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
