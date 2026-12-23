"""Stage 12: how many checklist phrases had each method already listed?

The checklist (stage 05) holds phrases that were rare in the early window and common in
the late one. Every method read the early window only. The result is the share of the
checklist that a method's cleaned list contains (recall).

List sizes: a longer list finds more by its size alone, so lists are compared at equal
size. The lists of evaluate.full_list_methods (B2 and B3) are used whole, because
BERTopic ranks words within a topic and not across topics. E1 is cut to the size of each
of them, and is also reported at evaluate.extra_list_sizes. A missing E1 list (or random
list) is skipped with a log message; a missing B2 or B3 list stops the stage. The whole list of every method is also reported; those rows
have different sizes and must not be compared with each other.

Two phrases are the same when their match keys are equal (src/normalise.py): case,
singular and plural, hyphens and spacing make no difference. A part of a phrase does
not count. When the cut falls between candidates with the same score, the average over
all ways of breaking the tie is used, so 'found' can be a decimal number.

Loose match (reported next to the exact match, which stays the main result): a checklist
phrase also counts when (b) its words appear together and in order inside a longer
listed phrase, or (c), for B2 and B3 only, all its words appear among the normalised words
of one topic. Whole words are compared. Each phrase is counted once, in the order exact,
inside, topic, and the table shows how many come from each, because E1 cannot use (c).

Input:  data/processed/checklist_<run>.parquet
        data/processed/candidates_clean_<method>_<run>.parquet
        data/interim/bertopic_topic_words_<B2 or B3>_<run>.parquet   (loose match c)
        data/interim/token_forms_<run>.parquet, abbreviations_<run>.parquet   (normalising topic words)
Output: outputs/tables/evaluate_<run>/results_<methods>.csv         one row per list size and method
        outputs/tables/evaluate_<run>/results_by_early_count_<methods>.csv   the same, split by
                                                                    evaluate.early_groups
        outputs/tables/evaluate_<run>/phrases_<methods>.csv         every checklist phrase, whether each
                                                                    method's whole list contains it (in_<method>)
                                                                    and how it matches loosely (loose_<method>:
                                                                    exact, inside, topic or empty)
        outputs/tables/evaluate_<run>/loose_<methods>.csv           loose match per list size, method and
                                                                    word group (evaluate.word_groups, and all)
        outputs/tables/evaluate_<run>/results_random_lists_<methods>.csv   the results of each random list
        outputs/tables/evaluate_<run>/results_late_min51_<methods>.csv     the results again, for only the
                                                                    checklist phrases in at least
                                                                    evaluate.common_late_min_abstracts (51)
                                                                    late abstracts

Random comparison (E1_random): the 20 random lists of stage 06 are scored like any other
list, at the same sizes. In the results, the loose match and the results by early count,
they appear as one row per size (method E1_random): the mean over the lists, the standard
deviation (columns ending in _sd) and the number of lists. Each list's own rows are in
results_random_lists_<methods>.csv. They are left out of the phrases table.

A list shorter than the size of B2 or B3 is used whole, a warning is logged, and
phrases_in_list shows its actual size next to target_size.

Columns of the results
  size_from         the list that set the size (a full-list method, 'top <n>' or 'whole list')
  target_size       the size the list was cut to (empty = the whole list)
  phrases_in_list   phrases of the method that were compared
  found             checklist phrases among them
  share_found       found / size of the checklist (the main result)
  low_95, high_95   95% interval of share_found (bootstrap over checklist phrases)
  highest_possible  the largest share_found a list of this size could reach
  share_of_list     found / phrases_in_list

Usage:
    python scripts/12_evaluate.py [--methods B2 B3 ...] [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import (DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, method_family,
                        methods_with_input, repo_path, run_label, selected_methods)
from src.evaluation import (LOOSE_SOURCES, loose_chances, loose_found, loose_label, phrase_key, score_list,
                            topic_word_sets)
from src.io import read_parquet
from src.logging_setup import setup_logging
from src.normalise import load_resources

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
        results.append({"size_from": size_from, "method": method, "target_size": float("nan") if size is None else size, **row})
        for name, (low, high) in settings["early_groups"].items():
            in_group = checklist["early_abstracts"].between(low, high).to_numpy()
            by_group.append({"size_from": size_from, "method": method, "early_abstracts": name,
                             "checklist_phrases": int(in_group.sum()), "found": found[in_group].sum(),
                             "share_found": found[in_group].mean() if in_group.any() else float("nan")})
    return pd.DataFrame(results), pd.DataFrame(by_group)


def summarise_random_lists(table, config, by):
    """Replace the rows of the random comparison lists (E1_random_01 ...) by one row per
    family and row of the table (by): the mean of every number over the lists, the
    standard deviation of the counts and shares (columns ending in _sd) and the number of
    lists. The 95% intervals of single lists are not averaged. Returns (table with the
    summary rows, rows of the single lists)."""
    families = table["method"].map(lambda method: method_family(config, method))
    is_random = (families != table["method"]).to_numpy()
    if not is_random.any():
        return table, table.iloc[0:0]
    single = table[is_random].assign(method=families[is_random])
    numbers = [column for column in table.columns if column not in by + ["method"]
               and pd.api.types.is_numeric_dtype(table[column])]
    spread = [column for column in numbers if column.startswith(("found", "share", "from_", "phrases_in_list"))]
    grouped = single.groupby(by + ["method"], sort=False)
    summary = pd.concat([grouped[numbers].mean(), grouped[spread].std(ddof=1).add_suffix("_sd"),
                         grouped.size().rename("lists")], axis=1).reset_index()
    for column in ("low_95", "high_95"):
        if column in summary:
            summary[column] = float("nan")
    return pd.concat([table[~is_random], summary], ignore_index=True), table[is_random]


def evaluate_loose(candidates, checklist, settings, topic_sets):
    """The loose match for every row of the results, split by evaluate.word_groups.

    topic_sets: {method: list of word sets} for the methods in
    evaluate.loose_match_topic_methods. Returns (table, {method: label per checklist
    phrase for the whole list})."""
    sizes = {method: len(table) for method, table in candidates.items()}
    words = checklist["phrase"].str.split().str.len().to_numpy()
    groups = {"all": np.ones(len(checklist), dtype=bool)}
    groups.update({name: (words >= low) & (words <= high) for name, (low, high) in settings["word_groups"].items()})
    rows, labels = [], {}
    for size_from, method, size in comparisons(list(candidates), sizes, settings["full_list_methods"],
                                             settings["extra_list_sizes"]):
        chances = loose_chances(checklist["phrase"], candidates[method], size, topic_sets.get(method))
        loose, parts = loose_found(*chances)
        if size_from == WHOLE_LIST:
            labels[method] = [loose_label(*values) for values in zip(*chances)]
        for name, rows_in_group in groups.items():
            count = int(rows_in_group.sum())
            row = {"size_from": size_from, "method": method, "words": name, "checklist_phrases": count,
                   "found_exact": chances[0][rows_in_group].sum(), "found_loose": loose[rows_in_group].sum()}
            row.update({f"from_{source}": parts[source][rows_in_group].sum() for source in LOOSE_SOURCES})
            row["share_exact"] = row["found_exact"] / count if count else float("nan")
            row["share_loose"] = row["found_loose"] / count if count else float("nan")
            rows.append(row)
    return pd.DataFrame(rows), labels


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
    methods = selected_methods(args.methods, config, random_lists=True)
    methods = methods_with_input(config, methods, "clean", logger, explicit=bool(args.methods))
    settings = config["evaluate"]
    logger.info("Starting %s for methods %s", STAGE, methods)
    logger.info("Settings: %s", settings)

    out_dir = repo_path(config["paths"]["tables"]) / f"evaluate_{run_label(config)}"
    tag = "-".join(dict.fromkeys(method_family(config, method) for method in methods))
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
    short = results[results["target_size"].notna() & (results["phrases_in_list"] < results["target_size"])]
    for row in short.itertuples(index=False):
        logger.warning("%s has only %d phrases, fewer than the %s size %d; the whole list is used",
                       row.method, row.phrases_in_list, row.size_from, row.target_size)
    resources = load_resources(config)
    topic_sets = {method: topic_word_sets(read_parquet(data_file(config, "interim", f"bertopic_topic_words_{method}"),
                                                       columns=["topic", "phrase"]), resources)
                  for method in methods if method in settings["loose_match_topic_methods"]}
    loose, labels = evaluate_loose(candidates, checklist, settings, topic_sets)
    phrases = checklist.copy()
    for method, table in candidates.items():
        if method_family(config, method) != method:
            continue                                   # random lists are summarised, not listed per phrase
        listed = {phrase_key(phrase) for phrase in table["phrase"]}
        phrases[f"in_{method}"] = [phrase_key(phrase) in listed for phrase in phrases["phrase"]]
        phrases[f"loose_{method}"] = labels[method]

    common_min = settings["common_late_min_abstracts"]
    common = checklist[checklist["late_abstracts"] >= common_min].reset_index(drop=True)
    common_results = evaluate(candidates, common, settings, config["project"]["seed"])[0] if len(common) else None
    logger.info("Checklist phrases in at least %d late abstracts: %d of %d", common_min, len(common), len(checklist))

    results, random_results = summarise_random_lists(results, config, ["size_from"])
    by_group, _ = summarise_random_lists(by_group, config, ["size_from", "early_abstracts"])
    loose, _ = summarise_random_lists(loose, config, ["size_from", "words"])

    out_dir.mkdir(parents=True, exist_ok=True)
    if not random_results.empty:
        random_results.to_csv(out_dir / f"results_random_lists_{tag}.csv", index=False, float_format="%.4f")
    by_group.to_csv(out_dir / f"results_by_early_count_{tag}.csv", index=False, float_format="%.4f")
    phrases.to_csv(out_dir / f"phrases_{tag}.csv", index=False, float_format="%.2f")
    loose.to_csv(out_dir / f"loose_{tag}.csv", index=False, float_format="%.4f")
    results.to_csv(results_path, index=False, float_format="%.4f")
    if common_results is not None:
        common_results, _ = summarise_random_lists(common_results, config, ["size_from"])
        common_results.to_csv(out_dir / f"results_late_min{common_min}_{tag}.csv", index=False, float_format="%.4f")
        logger.info("Results for checklist phrases in at least %d late abstracts\n%s", common_min,
                    common_results.round(4).to_string(index=False))
    else:
        logger.warning("No checklist phrase is in %d or more late abstracts; no separate table written", common_min)

    logger.info("Results\n%s", results.round(4).to_string(index=False))
    logger.info("By number of early abstracts\n%s", by_group.round(4).to_string(index=False))
    logger.info("Loose match (next to the exact match, which is the main result)\n%s",
                loose.round(4).to_string(index=False))
    logger.info("Rows out: tables written to %s", out_dir)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
