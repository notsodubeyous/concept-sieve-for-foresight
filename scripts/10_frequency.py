"""Stage 10: how many documents mention each candidate, overall and per period.

A document is one work (title and abstract together), so a phrase in both the
title and the abstract of a work counts once.

Counts come from a sparse document-by-phrase matrix built from the mentions
of stage 09 (a document mentioning a phrase several times counts once).
Each phrase is then put in a frequency band (cut-offs in config).
Phrases never found in the text get the band 'not_found'.

Input:  data/processed/candidates_clean_<method>_<run>.parquet
        data/processed/mentions_<method>_<run>.parquet
        data/interim/works_<run>.parquet
Output: data/processed/frequency_<method>_<run>.parquet
            phrase, score, rank, doc_frequency, df_<period> ..., band
        outputs/tables/frequency_bands_<run>.csv   number of phrases per band and method

Usage:
    python scripts/10_frequency.py [--methods B2 B3 ...] [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import (DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, methods_with_input,
                        repo_path, run_label, selected_methods)
from src.io import iter_parquet_batches, read_parquet, write_parquet
from src.logging_setup import setup_logging
from src.text import period_labels

STAGE = "10_frequency"
NOT_FOUND = "not_found"


def frequency_file(config, method):
    return data_file(config, "processed", f"frequency_{method}")


def assign_band(doc_frequency, bands):
    """Name of the band whose [low, high] range contains doc_frequency (high null = no upper limit)."""
    if doc_frequency == 0:
        return NOT_FOUND
    for name, (low, high) in bands.items():
        if doc_frequency >= low and (high is None or doc_frequency <= high):
            return name
    return None


def document_phrase_matrix(mentions_path, doc_position, phrase_position, batch_size):
    """Sparse 0/1 matrix: rows = documents, columns = phrases, 1 if the document mentions the phrase."""
    rows, cols = [], []
    for batch in iter_parquet_batches(mentions_path, batch_size, columns=["doc_id", "phrase"]):
        rows.append(batch["doc_id"].map(doc_position).to_numpy(dtype=np.int64))
        cols.append(batch["phrase"].map(phrase_position).to_numpy(dtype=np.int64))
    rows = np.concatenate(rows) if rows else np.array([], dtype=np.int64)
    cols = np.concatenate(cols) if cols else np.array([], dtype=np.int64)
    matrix = sparse.coo_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                               shape=(len(doc_position), len(phrase_position))).tocsr()
    matrix.data[:] = 1  # several mentions in one document count once
    return matrix


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", help="Methods to process (default: methods.default in config).")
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
    bands = config["frequency"]["bands"]
    logger.info("Starting %s for methods %s", STAGE, methods)
    logger.info("Settings: bands=%s", bands)

    works = read_parquet(data_file(config, "interim", "works"), columns=["doc_id", "period"])
    doc_position = {doc_id: i for i, doc_id in enumerate(works["doc_id"])}
    periods = period_labels(config["years"]["start"], config["years"]["end"], config["periods"]["length_years"])
    period_rows = {period: (works["period"] == period).to_numpy() for period in periods}

    for method in methods:
        output_path = frequency_file(config, method)
        if output_path.exists() and not args.force:
            logger.info("%s: output exists, skipping (use --force to rerun): %s", method, output_path)
            continue

        candidates = read_parquet(candidates_file(config, method, "clean"), columns=["phrase", "score"])
        candidates["rank"] = np.arange(1, len(candidates) + 1)
        phrase_position = {phrase: i for i, phrase in enumerate(candidates["phrase"])}
        mentions_path = data_file(config, "processed", f"mentions_{method}")
        matrix = document_phrase_matrix(mentions_path, doc_position, phrase_position,
                                        config["mentions"]["rows_per_batch"])

        candidates["doc_frequency"] = np.asarray(matrix.sum(axis=0)).ravel()
        for period in periods:
            candidates[f"df_{period}"] = np.asarray(matrix[period_rows[period]].sum(axis=0)).ravel()
        candidates["band"] = [assign_band(df, bands) for df in candidates["doc_frequency"]]
        write_parquet(candidates, output_path)
        logger.info("%s: rows in %d phrases, %d documents; rows out %d -> %s",
                    method, len(candidates), matrix.shape[0], len(candidates), output_path)
        logger.info("%s: phrases per band %s", method, candidates["band"].value_counts().to_dict())

    # summary table over every method that has a frequency file
    summary = []
    for method in config["methods"]["all"]:
        path = frequency_file(config, method)
        if path.exists():
            counts = read_parquet(path, columns=["band"])["band"].value_counts()
            for band, count in counts.items():
                summary.append({"method": method, "band": band, "phrases": int(count)})
    if summary:
        table = pd.DataFrame(summary).pivot(index="method", columns="band", values="phrases").fillna(0).astype(int)
        table_path = repo_path(config["paths"]["tables"]) / f"frequency_bands_{run_label(config)}.csv"
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(table_path)
        logger.info("Band summary written to %s", table_path)

    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
