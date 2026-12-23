"""Stage 09: find every mention of every cleaned candidate in every document.

One shared step for all methods: the phrases of all selected methods are
searched together in one pass over the corpus (src/matching.py), and each
mention is then written once for every selected method that has the phrase.

Input:  data/processed/candidates_clean_<method>_<run>.parquet
        data/interim/works_<run>.parquet, sentences_<run>.parquet
        data/interim/token_forms_<run>.parquet, abbreviations_<run>.parquet
Output: data/processed/mentions_<method>_<run>.parquet
        phrase, doc_id, sentence_index, period, section, start_char, end_char, matched_text, method
        section is 'title' or 'abstract' (from abstract_start in stage 02)
        data/processed/zero_mentions_<method>_<run>.parquet
        every candidate never found in the text: phrase, score, rank, raw_variants
        (this should be close to zero; the log shows the count and examples)

Usage:
    python scripts/09_mentions.py [--methods B2 B3 ...] [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyarrow as pa

from src.config import (DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, methods_with_input,
                        repo_path, selected_methods)
from src.io import ParquetChunkWriter, iter_parquet_batches, read_parquet, read_parquet_for_docs, write_parquet
from src.logging_setup import setup_logging
from src.matching import build_phrase_index, find_mentions, section_of, sentence_index_of
from src.normalise import load_resources

STAGE = "09_mentions"
MENTION_SCHEMA = pa.schema([
    ("phrase", pa.string()), ("doc_id", pa.string()), ("sentence_index", pa.int32()),
    ("period", pa.string()), ("section", pa.string()), ("start_char", pa.int32()), ("end_char", pa.int32()),
    ("matched_text", pa.string()), ("method", pa.string()),
])


def mentions_file(config, method):
    return data_file(config, "processed", f"mentions_{method}")


def load_candidates(config, method):
    """Cleaned candidates of a method with their rank, limited to the top-ranked ones if set in config."""
    clean = read_parquet(candidates_file(config, method, "clean"), columns=["phrase", "score"])
    clean["rank"] = range(1, len(clean) + 1)
    limit = config["mentions"]["max_candidates_per_method"]
    if limit is not None:
        clean = clean.head(limit)
    return clean


def save_zero_mentions(config, method, candidates, found, logger):
    """Save and log every candidate of a method that was never found in the text."""
    zero = candidates[~candidates["phrase"].isin(found)].copy()
    variants = read_parquet(data_file(config, "interim", f"variants_{method}"))
    raw_variants = variants.groupby("phrase")["raw_phrase"].agg(lambda forms: " | ".join(sorted(forms)))
    zero["raw_variants"] = zero["phrase"].map(raw_variants)
    path = data_file(config, "processed", f"zero_mentions_{method}")
    write_parquet(zero, path)
    share = 100 * len(zero) / max(len(candidates), 1)
    logger.info("%s: %d of %d candidates (%.2f%%) have zero mentions -> %s",
                method, len(zero), len(candidates), share, path)
    if len(zero):
        examples = zero.head(config["mentions"]["zero_mention_examples"])
        logger.warning("%s: zero-mention examples (phrase <- raw forms):\n%s", method,
                       "\n".join(f"  {p} <- {v}" for p, v in zip(examples["phrase"], examples["raw_variants"])))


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
    logger.info("Starting %s for methods %s", STAGE, methods)
    logger.info("Settings: %s", config["mentions"])

    if not args.force:
        done = [method for method in methods if mentions_file(config, method).exists()]
        for method in done:
            logger.info("%s: output exists, skipping (use --force to rerun): %s", method, mentions_file(config, method))
        methods = [method for method in methods if method not in done]
    if not methods:
        logger.info("Nothing to do.")
        return

    candidates_by_method = {method: load_candidates(config, method) for method in methods}
    phrases_by_method = {method: set(table["phrase"]) for method, table in candidates_by_method.items()}
    all_phrases = set().union(*phrases_by_method.values())
    for method, phrases in phrases_by_method.items():
        logger.info("%s: %d phrases to search", method, len(phrases))
    phrase_index, max_tokens = build_phrase_index(all_phrases)
    resources = load_resources(config)

    works_path = data_file(config, "interim", "works")
    sentences_path = data_file(config, "interim", "sentences")
    docs_in = 0
    found_phrases = {method: set() for method in methods}

    with ExitStack() as stack:
        writers = {method: stack.enter_context(ParquetChunkWriter(mentions_file(config, method), MENTION_SCHEMA))
                   for method in methods}
        for works in iter_parquet_batches(works_path, config["mentions"]["docs_per_chunk"],
                                          columns=["doc_id", "period", "text", "abstract_start"]):
            sentences = read_parquet_for_docs(sentences_path, works["doc_id"].tolist(),
                                              columns=["doc_id", "start_char"])
            sentence_starts = {doc_id: sorted(group["start_char"]) for doc_id, group in sentences.groupby("doc_id")}
            rows = {method: [] for method in methods}

            for doc_id, period, text, abstract_start in zip(works["doc_id"], works["period"], works["text"],
                                                            works["abstract_start"]):
                starts = sentence_starts.get(doc_id, [0])
                abstract_start = int(abstract_start)
                for phrase, start_char, end_char, matched_text in find_mentions(text, phrase_index, max_tokens,
                                                                                resources, abstract_start):
                    row = {"phrase": phrase, "doc_id": doc_id, "sentence_index": sentence_index_of(start_char, starts),
                           "period": period, "section": section_of(start_char, abstract_start),
                           "start_char": start_char, "end_char": end_char, "matched_text": matched_text}
                    for method in methods:
                        if phrase in phrases_by_method[method]:
                            rows[method].append({**row, "method": method})
                            found_phrases[method].add(phrase)

            for method in methods:
                writers[method].write(rows[method])
            docs_in += len(works)
            logger.info("Processed %d documents", docs_in)

    logger.info("Rows in: %d documents, %d distinct phrases", docs_in, len(all_phrases))
    for method in methods:
        logger.info("%s: rows out %d mentions -> %s", method, writers[method].rows_written,
                    mentions_file(config, method))
        save_zero_mentions(config, method, candidates_by_method[method], found_phrases[method], logger)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
