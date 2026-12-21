"""Stage 06 (E3): own candidate extraction method. PLACEHOLDER.

The method is not designed yet. This script already reads the shared inputs,
calls src/own_method.py and writes the standard output, so E3 can be added
later without changing any other stage:

    python scripts/06_extract_own.py
    python scripts/08_cleanup.py --methods E3
    python scripts/09_mentions.py --methods E3
    python scripts/10_frequency.py --methods E3
    python scripts/11_compare.py --methods E1 E2 E3 B1 B2

Remember to add E3 to methods.default in config.yaml once it works.

Input:  data/interim/works_<run>.parquet, sentences_<run>.parquet, noun_phrases_<run>.parquet
Output: data/interim/candidates_raw_E3_<run>.parquet   phrase, score

Usage:
    python scripts/06_extract_own.py [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, repo_path
from src.io import read_parquet, write_parquet
from src.logging_setup import setup_logging
from src.own_method import extract_candidates

STAGE = "06_extract_own"
METHOD = "E3"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="Run even if the output already exists.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(STAGE, repo_path(config["paths"]["logs"]))
    start_time = time.time()
    logger.info("Starting %s (%s)", STAGE, METHOD)

    output_path = candidates_file(config, METHOD, "raw")
    if output_path.exists() and not args.force:
        logger.info("Output exists, skipping (use --force to rerun): %s", output_path)
        return

    logger.info("Settings: %s", config["own_method"])
    works = read_parquet(data_file(config, "interim", "works"), columns=["doc_id", "year", "period", "text"])
    sentences = read_parquet(data_file(config, "interim", "sentences"))
    noun_phrases = read_parquet(data_file(config, "interim", "noun_phrases"))
    logger.info("Rows in: %d documents", len(works))

    candidates = extract_candidates(works, sentences, noun_phrases, config)
    if list(candidates.columns) != ["phrase", "score"]:
        raise ValueError(f"E3 must return columns ['phrase', 'score'], got {list(candidates.columns)}")
    candidates = candidates.sort_values(["score", "phrase"], ascending=[False, True]).reset_index(drop=True)
    write_parquet(candidates, output_path)

    logger.info("Rows out: %d phrases written to %s", len(candidates), output_path)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
