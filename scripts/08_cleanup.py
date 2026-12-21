"""Stage 08: clean-up for every method's candidate list.

Rules (see src/normalise.py): lowercase except abbreviations, join singular
and plural, join hyphen and spacing variants, replace abbreviations by the full
form defined in the corpus (Schwartz and Hearst). No merging by context or meaning.
The rules use only corpus counts from stage 03, so the result for one method
does not depend on any other method.

Input:  data/interim/candidates_raw_<method>_<run>.parquet  phrase, score
        data/interim/token_forms_<run>.parquet, abbreviations_<run>.parquet
Output: data/processed/candidates_clean_<method>_<run>.parquet  phrase, score, n_variants
        data/interim/variants_<method>_<run>.parquet            raw_phrase, phrase

Usage:
    python scripts/08_cleanup.py [--methods E1 E2 ...] [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, repo_path,
                        selected_methods)
from src.io import read_parquet, write_parquet
from src.logging_setup import setup_logging
from src.normalise import clean_phrase, load_resources

STAGE = "08_cleanup"


def keep_phrase(phrase, settings):
    if len(phrase) < settings["min_phrase_chars"]:
        return False
    if settings["drop_numbers_only"] and phrase.replace(" ", "").isdigit():
        return False
    return True


def clean_candidates(raw, resources, settings):
    """Return (clean candidates, variant map)."""
    variants = raw[["phrase"]].rename(columns={"phrase": "raw_phrase"})
    variants["phrase"] = [clean_phrase(phrase, resources) for phrase in variants["raw_phrase"]]
    keep = variants["phrase"].map(lambda phrase: keep_phrase(phrase, settings)).astype(bool)
    variants = variants[keep]  # a boolean Series, so an empty candidate list also works

    scored = raw.rename(columns={"phrase": "raw_phrase"}).merge(variants, on="raw_phrase")
    clean = scored.groupby("phrase", as_index=False).agg(score=("score", settings["merge_score"]),
                                                         n_variants=("raw_phrase", "nunique"))
    clean = clean.sort_values(["score", "phrase"], ascending=[False, True]).reset_index(drop=True)
    return clean, variants.reset_index(drop=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", help="Methods to clean (default: methods.default in config).")
    parser.add_argument("--force", action="store_true", help="Run even if the outputs already exist.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(STAGE, repo_path(config["paths"]["logs"]))
    start_time = time.time()
    methods = selected_methods(args.methods, config)
    logger.info("Starting %s for methods %s", STAGE, methods)
    logger.info("Settings: %s", config["cleanup"])

    resources = None
    for method in methods:
        output_path = candidates_file(config, method, "clean")
        if output_path.exists() and not args.force:
            logger.info("%s: output exists, skipping (use --force to rerun): %s", method, output_path)
            continue
        if resources is None:
            resources = load_resources(config)
            logger.info("Loaded clean-up resources: %d words kept in capitals, %d abbreviations with a full form",
                        len(resources["abbreviation_forms"]), len(resources["abbreviation_full_forms"]))

        raw = read_parquet(candidates_file(config, method, "raw"))
        clean, variants = clean_candidates(raw, resources, config["cleanup"])
        write_parquet(variants, data_file(config, "interim", f"variants_{method}"))
        write_parquet(clean, output_path)
        logger.info("%s: rows in %d raw phrases; rows out %d clean phrases (%d raw phrases dropped) -> %s",
                    method, len(raw), len(clean), len(raw) - len(variants), output_path)

    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
