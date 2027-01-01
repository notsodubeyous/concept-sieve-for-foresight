"""Stage 08: clean-up for every method's candidate list.

Rules (see src/normalise.py): lowercase except abbreviations, join singular
and plural, hyphens become spaces (words are never joined), replace abbreviations
by the full form defined in the corpus (Schwartz and Hearst). Phrases that differ
only in spacing ('micro satellite', 'microsatellite') share one matching key and
become one candidate, shown in the form of its highest-scoring raw variant.
No merging by context or meaning.

Then one phrase filter for all methods (cleanup.phrase_filter), before mention
finding. A raw phrase is dropped when
- it contains a math or unit symbol (= – ± × ° ⊙ ..., or any Unicode math symbol),
- its cleaned form does not start and end with a word (a token with a letter,
  which includes digit+letter tokens such as 3D; a plain number is not a word), or
- its cleaned form has no word with at least min_letters_in_one_word letters.
The log shows how many phrases each method loses, with examples.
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
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import (DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, repo_path,
                        selected_methods)
from src.io import read_parquet, write_parquet
from src.logging_setup import setup_logging
from src.normalise import clean_phrase, load_resources, match_key
from src.text import rank_phrases

STAGE = "08_cleanup"


def has_symbol(raw_phrase, settings):
    return any(char in settings["symbols"] or unicodedata.category(char) in settings["symbol_categories"]
               for char in raw_phrase)


def keep_phrase(raw_phrase, phrase, settings):
    """The phrase filter (see the module docstring)."""
    words = phrase.split()
    if not words or has_symbol(raw_phrase, settings):
        return False
    if not (any(char.isalpha() for char in words[0]) and any(char.isalpha() for char in words[-1])):
        return False
    return any(sum(char.isalpha() for char in word) >= settings["min_letters_in_one_word"] for word in words)


def clean_candidates(raw, resources, settings, seed):
    """Return (clean candidates, variant map, dropped raw phrases)."""
    variants = raw[["phrase"]].rename(columns={"phrase": "raw_phrase"})
    variants["phrase"] = [clean_phrase(phrase, resources) for phrase in variants["raw_phrase"]]
    keep = pd.Series([keep_phrase(raw_phrase, phrase, settings["phrase_filter"])
                      for raw_phrase, phrase in zip(variants["raw_phrase"], variants["phrase"])],
                     index=variants.index, dtype=bool)
    dropped = variants[~keep]
    variants = variants[keep]  # a boolean Series, so an empty candidate list also works

    # variants that differ only in spacing share a matching key and become one candidate,
    # shown in the form of its highest-scoring raw variant (ties: seeded order)
    variants = variants.assign(key=[match_key(phrase.split()) for phrase in variants["phrase"]])
    scored = raw.rename(columns={"phrase": "raw_phrase"}).merge(variants, on="raw_phrase")
    best_first = rank_phrases(scored.rename(columns={"phrase": "shown", "raw_phrase": "phrase"}), seed)
    shown = best_first.drop_duplicates("key").set_index("key")["shown"]
    scored = scored.assign(phrase=scored["key"].map(shown))
    clean = scored.groupby("phrase", as_index=False).agg(score=("score", settings["merge_score"]),
                                                         n_variants=("raw_phrase", "nunique"))
    clean = rank_phrases(clean, seed)
    variants = variants.assign(phrase=variants["key"].map(shown)).drop(columns="key")
    return clean, variants.reset_index(drop=True), dropped.reset_index(drop=True)


def log_dropped(method, raw, dropped, config, logger):
    """Log how many raw phrases the phrase filter removed, with seeded random examples."""
    share = 100 * len(dropped) / max(len(raw), 1)
    logger.info("%s: phrase filter dropped %d of %d raw phrases (%.1f%%)", method, len(dropped), len(raw), share)
    if len(dropped):
        n_examples = min(config["cleanup"]["phrase_filter"]["examples_in_log"], len(dropped))
        examples = dropped.sample(n=n_examples, random_state=config["project"]["seed"])
        logger.info("%s: dropped examples (raw phrase -> cleaned):\n%s", method,
                    "\n".join(f"  {raw_phrase} -> {phrase}" for raw_phrase, phrase
                              in zip(examples["raw_phrase"], examples["phrase"])))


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
        clean, variants, dropped = clean_candidates(raw, resources, config["cleanup"], config["project"]["seed"])
        log_dropped(method, raw, dropped, config, logger)
        write_parquet(variants, data_file(config, "interim", f"variants_{method}"))
        write_parquet(clean, output_path)
        logger.info("%s: rows in %d raw phrases; rows out %d clean phrases (%d raw phrases dropped) -> %s",
                    method, len(raw), len(clean), len(dropped), output_path)

    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
