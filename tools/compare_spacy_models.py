"""Compare stage 03's noun phrases from two spaCy models (not part of the pipeline).

Runs the same noun-phrase extraction as stage 03 (src/text.py, settings in
config nlp.noun_phrases, spaCy reading the text with the recased title) with two
models on a random set of works, and reports
- how many noun-phrase occurrences (same phrase at the same position) each model
  finds, how many both find and how many only one finds,
- how many distinct phrases each model finds and how many only one finds,
- examples of differences: a phrase one model finds with what the other model
  finds at the overlapping position (or nothing).
Nothing is written except the log; the pipeline's model (nlp.spacy_model) is not changed.

Input:  data/interim/works_<run>.parquet (stage 02)
Both models must be installed, for example: python -m spacy download en_core_web_lg

Usage:
    python tools/compare_spacy_models.py [--models en_core_web_sm en_core_web_lg] [--n-docs 300]
                                         [--n-examples 20] [--config path/to/config.yaml]
"""

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import spacy

from src.config import DEFAULT_CONFIG_PATH, data_file, load_config, repo_path
from src.io import read_parquet
from src.logging_setup import setup_logging
from src.recase import tagging_text
from src.text import noun_phrase_regex, noun_phrases_in_sentence

STAGE = "compare_spacy_models"


def noun_phrase_occurrences(model_name, doc_ids, texts, config):
    """Set of (doc_id, start_char, end_char, phrase) found with one model, as in stage 03."""
    nlp_config = config["nlp"]
    settings = nlp_config["noun_phrases"]
    pattern = noun_phrase_regex(settings)
    nlp = spacy.load(model_name, disable=["ner", "lemmatizer"])
    found = set()
    for doc_id, doc in zip(doc_ids, nlp.pipe(texts, batch_size=nlp_config["batch_size"])):
        for sentence in doc.sents:
            for phrase, start_char, end_char in noun_phrases_in_sentence(sentence, settings, pattern):
                found.add((doc_id, start_char, end_char, phrase))
    return found


def overlapping(occurrence, others_by_doc):
    """Phrases of the other model in the same document whose position overlaps this occurrence."""
    doc_id, start_char, end_char, _ = occurrence
    return [phrase for other_start, other_end, phrase in others_by_doc.get(doc_id, [])
            if other_start < end_char and start_char < other_end]


def by_doc(occurrences):
    grouped = {}
    for doc_id, start_char, end_char, phrase in occurrences:
        grouped.setdefault(doc_id, []).append((start_char, end_char, phrase))
    return grouped


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs=2, default=["en_core_web_sm", "en_core_web_lg"], help="Two spaCy models.")
    parser.add_argument("--n-docs", type=int, default=300, help="Number of works to compare.")
    parser.add_argument("--n-examples", type=int, default=20, help="Number of example differences to show.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(STAGE, repo_path(config["paths"]["logs"]))
    start_time = time.time()
    model_a, model_b = args.models
    logger.info("Comparing noun phrases of %s and %s; settings: %s", model_a, model_b, config["nlp"]["noun_phrases"])

    works = read_parquet(data_file(config, "interim", "works"), columns=["doc_id", "text", "title_recased"])
    n_docs = min(args.n_docs, len(works))
    if n_docs < args.n_docs:
        logger.warning("Only %d works available, comparing all of them", n_docs)
    works = works.sample(n=n_docs, random_state=config["project"]["seed"]).sort_values("doc_id")
    doc_ids = works["doc_id"].tolist()
    texts = [tagging_text(text, title) for text, title in zip(works["text"], works["title_recased"])]

    found_a = noun_phrase_occurrences(model_a, doc_ids, texts, config)
    found_b = noun_phrase_occurrences(model_b, doc_ids, texts, config)
    only_a, only_b, both = found_a - found_b, found_b - found_a, found_a & found_b
    union = len(found_a | found_b)
    logger.info("Documents compared: %d", n_docs)
    logger.info("Noun-phrase occurrences: %s %d, %s %d, both %d, only %s %d, only %s %d (%.1f%% of all differ)",
                model_a, len(found_a), model_b, len(found_b), len(both), model_a, len(only_a), model_b, len(only_b),
                100 * (len(only_a) + len(only_b)) / max(union, 1))
    phrases_a = {phrase.lower() for _, _, _, phrase in found_a}
    phrases_b = {phrase.lower() for _, _, _, phrase in found_b}
    logger.info("Distinct phrases (lowercased): %s %d, %s %d, only %s %d, only %s %d",
                model_a, len(phrases_a), model_b, len(phrases_b), model_a, len(phrases_a - phrases_b),
                model_b, len(phrases_b - phrases_a))

    grouped_a, grouped_b = by_doc(found_a), by_doc(found_b)
    differences = [(model_a, occurrence, overlapping(occurrence, grouped_b)) for occurrence in sorted(only_a)]
    differences += [(model_b, occurrence, overlapping(occurrence, grouped_a)) for occurrence in sorted(only_b)]
    examples = random.Random(config["project"]["seed"]).sample(differences, min(args.n_examples, len(differences)))
    lines = []
    for model, (doc_id, start_char, end_char, phrase), other in examples:
        other_model = model_b if model == model_a else model_a
        lines.append(f"  {doc_id}: {model} '{phrase}' | {other_model} "
                     f"{' / '.join(repr(p) for p in other) if other else 'nothing here'}")
    logger.info("%d example differences:\n%s", len(examples), "\n".join(lines))
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
