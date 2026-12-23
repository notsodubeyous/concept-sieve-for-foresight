"""Stage 05: build the checklist that stage 12 uses to compare the methods.

The checklist holds the phrases that were rare in the early window and common in the
late one. It is made by plain counting and never reads any method's output, so it
favours no method. Run it before the methods, and settle its settings
(checklist in config.yaml) before looking at any method's result.

Steps
1. Find every noun phrase of min_words to max_words words that is common in the late
   window: adjacent adjectives and nouns ending in a noun (spaCy tags, see
   checklist.noun_phrase_tags), adapted from Justeson and Katz (1995) without their
   pattern for prepositions, with no stopword or punctuation inside. Each late paper is
   tagged once with nlp.spacy_model (recased titles, as in stage 03); the tags are saved
   and reused while the tagged texts and the spaCy model stay the same.
2. Count the early abstracts that mention it. Keep it when that number is in
   early_abstracts. Phrases with no early mention are left out, because no method could
   have found them.
3. Keep it when enough late abstracts mention it and its share of all abstracts grew.
4. Drop phrases that fail the shared phrase filter (cleanup.phrase_filter), single words
   that are common in everyday English (single_word_max_zipf, wordfreq package) and
   pieces of longer checklist phrases. A single word can be such a piece.
5. Boilerplate, after those filters: for each phrase, the checklist.boilerplate_context_words
   (2) words before and after its first mention in each late abstract are taken. The
   phrase is dropped when checklist.boilerplate_min_share (30%) or more of its late
   abstracts have exactly the same words around it (as in a repeated template sentence).

Both windows are normalised with the early window's word counts, the same ones stage 08
uses for the methods.

Input:  data/interim/works_<early run>.parquet, works_<late run>.parquet
        data/interim/token_forms_<early run>.parquet, abbreviations_<early run>.parquet
Saved:  data/interim/checklist_tags_<late run>.parquet (+ .json): one spaCy tag per word of
            each late paper, reused while valid (--force-tags tags again)
Output: data/processed/checklist_<early run>.parquet
            phrase, early_abstracts, late_abstracts, growth
        outputs/tables/checklist_<early run>/checklist.csv   the same table
        outputs/tables/checklist_<early run>/dropped.csv     every phrase that passed the counts but was
                                                             dropped in steps 4 and 5, with the reason
        outputs/tables/checklist_<early run>/sizes.csv       checklist size for other late cut-offs

Usage:
    python scripts/05_checklist.py [--force] [--force-tags] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.checklist import (boilerplate_share, common_single_word, documents_and_contexts, documents_with,
                           find_fragments, frequent_phrases, load_or_build_tags, noun_phrases)
from src.config import DEFAULT_CONFIG_PATH, data_file, load_config, repo_path, run_label
from src.io import iter_parquet_batches, write_parquet
from src.logging_setup import setup_logging
from src.normalise import keep_phrase, load_resources
from src.text import load_stopwords

STAGE = "05_checklist"
COLUMNS = ["phrase", "early_abstracts", "late_abstracts", "growth"]


def reader(path, batch_size):
    """A function that gives a new iterator of (text, abstract_start) over a works file."""
    def read():
        for works in iter_parquet_batches(path, batch_size, columns=["text", "abstract_start"]):
            for text, abstract_start in zip(works["text"], works["abstract_start"]):
                yield text, int(abstract_start)
    return read


def tagged_reader(works_path, tags_path, batch_size):
    """A function that gives a new iterator of (text, abstract_start, tags) over a works
    file and its saved word tags (same papers in the same order)."""
    def read():
        works_batches = iter_parquet_batches(works_path, batch_size, columns=["doc_id", "text", "abstract_start"])
        tag_batches = iter_parquet_batches(tags_path, batch_size, columns=["doc_id", "tags"])
        for works, tags in zip(works_batches, tag_batches):
            if works["doc_id"].tolist() != tags["doc_id"].tolist():
                raise ValueError(f"Saved tags in {tags_path} are not in the order of {works_path}; rerun with --force-tags")
            for text, abstract_start, tag_string in zip(works["text"], works["abstract_start"], tags["tags"]):
                yield text, int(abstract_start), tag_string.split(" ") if tag_string else []
    return read


def load_tagger(nlp_settings, settings):
    """The spaCy model of stage 03 with only the parts needed for tagging."""
    import spacy

    name = nlp_settings["spacy_model"]
    keep = set(settings["tagger_components"])
    return spacy.load(name, exclude=[part for part in spacy.info(name)["pipeline"] if part not in keep])


def drop_reasons(table, late_documents, settings, phrase_filter, contexts=None):
    """Why each phrase of the table is dropped in steps 4 and 5 (None = kept), as a list.
    contexts: the words around each phrase's first late mentions (documents_and_contexts);
    without them the boilerplate rule is not applied."""
    reasons = {}
    for phrase in table["phrase"]:
        if not keep_phrase(phrase, phrase, phrase_filter):
            reasons[phrase] = "phrase filter"
        elif common_single_word(phrase, settings["single_word_max_zipf"]):
            reasons[phrase] = "common English word"
    left = {phrase: late_documents[phrase] for phrase in table["phrase"] if phrase not in reasons}
    for fragment, longer in find_fragments(left, settings["fragment_min_share"]).items():
        reasons[fragment] = f"part of: {longer}"
    for phrase in table["phrase"] if contexts is not None else []:
        if phrase not in reasons:
            share, (before, after) = boilerplate_share(contexts[phrase])
            if share >= settings["boilerplate_min_share"]:
                reasons[phrase] = f"boilerplate: {share:.0%} of its late abstracts have '{before} _ {after}'"
    return [reasons.get(phrase) for phrase in table["phrase"]]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="Run even if the output already exists.")
    parser.add_argument("--force-tags", action="store_true",
                        help="Tag the late papers again even if the saved tags are still valid.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    early, late = load_config(args.config, "early"), load_config(args.config, "late")
    logger = setup_logging(STAGE, repo_path(early["paths"]["logs"]))
    start_time = time.time()
    logger.info("Starting %s", STAGE)

    output_path = data_file(early, "processed", "checklist")
    if output_path.exists() and not args.force:
        logger.info("Output exists, skipping (use --force to rerun): %s", output_path)
        return

    settings = early["checklist"]
    logger.info("Settings: %s", settings)
    stopwords = load_stopwords(settings["stopwords"])
    resources = load_resources(early)

    works = {name: data_file(config, "interim", "works") for name, config in (("early", early), ("late", late))}
    read = {name: reader(path, early["mentions"]["docs_per_chunk"]) for name, path in works.items()}
    totals = {name: sum(1 for _ in read[name]()) for name in read}
    logger.info("Rows in: %d early abstracts, %d late abstracts", totals["early"], totals["late"])

    nlp_settings = late["nlp"]
    tags_path = data_file(late, "interim", "checklist_tags")
    load_or_build_tags(lambda: iter_parquet_batches(works["late"], nlp_settings["docs_per_chunk"],
                                                    columns=["doc_id", "text", "title_recased"]),
                       tags_path, load_tagger(nlp_settings, settings), nlp_settings["spacy_model"],
                       nlp_settings["batch_size"], args.force_tags, logger)

    def phrases_of(text, abstract_start, tags):
        return noun_phrases(text, abstract_start, tags, resources, stopwords, settings)

    cutoffs = sorted({settings["late_min_abstracts"], *settings["late_min_options"]})
    read_tagged = tagged_reader(works["late"], tags_path, nlp_settings["docs_per_chunk"])
    common = set(frequent_phrases(read_tagged, cutoffs[0], phrases_of).values())
    logger.info("Step 1: %d phrases in at least %d late abstracts", len(common), cutoffs[0])

    early_counts = documents_with(common, read["early"](), resources)
    low, high = settings["early_abstracts"]
    rare = [phrase for phrase in sorted(common) if low <= early_counts[phrase] <= high]
    logger.info("Step 2: %d of them in %d to %d early abstracts (%d in none, %d in more)", len(rare), low, high,
                sum(early_counts[phrase] == 0 for phrase in common),
                sum(early_counts[phrase] > high for phrase in common))

    late_documents, contexts = documents_and_contexts(rare, read["late"](), resources,
                                                      settings["boilerplate_context_words"])
    table = pd.DataFrame({"phrase": rare, "early_abstracts": [early_counts[phrase] for phrase in rare],
                          "late_abstracts": [len(late_documents[phrase]) for phrase in rare]})
    table["growth"] = ((table["late_abstracts"] / max(totals["late"], 1))
                       / (table["early_abstracts"] / max(totals["early"], 1)))
    table = table[table["growth"] > settings["min_growth"]]

    sizes = []
    for cutoff in cutoffs:
        passed = table[table["late_abstracts"] >= cutoff].reset_index(drop=True)
        passed["reason"] = drop_reasons(passed, late_documents, settings, early["cleanup"]["phrase_filter"], contexts)
        kept = passed["reason"].isna()
        sizes.append({"late_min_abstracts": cutoff, "passed_counts": len(passed), "checklist": int(kept.sum())})
        if cutoff == settings["late_min_abstracts"]:
            checklist = passed.loc[kept, COLUMNS].sort_values(["late_abstracts", "phrase"], ascending=[False, True])
            dropped = passed[~kept].sort_values(["late_abstracts", "phrase"], ascending=[False, True])
    sizes = pd.DataFrame(sizes)

    write_parquet(checklist.reset_index(drop=True), output_path)
    out_dir = repo_path(early["paths"]["tables"]) / f"checklist_{run_label(early)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    checklist.to_csv(out_dir / "checklist.csv", index=False, float_format="%.2f")
    dropped.to_csv(out_dir / "dropped.csv", index=False, float_format="%.2f")
    sizes.to_csv(out_dir / "sizes.csv", index=False)

    logger.info("Steps 3 and 4: %d phrases passed the counts, %d dropped %s", len(checklist) + len(dropped), len(dropped),
                dropped["reason"].str.replace(r"^part of: .*", "part of a longer phrase", regex=True)
                .str.replace(r"^boilerplate: .*", "boilerplate", regex=True)
                .value_counts().to_dict())
    logger.info("Checklist size for each late cut-off:\n%s", sizes.to_string(index=False))
    logger.info("Most common checklist phrases:\n%s", checklist.head(30).to_string(index=False))
    if len(checklist) < settings["min_phrases_warning"]:
        logger.warning("Only %d phrases on the checklist: shares based on so few phrases are unstable", len(checklist))
    logger.info("Rows out: %d phrases written to %s; tables in %s", len(checklist), output_path, out_dir)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
