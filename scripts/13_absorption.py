"""Stage 13: did B2's topics absorb the rare concepts that later grew?

Hypothesis: topic modelling absorbs rare concepts that later grow. For every checklist
phrase (stage 05) this stage finds the early papers that contain it and the B2 topic of
each paper, and gives the phrase exactly one label:

  kept       the phrase is in B2's cleaned list (exact match, as in stage 12)
  absorbed   not kept, and all its early papers are in B2 topics
  set aside  not kept, and all its early papers are B2 outliers (topic -1)
  mixed      not kept, with papers in both

For every phrase that is not kept it also records whether B3 lists it (exact match), and
for every phrase whether B2 has it by the loose match of stage 12.

The early papers of a phrase are found with the same counting code as stage 05
(src/checklist.py documents_with, early resources), so their number must equal the
checklist's early_abstracts; the stage stops with an error if it does not. Only saved
outputs are read: BERTopic is not run again. Run after stage 08. No method reads this
stage's output or the checklist.

Input:  data/processed/checklist_<run>.parquet
        data/interim/works_<run>.parquet
        data/interim/token_forms_<run>.parquet, abbreviations_<run>.parquet
        data/interim/bertopic_doc_topics_B2_<run>.parquet, bertopic_topic_words_B2_<run>.parquet
        data/processed/candidates_clean_B2_<run>.parquet, candidates_clean_B3_<run>.parquet
Output: outputs/tables/absorption_<run>/phrases.csv   one row per checklist phrase:
            phrase, early_abstracts, label, early_doc_ids, topics, topic_sizes, in_B3, B2_loose
            (lists are separated by ';', in the same order as early_doc_ids)
        outputs/tables/absorption_<run>/labels.csv    number and share of phrases per label, and how
                                                      many of them B3 lists
        outputs/tables/absorption_<run>/outliers.csv  share of ALL early papers that are B2 outliers,
                                                      as a point of comparison

Usage:
    python scripts/13_absorption.py [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.checklist import documents_with
from src.config import (DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, methods_with_input,
                        repo_path, run_label)
from src.evaluation import loose_chances, loose_label, phrase_key, topic_word_sets
from src.io import iter_parquet_batches, read_parquet
from src.logging_setup import setup_logging
from src.normalise import load_resources

STAGE = "13_absorption"
OUTLIER_TOPIC = -1
LABELS = ["kept", "absorbed", "set aside", "mixed"]


def absorption_label(kept, topics):
    """One label for a phrase from whether B2 lists it and the B2 topics of its early papers."""
    if kept:
        return "kept"
    if not topics:
        raise ValueError("a checklist phrase has no early papers")
    outliers = sum(topic == OUTLIER_TOPIC for topic in topics)
    if outliers == 0:
        return "absorbed"
    if outliers == len(topics):
        return "set aside"
    return "mixed"


def early_papers(phrases, works_path, resources, batch_size):
    """{phrase: sorted list of early doc_ids that mention it}, counted as in stage 05."""
    doc_ids = []

    def documents():
        for works in iter_parquet_batches(works_path, batch_size, columns=["doc_id", "text", "abstract_start"]):
            doc_ids.extend(works["doc_id"])
            yield from zip(works["text"], (int(start) for start in works["abstract_start"]))

    positions = documents_with(phrases, documents(), resources, keep_ids=True)
    return {phrase: sorted(doc_ids[position] for position in positions.get(phrase, ())) for phrase in phrases}


def check_counts(checklist, papers):
    """Stop with an error when the number of early papers differs from the checklist."""
    differ = [(phrase, count, len(papers[phrase])) for phrase, count in
              zip(checklist["phrase"], checklist["early_abstracts"]) if len(papers[phrase]) != count]
    if differ:
        examples = "; ".join(f"{phrase!r}: checklist {count}, found {found}" for phrase, count, found in differ[:10])
        raise ValueError(f"{len(differ)} checklist phrases have a different number of early papers than "
                         f"stage 05 counted ({examples}). Rerun stage 05 with the current early files.")


def absorption_table(checklist, papers, doc_topic, b2_list, b3_list, b2_topic_sets):
    """One row per checklist phrase with its label (see the module docstring)."""
    missing = sorted({doc_id for ids in papers.values() for doc_id in ids if doc_id not in doc_topic})
    if missing:
        raise ValueError(f"{len(missing)} early papers have no B2 topic, for example {missing[:5]}. "
                         "Rerun stage 07 for B2.")
    topic_sizes = pd.Series(list(doc_topic.values())).value_counts().to_dict()
    b2_keys = {phrase_key(phrase) for phrase in b2_list["phrase"]}
    b3_keys = {phrase_key(phrase) for phrase in b3_list["phrase"]}
    loose = [loose_label(*values) for values in
             zip(*loose_chances(checklist["phrase"], b2_list, None, b2_topic_sets))]
    rows = []
    for phrase, early_count, b2_loose in zip(checklist["phrase"], checklist["early_abstracts"], loose):
        ids = papers[phrase]
        topics = [doc_topic[doc_id] for doc_id in ids]
        kept = phrase_key(phrase) in b2_keys
        rows.append({"phrase": phrase, "early_abstracts": int(early_count),
                     "label": absorption_label(kept, topics),
                     "early_doc_ids": ";".join(ids), "topics": ";".join(str(topic) for topic in topics),
                     "topic_sizes": ";".join(str(topic_sizes[topic]) for topic in topics),
                     "in_B3": None if kept else phrase_key(phrase) in b3_keys, "B2_loose": b2_loose})
    return pd.DataFrame(rows)


def label_summary(table):
    """Number and share of phrases per label, and how many of them B3 lists."""
    rows = []
    for label in LABELS:
        part = table[table["label"] == label]
        rows.append({"label": label, "phrases": len(part),
                     "share": len(part) / len(table) if len(table) else float("nan"),
                     "in_B3": None if label == "kept" else int(part["in_B3"].fillna(False).astype(bool).sum())})
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="Run even if the outputs already exist.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(STAGE, repo_path(config["paths"]["logs"]))
    start_time = time.time()
    logger.info("Starting %s", STAGE)

    out_dir = repo_path(config["paths"]["tables"]) / f"absorption_{run_label(config)}"
    if (out_dir / "phrases.csv").exists() and not args.force:
        logger.info("Outputs exist, skipping (use --force to rerun): %s", out_dir)
        return

    checklist_path = data_file(config, "processed", "checklist")
    if not checklist_path.exists():
        raise SystemExit("No checklist yet. Run first: python scripts/05_checklist.py")
    checklist = read_parquet(checklist_path)
    methods_with_input(config, ["B2", "B3"], "clean", logger, explicit=True)
    b2_list = read_parquet(candidates_file(config, "B2", "clean"), columns=["phrase", "score"])
    b3_list = read_parquet(candidates_file(config, "B3", "clean"), columns=["phrase", "score"])
    doc_topics = read_parquet(data_file(config, "interim", "bertopic_doc_topics_B2"), columns=["doc_id", "topic"])
    doc_topic = dict(zip(doc_topics["doc_id"], doc_topics["topic"].astype(int)))
    resources = load_resources(config)
    b2_topic_sets = topic_word_sets(read_parquet(data_file(config, "interim", "bertopic_topic_words_B2"),
                                                 columns=["topic", "phrase"]), resources)
    logger.info("Rows in: %d checklist phrases, %d B2 phrases, %d B3 phrases, %d papers with a B2 topic",
                len(checklist), len(b2_list), len(b3_list), len(doc_topic))

    papers = early_papers(list(checklist["phrase"]), data_file(config, "interim", "works"), resources,
                          config["mentions"]["docs_per_chunk"])
    check_counts(checklist, papers)
    logger.info("Early papers per phrase match the checklist's early_abstracts")

    table = absorption_table(checklist, papers, doc_topic, b2_list, b3_list, b2_topic_sets)
    labels = label_summary(table)
    outliers = pd.DataFrame([{"early_papers": len(doc_topic),
                              "b2_outlier_papers": sum(topic == OUTLIER_TOPIC for topic in doc_topic.values())}])
    outliers["outlier_share"] = outliers["b2_outlier_papers"] / outliers["early_papers"]

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "phrases.csv", index=False)
    labels.to_csv(out_dir / "labels.csv", index=False, float_format="%.4f")
    outliers.to_csv(out_dir / "outliers.csv", index=False, float_format="%.4f")

    logger.info("Labels\n%s", labels.round(4).to_string(index=False))
    logger.info("Share of all early papers that are B2 outliers: %.4f", outliers["outlier_share"].iloc[0])
    logger.info("Rows out: %d phrases; tables written to %s", len(table), out_dir)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
