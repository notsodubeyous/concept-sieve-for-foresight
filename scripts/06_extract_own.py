"""Stage 06 (E1): small groups among the papers that B2 left as outliers.

Runs after stage 07, because it needs B2's topics and the cached embeddings.

1. Takes the early-window papers that B2 put in topic -1, the same set that B3 receives.
   Stops with an error if B2's topics or the cached embeddings are missing.
2. Loads their cached SciTBERT embeddings, matched by paper id, and scales each to
   length 1. No UMAP and no HDBSCAN.
3. Copies of the same paper: two papers are copies only if both the title and the
   abstract match after lowercasing and removing punctuation. One copy is kept for steps
   4 to 8; a removed copy gets the group of the kept one in e1_doc_groups but is not
   counted in group sizes, centres or phrases. Papers whose titles match while an
   abstract is missing are not merged; they are listed in possible_copies.csv.
4. Links two papers when each is among the other's own_method.k nearest (cosine
   similarity, the paper itself not counted) and their similarity is at least the
   own_method.similarity_percentile percentile of the similarity between random pairs
   of different outlier papers (own_method.random_pairs pairs, own_method.pairs_seed).
5. Papers connected through links form one group (2 papers or more); papers without
   links get -1. A warning is logged if the largest group holds more than
   own_method.largest_group_warning of the outlier papers. Groups are never split.
6. Names the groups exactly as B3 names its topics (src/own_method.py name_groups).
7. Ranked list, round by round: the first topic word of every group, then the second of
   every group, and so on; within a round by c-TF-IDF weight; a repeated phrase keeps its
   first position (src/own_method.py ranked_list).
8. For information only (groups.csv): the cosine distance from each group's centre to the
   nearest B2 topic centre (centres = average of the length-1 embeddings; B2's topic -1
   left out). It does not change the order.
9. Random comparison E1_random: the same number of groups with the same sizes, papers
   drawn at random from the outlier papers (each at most once), one list per seed in
   own_method.random_seeds, named and ordered as in steps 6 to 8.
10. Tables: E1's groups and the group sizes for every k in
    own_method.sweep_k, with and without the minimum similarity of step 4.

With fewer outlier papers than bertopic.b3.min_papers (the rule B3 uses), E1 and the
random lists are empty and a warning is logged.

Input:  data/interim/works_<run>.parquet
        data/interim/embeddings_<run>.npy (+ .json with the paper ids)
        data/interim/bertopic_doc_topics_B2_<run>.parquet
Output: data/interim/candidates_raw_E1_<run>.parquet               phrase, score
        data/interim/candidates_raw_E1_random_<01..20>_<run>.parquet   phrase, score
        data/interim/e1_doc_groups_<run>.parquet                   doc_id, group, copy_of
        outputs/tables/e1_<run>/groups.csv                         group, size, distance, nearest_b2_topic,
                                                                   phrases, doc_ids, titles
        outputs/tables/e1_<run>/k_sweep.csv                        one row per k, with and without the
                                                                   minimum similarity
        outputs/tables/e1_<run>/possible_copies.csv                same title, an abstract missing

Then: python scripts/08_cleanup.py (E1 and the random lists), 09 to 11 (E1), 12.

Usage:
    python scripts/06_extract_own.py [--force] [--config path/to/config.yaml]
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import (DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, random_list_names, repo_path,
                        run_label)
from src.io import read_parquet, write_parquet
from src.logging_setup import setup_logging
from src.normalise import vectorizer_tokens
from src.own_method import (NO_GROUP, centres, distance_to_nearest, find_copies, group_size_row, link_groups,
                            mutual_links, name_groups, nearest_neighbours, random_groups, random_pair_threshold,
                            ranked_list, unit_length)
from src.topic_words import OUTLIER_TOPIC, load_valid_embeddings

STAGE = "06_extract_own"
METHOD = "E1"
EMPTY_LIST = pd.DataFrame({"phrase": pd.Series(dtype=str), "score": pd.Series(dtype=float)})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="Run even if the outputs already exist.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def load_b2_topics(config, works):
    """B2's topic of every paper, in the order of the works table."""
    path = data_file(config, "interim", "bertopic_doc_topics_B2")
    if not path.exists():
        raise SystemExit(f"B2's results are missing ({path}). Run first: python scripts/07_bertopic.py --step b2")
    doc_topics = read_parquet(path)
    if sorted(doc_topics["doc_id"]) != sorted(works["doc_id"]):
        raise SystemExit("B2's saved topics belong to other papers than the works table; "
                         "rerun: python scripts/07_bertopic.py --step b2 --force")
    topic_of = dict(zip(doc_topics["doc_id"], doc_topics["topic"]))
    return np.array([int(topic_of[doc_id]) for doc_id in works["doc_id"]])


def load_embeddings_by_id(config, works):
    """The cached embeddings as {paper id: row}, checked against model, settings and ids."""
    settings = config["bertopic"]
    embeddings_path = data_file(config, "interim", "embeddings", "npy")
    record_path = data_file(config, "interim", "embeddings", "json")
    embeddings = load_valid_embeddings(works, settings, embeddings_path, record_path)
    with open(record_path, encoding="utf-8") as f:
        record_ids = json.load(f)["doc_ids"]
    return embeddings, {doc_id: row for row, doc_id in enumerate(record_ids)}


def build_list(token_streams, labels, unit, b2_centres, settings, seed):
    """Steps 6 to 8 for one grouping. Returns (groups as BERTopic numbers them, topic words,
    distances, ranked list)."""
    if not (labels != NO_GROUP).any():
        empty_distances = pd.DataFrame(columns=["group", "distance", "nearest_topic"])
        return labels, pd.DataFrame(columns=["topic", "rank", "phrase", "weight"]), empty_distances, EMPTY_LIST
    groups, topic_words = name_groups(token_streams, labels, unit, settings, seed)
    distances = distance_to_nearest(centres(unit, groups), b2_centres)
    return groups, topic_words, distances, ranked_list(topic_words)


def group_table(groups, topic_words, distances, kept):
    """One row per E1 group (BERTopic's group numbers, largest first); distance is for information only."""
    rows = []
    for group, distance, nearest in distances.sort_values("group").itertuples(
            index=False):
        members = kept[groups == group]
        words = topic_words[topic_words["topic"] == group].sort_values("rank")["phrase"]
        rows.append({"group": int(group), "size": len(members), "distance": distance,
                     "nearest_b2_topic": int(nearest), "phrases": "; ".join(words),
                     "doc_ids": "; ".join(members["doc_id"]), "titles": " | ".join(members["title"].fillna(""))})
    return pd.DataFrame(rows, columns=["group", "size", "distance", "nearest_b2_topic", "phrases", "doc_ids",
                                       "titles"])


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(STAGE, repo_path(config["paths"]["logs"]))
    start_time = time.time()
    logger.info("Starting %s (%s)", STAGE, METHOD)

    settings = config["own_method"]
    bertopic_settings = config["bertopic"]
    seed = config["project"]["seed"]
    random_names = random_list_names(config)
    list_paths = {name: candidates_file(config, name, "raw") for name in [METHOD] + random_names}
    out_dir = repo_path(config["paths"]["tables"]) / f"e1_{run_label(config)}"
    doc_groups_path = data_file(config, "interim", "e1_doc_groups")
    if all(path.exists() for path in list_paths.values()) and not args.force:
        logger.info("Outputs exist, skipping (use --force to rerun): %s", list_paths[METHOD])
        return
    logger.info("Settings: own_method %s; naming as B3 with bertopic.vectorizer %s, top_n_words %s, "
                "contained_min_share %s, keep_words %s, seed %s", settings, bertopic_settings["vectorizer"],
                bertopic_settings["top_n_words"], bertopic_settings["contained_min_share"],
                bertopic_settings["keep_words"], seed)

    # Step 1: B2's outlier papers, the same set as B3's
    works = read_parquet(data_file(config, "interim", "works"), columns=["doc_id", "title", "abstract", "text"])
    b2_topics = load_b2_topics(config, works)
    outliers = works[b2_topics == OUTLIER_TOPIC].reset_index(drop=True)
    logger.info("Rows in: %d papers, %d of them B2 outliers (topic -1)", len(works), len(outliers))
    min_papers = bertopic_settings["b3"]["min_papers"]
    if len(outliers) < min_papers:
        logger.warning("E1: only %d outlier papers from B2 (bertopic.b3.min_papers is %d); writing empty lists",
                       len(outliers), min_papers)
        for path in list_paths.values():
            write_parquet(EMPTY_LIST, path)
        return

    # Step 2: embeddings, matched by paper id and scaled to length 1
    embeddings, row_of = load_embeddings_by_id(config, works)
    unit_all = unit_length(embeddings[[row_of[doc_id] for doc_id in works["doc_id"]]])
    b2_centres = centres(unit_all, b2_topics)
    logger.info("B2 topic centres: %d (topic -1 left out)", len(b2_centres))

    # Step 3: copies of the same paper
    copy_of, to_check = find_copies(outliers)
    kept = outliers[~outliers["doc_id"].isin(copy_of)].reset_index(drop=True)
    logger.info("Copies: %d papers are copies of another outlier paper (title and abstract match) and are "
                "removed; %d papers kept", len(copy_of), len(kept))
    logger.info("Possible copies to check (same title, an abstract missing; not merged): %d papers", len(to_check))
    unit = unit_length(embeddings[[row_of[doc_id] for doc_id in kept["doc_id"]]])

    # Steps 4 and 5: links and groups
    k = settings["k"]
    indices, similarities = nearest_neighbours(unit, max([k] + list(settings["sweep_k"])))
    threshold, pairs_used = random_pair_threshold(unit, settings["similarity_percentile"], settings["random_pairs"],
                                                  settings["pairs_seed"])
    logger.info("Minimum similarity: %.4f (percentile %s of %d random pairs of different outlier papers, seed %s)",
                threshold, settings["similarity_percentile"], pairs_used, settings["pairs_seed"])
    sweep = []
    for sweep_k in settings["sweep_k"]:
        for use_minimum in (True, False):
            labels = link_groups(len(kept), mutual_links(indices, similarities, sweep_k,
                                                         threshold if use_minimum else None))
            sweep.append({"k": sweep_k, "minimum_similarity": threshold if use_minimum else None,
                          **group_size_row(labels)})
    sweep = pd.DataFrame(sweep)
    labels = link_groups(len(kept), mutual_links(indices, similarities, k, threshold))
    sizes_row = group_size_row(labels)
    logger.info("E1 groups (k %d): %s", k, sizes_row)
    if sizes_row["largest_share"] > settings["largest_group_warning"]:
        logger.warning("E1: the largest group holds %d papers, %.1f%% of the outlier papers (more than %.0f%%); "
                       "it is not split", sizes_row["largest_group"], 100 * sizes_row["largest_share"],
                       100 * settings["largest_group_warning"])

    # Steps 6 to 8: names, ranked list, distances
    token_streams = [" ".join(vectorizer_tokens(text)) for text in kept["text"]]
    groups, topic_words, distances, candidates = build_list(token_streams, labels, unit, b2_centres,
                                                            bertopic_settings, seed)
    write_parquet(candidates, list_paths[METHOD])
    logger.info("Rows out: E1 has %d groups and %d phrases, written to %s", len(distances), len(candidates),
                list_paths[METHOD])

    group_of = dict(zip(kept["doc_id"], groups))
    doc_groups = pd.DataFrame({"doc_id": outliers["doc_id"],
                               "group": [int(group_of[copy_of.get(doc_id, doc_id)]) for doc_id in outliers["doc_id"]],
                               "copy_of": [copy_of.get(doc_id, "") for doc_id in outliers["doc_id"]]})
    write_parquet(doc_groups, doc_groups_path)

    # Step 9: random groups of the same sizes
    group_sizes = pd.Series(groups[groups != NO_GROUP]).value_counts().sort_values(ascending=False).tolist()
    for name, random_seed in zip(random_names, settings["random_seeds"]):
        random_labels = random_groups(group_sizes, len(kept), random_seed)
        _, _, random_distances, random_list = build_list(token_streams, random_labels, unit, b2_centres,
                                                         bertopic_settings, seed)
        write_parquet(random_list, list_paths[name])
        logger.info("Rows out: %s (seed %s) has %d groups and %d phrases", name, random_seed,
                    len(random_distances), len(random_list))

    # Step 10: tables
    out_dir.mkdir(parents=True, exist_ok=True)
    group_table(groups, topic_words, distances, kept).to_csv(out_dir / "groups.csv", index=False,
                                                             float_format="%.4f")
    sweep.to_csv(out_dir / "k_sweep.csv", index=False, float_format="%.4f")
    to_check.drop(columns="title_compared").to_csv(out_dir / "possible_copies.csv", index=False)
    logger.info("Group sizes for k %s, with and without the minimum similarity\n%s", settings["sweep_k"],
                sweep.round(4).to_string(index=False))
    logger.info("Rows out: tables written to %s", out_dir)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
