"""Stage 07 (B2 and B3): BERTopic baselines.

1. Embeds every document with the embedding model from config (SciTBERT-2015-CI,
   trained only on text dated up to 2015, so it has not seen the late window), in
   batches, and caches the embeddings together with a record of the document ids (in
   order), the model name, bertopic.embedding_input and bertopic.max_seq_length. The
   model has no sentence-transformers settings of its own, so that library averages all
   token vectors, as Gebhart and Funk (2026) do. The cache is reused only when all four
   match; otherwise the embeddings are computed again. --force reruns the topic
   models but keeps valid embeddings; --force-embeddings also recomputes them.
2. B2: one BERTopic model (UMAP, HDBSCAN with bertopic.b2.hdbscan, c-TF-IDF) on all
   papers. Candidates are the top bertopic.top_n_words words of each topic, topic -1
   (the outliers) excluded, scored by their c-TF-IDF weight; a phrase in several
   topics gets bertopic.aggregation of its weights.
3. B3: the papers B2 put in topic -1 only. Their rows are taken from the cached
   embeddings and a new, separate BERTopic model (new UMAP, HDBSCAN with
   bertopic.b3.hdbscan, new topic words) is fitted on them. Candidates are the top
   words of each new topic, again without topic -1. B3 is its own list and is never
   merged with B2. With fewer than bertopic.b3.min_papers outlier papers, B3 is an
   empty list and a warning is logged.

All other settings are the same for B2 and B3. Topic words are word n-grams
(bertopic.vectorizer.ngram_range, 1-4 words, the same limit as RAKE) built only from runs of words with no
stopword and no punctuation inside (src/text.py word_run_ngrams), not BERTopic's
default word counter, so every topic word appears word for word in the text.
BERTopic sees each document as a token stream with a boundary marker at
punctuation, because it strips punctuation itself before counting. (BERTopic also
drops characters outside A-Z and 0-9 from that stream, so phrases with accented
letters are not counted.)

Input:  data/interim/works_<run>.parquet
Output: data/interim/embeddings_<run>.npy (+ embeddings_<run>.json: doc ids, model, embedding_input)
        data/interim/bertopic_doc_topics_B2_<run>.parquet   doc_id, topic
        data/interim/bertopic_topic_words_B2_<run>.parquet  topic, rank, phrase, weight
        data/interim/bertopic_doc_topics_B3_<run>.parquet   doc_id, topic (B2's outlier papers only)
        data/interim/bertopic_topic_words_B3_<run>.parquet  topic, rank, phrase, weight
        data/interim/candidates_raw_B2_<run>.parquet        phrase, score
        data/interim/candidates_raw_B3_<run>.parquet        phrase, score

To spread the work over several runs (less strain on a laptop), run the parts
one at a time; each run starts fresh and frees its memory when it ends:
    python scripts/07_bertopic.py --step embeddings   # the heaviest part
    python scripts/07_bertopic.py --step b2           # reads the cached embeddings
    python scripts/07_bertopic.py --step b3           # reads the embeddings and B2's saved topics
Without --step, all three run in one go.

Usage:
    python scripts/07_bertopic.py [--step all|embeddings|b2|b3] [--force] [--force-embeddings]
                                  [--config path/to/config.yaml]
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, repo_path
from src.io import read_parquet, write_parquet
from src.logging_setup import setup_logging
from src.normalise import vectorizer_tokens
from src.text import aggregate_doc_scores, light_form, load_stopwords, word_run_vectorizer

STAGE = "07_bertopic"
OUTLIER_TOPIC = -1
TOPIC_WORD_COLUMNS = ["topic", "rank", "phrase", "weight"]


def set_seeds(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Embeddings and their cache
# ---------------------------------------------------------------------------

def embedding_record(doc_ids, settings):
    """What the cached embeddings belong to."""
    return {"doc_ids": list(doc_ids), "model": settings["embedding_model"],
            "embedding_input": settings["embedding_input"], "max_seq_length": settings.get("max_seq_length")}


def cache_is_valid(embeddings_path, record_path, doc_ids, settings):
    """True when cached embeddings exist for exactly these document ids (same order),
    the same model, embedding_input and max_seq_length. Returns (valid, reason)."""
    if not embeddings_path.exists() or not record_path.exists():
        return False, "no cached embeddings with a record of their ids and model"
    with open(record_path, encoding="utf-8") as f:
        saved = json.load(f)
    wanted = embedding_record(doc_ids, settings)
    for field in ("model", "embedding_input", "max_seq_length", "doc_ids"):
        if saved.get(field) != wanted[field]:
            return False, f"cached embeddings were made with a different {field}"
    if len(np.load(embeddings_path, mmap_mode="r")) != len(doc_ids):
        return False, "cached embeddings have a different number of rows"
    return True, "ids, model and settings match"


def embedding_inputs(works, settings, model):
    if settings["embedding_input"] == "text":
        return works["text"].tolist()
    if settings["embedding_input"] == "title_sep_abstract":
        sep = model.tokenizer.sep_token
        return (works["title"].fillna("") + sep + works["abstract"]).tolist()
    raise ValueError(f"bertopic.embedding_input must be text or title_sep_abstract, got {settings['embedding_input']!r}")


def get_embeddings(works, settings, embeddings_path, record_path, force_embeddings, logger):
    """Load valid cached embeddings, or embed every document in batches and save them with their record."""
    doc_ids = works["doc_id"].tolist()
    if force_embeddings:
        logger.info("Recomputing embeddings (--force-embeddings)")
    else:
        valid, reason = cache_is_valid(embeddings_path, record_path, doc_ids, settings)
        if valid:
            logger.info("Loaded cached embeddings (%s): %s", reason, embeddings_path)
            return np.load(embeddings_path)
        logger.info("Computing embeddings: %s", reason)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(settings["embedding_model"], device=settings["device"])
    if settings.get("max_seq_length"):
        model.max_seq_length = settings["max_seq_length"]
    logger.info("Embedding model: %s", model)
    texts = embedding_inputs(works, settings, model)
    embeddings = model.encode(texts, batch_size=settings["batch_size"], show_progress_bar=True,
                              convert_to_numpy=True)
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, embeddings)
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(embedding_record(doc_ids, settings), f)
    logger.info("Saved embeddings %s to %s (record: %s)", embeddings.shape, embeddings_path, record_path)
    return embeddings


# ---------------------------------------------------------------------------
# Topic models
# ---------------------------------------------------------------------------

def build_topic_model(settings, hdbscan_settings, seed, vectorizer):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP
    umap_settings = settings["umap"]
    return BERTopic(
        umap_model=UMAP(n_neighbors=umap_settings["n_neighbors"], n_components=umap_settings["n_components"],
                        min_dist=umap_settings["min_dist"], metric=umap_settings["metric"], random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=hdbscan_settings["min_cluster_size"],
                              min_samples=hdbscan_settings["min_samples"], metric="euclidean",
                              cluster_selection_method="eom", prediction_data=False),
        vectorizer_model=vectorizer,
        top_n_words=settings["top_n_words"],
        calculate_probabilities=False,
    )


def make_vectorizer(settings):
    vectorizer_settings = settings["vectorizer"]
    min_words, max_words = vectorizer_settings["ngram_range"]
    stopwords = load_stopwords(vectorizer_settings["stop_words"])
    return word_run_vectorizer(min_words, max_words, stopwords, vectorizer_settings["min_df"])


def topic_words_of(topic_model, topics):
    """Top words of every topic except the outlier topic -1."""
    rows = []
    for topic in sorted(set(topics)):
        if topic == OUTLIER_TOPIC:
            continue
        for rank, (phrase, weight) in enumerate(topic_model.get_topic(topic), start=1):
            if phrase:
                rows.append({"topic": int(topic), "rank": rank, "phrase": light_form(phrase), "weight": float(weight)})
    return pd.DataFrame(rows, columns=TOPIC_WORD_COLUMNS)


def fit_topics(method, doc_ids, token_streams, embeddings, settings, hdbscan_settings, seed, logger):
    """Fit one BERTopic model. Returns (doc_topics, topic_words, candidates) and logs the counts."""
    set_seeds(seed)
    topic_model = build_topic_model(settings, hdbscan_settings, seed, make_vectorizer(settings))
    topics, _ = topic_model.fit_transform(token_streams, embeddings)
    doc_topics = pd.DataFrame({"doc_id": list(doc_ids), "topic": [int(topic) for topic in topics]})
    topic_words = topic_words_of(topic_model, topics)
    candidates = aggregate_doc_scores(topic_words.rename(columns={"weight": "score"}), settings["aggregation"], seed)
    n_topics = doc_topics.loc[doc_topics["topic"] != OUTLIER_TOPIC, "topic"].nunique()
    n_outliers = int((doc_topics["topic"] == OUTLIER_TOPIC).sum())
    logger.info("%s: papers in %d; topics found %d; papers left as outliers %d (%.1f%%); phrases out %d",
                method, len(doc_topics), n_topics, n_outliers, 100 * n_outliers / max(len(doc_topics), 1),
                len(candidates))
    return doc_topics, topic_words, candidates


def outlier_subset(doc_topics, embeddings):
    """The papers B2 put in topic -1, with their own rows of the embeddings.

    doc_topics must be in the same order as the embedding rows (both follow the works table).
    Returns (positions, doc_ids, embeddings of those papers)."""
    positions = np.flatnonzero(doc_topics["topic"].to_numpy() == OUTLIER_TOPIC)
    return positions, doc_topics["doc_id"].to_numpy()[positions].tolist(), embeddings[positions]


def empty_outputs():
    return (pd.DataFrame({"doc_id": pd.Series(dtype=str), "topic": pd.Series(dtype=int)}),
            pd.DataFrame(columns=TOPIC_WORD_COLUMNS),
            pd.DataFrame({"phrase": pd.Series(dtype=str), "score": pd.Series(dtype=float)}))


def load_valid_embeddings(works, settings, embeddings_path, record_path):
    """The cached embeddings, which a separate step needs; stops if they are missing or do not match."""
    valid, reason = cache_is_valid(embeddings_path, record_path, works["doc_id"].tolist(), settings)
    if not valid:
        raise SystemExit(f"No valid embeddings ({reason}). Run first: python scripts/07_bertopic.py --step embeddings")
    return np.load(embeddings_path)


def write_outputs(method, results, paths, logger):
    doc_topics, topic_words, candidates = results
    write_parquet(doc_topics, paths["doc_topics"])
    write_parquet(topic_words, paths["topic_words"])
    write_parquet(candidates, paths["candidates"])
    logger.info("Rows out: %s has %d phrases, written to %s", method, len(candidates), paths["candidates"])


def run_b3(doc_topics_b2, embeddings, token_streams, settings, seed, logger):
    """B3 on B2's outlier papers (an empty list with a warning when there are too few)."""
    positions, outlier_ids, outlier_embeddings = outlier_subset(doc_topics_b2, embeddings)
    min_papers = settings["b3"]["min_papers"]
    if len(outlier_ids) < min_papers:
        logger.warning("B3: only %d outlier papers from B2 (bertopic.b3.min_papers is %d); writing an empty B3 list",
                       len(outlier_ids), min_papers)
        return empty_outputs()
    return fit_topics("B3", outlier_ids, [token_streams[i] for i in positions], outlier_embeddings,
                      settings, settings["b3"]["hdbscan"], seed, logger)


STEPS = ("all", "embeddings", "b2", "b3")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", choices=STEPS, default="all",
                        help="Run one part only, to spread the work over several runs: embeddings, b2 "
                             "(needs the embeddings) or b3 (needs the embeddings and B2's saved topics). "
                             "Default: all three in one run.")
    parser.add_argument("--force", action="store_true",
                        help="Rerun the topic models even if the outputs exist (valid cached embeddings are kept).")
    parser.add_argument("--force-embeddings", action="store_true",
                        help="Also recompute the embeddings, even if the cache is valid (implies --force).")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(STAGE, repo_path(config["paths"]["logs"]))
    start_time = time.time()
    logger.info("Starting %s (step: %s)", STAGE, args.step)

    outputs = {method: {"candidates": candidates_file(config, method, "raw"),
                        "doc_topics": data_file(config, "interim", f"bertopic_doc_topics_{method}"),
                        "topic_words": data_file(config, "interim", f"bertopic_topic_words_{method}")}
               for method in ("B2", "B3")}
    embeddings_path = data_file(config, "interim", "embeddings", "npy")
    record_path = data_file(config, "interim", "embeddings", "json")
    force = args.force or args.force_embeddings
    wanted = {"all": ("B2", "B3"), "b2": ("B2",), "b3": ("B3",), "embeddings": ()}[args.step]
    if wanted and all(path.exists() for method in wanted for path in outputs[method].values()) and not force:
        logger.info("Outputs exist, skipping (use --force to rerun): %s",
                    [str(outputs[method]["candidates"]) for method in wanted])
        return

    settings = config["bertopic"]
    seed = config["project"]["seed"]
    logger.info("Settings: %s", settings)

    works = read_parquet(data_file(config, "interim", "works"), columns=["doc_id", "title", "abstract", "text"])
    logger.info("Rows in: %d documents", len(works))
    if args.step in ("all", "embeddings"):
        embeddings = get_embeddings(works, settings, embeddings_path, record_path, args.force_embeddings, logger)
    else:
        embeddings = load_valid_embeddings(works, settings, embeddings_path, record_path)
        logger.info("Loaded cached embeddings: %s", embeddings_path)
    if args.step == "embeddings":
        logger.info("Finished %s (embeddings only) in %.1f seconds", STAGE, time.time() - start_time)
        return
    token_streams = [" ".join(vectorizer_tokens(text)) for text in works["text"]]

    if args.step in ("all", "b2"):
        b2 = fit_topics("B2", works["doc_id"], token_streams, embeddings, settings,
                        settings["b2"]["hdbscan"], seed, logger)
        write_outputs("B2", b2, outputs["B2"], logger)
        doc_topics_b2 = b2[0]
    if args.step in ("all", "b3"):
        if args.step == "b3":
            if not outputs["B2"]["doc_topics"].exists():
                raise SystemExit("B2's topics are missing. Run first: python scripts/07_bertopic.py --step b2")
            doc_topics_b2 = read_parquet(outputs["B2"]["doc_topics"])
            if doc_topics_b2["doc_id"].tolist() != works["doc_id"].tolist():
                raise SystemExit("B2's saved topics belong to other documents than the works table; "
                                 "rerun: python scripts/07_bertopic.py --step b2 --force")
        write_outputs("B3", run_b3(doc_topics_b2, embeddings, token_streams, settings, seed, logger),
                      outputs["B3"], logger)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
