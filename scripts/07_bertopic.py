"""Stage 07 (B1 and B2): BERTopic baselines.

1. Embeds every document with the embedding model from config (default SPECTER2),
   in batches, and caches the embeddings.
2. Fits BERTopic (UMAP, HDBSCAN, c-TF-IDF). Topic words are word n-grams
   (bertopic.vectorizer.ngram_range, 1-3 words) built only from runs of words with no
   stopword and no punctuation inside, the same analyzer as KeyBERT
   (src/text.py word_run_ngrams), so every topic word appears word for word in the
   text. BERTopic sees each document as a token stream with a boundary marker at
   punctuation, because it strips punctuation itself before counting.
   (BERTopic also drops characters outside A-Z and 0-9 from that stream, so phrases
   with accented letters are not counted.)
3. B1: the top phrases of every topic (outlier topic -1 excluded), scored by their
   c-TF-IDF weight; a phrase in several topics gets bertopic.aggregation of its weights.
4. B2: B1 plus phrases of documents in the outlier group -1, taken from
   bertopic.b2_outlier_source (shared noun phrases of stage 03, or the word-run n-grams).
   Outlier phrases are scored by bertopic.b2_outlier_score and merged with B1 by
   bertopic.b2_merge. B2 scores are percentile ranks, so only their order matters:
       b1_first    B1 phrases get 1 + percentile, outlier-only phrases get percentile,
                   so every B1 phrase ranks above every outlier-only phrase
       percentile  both lists get percentiles in (0, 1]; a phrase in both keeps the higher one

Input:  data/interim/works_<run>.parquet, noun_phrases_<run>.parquet (B2 only)
Output: data/interim/embeddings_<run>.npy
        data/interim/bertopic_doc_topics_<run>.parquet   doc_id, topic
        data/interim/bertopic_topic_words_<run>.parquet  topic, rank, phrase, weight
        data/interim/candidates_raw_B1_<run>.parquet     phrase, score
        data/interim/candidates_raw_B2_<run>.parquet     phrase, score

Usage:
    python scripts/07_bertopic.py [--force] [--config path/to/config.yaml]
"""

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from umap import UMAP

from src.config import DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, repo_path
from src.io import read_parquet, read_parquet_for_docs, write_parquet
from src.logging_setup import setup_logging
from src.normalise import vectorizer_tokens, vocabulary_term
from src.text import aggregate_doc_scores, light_form, rank_phrases, load_stopwords, word_run_ngrams, word_run_vectorizer

STAGE = "07_bertopic"
OUTLIER_TOPIC = -1


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def embedding_inputs(works, settings, model):
    if settings["embedding_input"] == "text":
        return works["text"].tolist()
    if settings["embedding_input"] == "title_sep_abstract":
        sep = model.tokenizer.sep_token
        return (works["title"].fillna("") + sep + works["abstract"]).tolist()
    raise ValueError(f"bertopic.embedding_input must be text or title_sep_abstract, got {settings['embedding_input']!r}")


def get_embeddings(works, settings, embeddings_path, force, logger):
    """Embed documents in batches, or load cached embeddings."""
    if embeddings_path.exists() and not force:
        embeddings = np.load(embeddings_path)
        if len(embeddings) == len(works):
            logger.info("Loaded cached embeddings: %s", embeddings_path)
            return embeddings
        logger.info("Cached embeddings do not match the number of works, recomputing.")
    model = SentenceTransformer(settings["embedding_model"], device=settings["device"])
    texts = embedding_inputs(works, settings, model)
    embeddings = model.encode(texts, batch_size=settings["batch_size"], show_progress_bar=True,
                              convert_to_numpy=True)
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, embeddings)
    logger.info("Saved embeddings %s to %s", embeddings.shape, embeddings_path)
    return embeddings


def build_topic_model(settings, seed, vectorizer):
    umap_settings = settings["umap"]
    hdbscan_settings = settings["hdbscan"]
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


def phrases_of_outliers(config, works, outlier_ids, min_words, max_words, stopwords):
    """Phrases of the outlier documents (columns doc_id, phrase), from bertopic.b2_outlier_source."""
    source = config["bertopic"]["b2_outlier_source"]
    if source == "noun_phrases":
        phrases = read_parquet_for_docs(data_file(config, "interim", "noun_phrases"), outlier_ids,
                                        columns=["doc_id", "phrase"])
        return phrases.assign(phrase=phrases["phrase"].map(vocabulary_term)).dropna()
    if source == "word_runs":
        outliers = works[works["doc_id"].isin(set(outlier_ids))]
        rows = [(doc_id, phrase) for doc_id, text in zip(outliers["doc_id"], outliers["text"])
                for phrase in word_run_ngrams(text, min_words, max_words, stopwords)]
        return pd.DataFrame(rows, columns=["doc_id", "phrase"])
    raise ValueError(f"bertopic.b2_outlier_source must be noun_phrases or word_runs, got {source!r}")


def percentile_scores(candidates):
    """Percentile rank of each score in (0, 1]; ties share the higher rank."""
    return candidates["score"].rank(method="max", pct=True)


def build_b2(b1, outlier_phrases, settings, seed):
    """Combine B1 with the outlier noun phrases (see module docstring)."""
    if settings["b2_outlier_score"] != "doc_frequency":
        raise ValueError(f"Unknown bertopic.b2_outlier_score {settings['b2_outlier_score']!r}")
    outliers = (outlier_phrases.drop_duplicates(["doc_id", "phrase"])
                .groupby("phrase", as_index=False).size().rename(columns={"size": "score"}))

    b1 = b1.assign(score=percentile_scores(b1))
    outliers = outliers.assign(score=percentile_scores(outliers))
    if settings["b2_merge"] == "b1_first":
        b1 = b1.assign(score=b1["score"] + 1.0)
    elif settings["b2_merge"] != "percentile":
        raise ValueError(f"Unknown bertopic.b2_merge {settings['b2_merge']!r}")

    merged = pd.concat([b1, outliers]).groupby("phrase", as_index=False)["score"].max()
    return rank_phrases(merged, seed)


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
    logger.info("Starting %s (B1, B2)", STAGE)

    b1_path = candidates_file(config, "B1", "raw")
    b2_path = candidates_file(config, "B2", "raw")
    doc_topics_path = data_file(config, "interim", "bertopic_doc_topics")
    topic_words_path = data_file(config, "interim", "bertopic_topic_words")
    embeddings_path = data_file(config, "interim", "embeddings", "npy")
    if b1_path.exists() and b2_path.exists() and not args.force:
        logger.info("Outputs exist, skipping (use --force to rerun): %s, %s", b1_path, b2_path)
        return

    settings = config["bertopic"]
    seed = config["project"]["seed"]
    logger.info("Settings: %s", settings)
    set_seeds(seed)

    works = read_parquet(data_file(config, "interim", "works"), columns=["doc_id", "title", "abstract", "text"])
    logger.info("Rows in: %d documents", len(works))

    embeddings = get_embeddings(works, settings, embeddings_path, args.force, logger)

    vectorizer_settings = settings["vectorizer"]
    min_words, max_words = vectorizer_settings["ngram_range"]
    stopwords = load_stopwords(vectorizer_settings["stop_words"])
    vectorizer = word_run_vectorizer(min_words, max_words, stopwords, vectorizer_settings["min_df"])
    token_streams = [" ".join(vectorizer_tokens(text)) for text in works["text"]]

    topic_model = build_topic_model(settings, seed, vectorizer)
    topics, _ = topic_model.fit_transform(token_streams, embeddings)

    doc_topics = pd.DataFrame({"doc_id": works["doc_id"], "topic": topics})
    write_parquet(doc_topics, doc_topics_path)
    n_topics = doc_topics.loc[doc_topics["topic"] != OUTLIER_TOPIC, "topic"].nunique()
    n_outliers = int((doc_topics["topic"] == OUTLIER_TOPIC).sum())
    logger.info("Topics found: %d; outlier documents: %d (%.1f%%)",
                n_topics, n_outliers, 100 * n_outliers / max(len(doc_topics), 1))

    # B1: top phrases per topic
    word_rows = []
    for topic in sorted(set(topics)):
        if topic == OUTLIER_TOPIC:
            continue
        for rank, (phrase, weight) in enumerate(topic_model.get_topic(topic), start=1):
            if phrase:
                word_rows.append({"topic": int(topic), "rank": rank, "phrase": light_form(phrase),
                                  "weight": float(weight)})
    topic_words = pd.DataFrame(word_rows, columns=["topic", "rank", "phrase", "weight"])
    write_parquet(topic_words, topic_words_path)

    b1 = aggregate_doc_scores(topic_words.rename(columns={"weight": "score"}), settings["aggregation"],
                              config["project"]["seed"])
    write_parquet(b1, b1_path)
    logger.info("Rows out: B1 has %d phrases, written to %s", len(b1), b1_path)

    # B2: B1 plus noun phrases from outlier documents
    outlier_ids = doc_topics.loc[doc_topics["topic"] == OUTLIER_TOPIC, "doc_id"]
    outlier_phrases = phrases_of_outliers(config, works, outlier_ids, min_words, max_words, stopwords)
    b2 = build_b2(b1, outlier_phrases, settings, config["project"]["seed"])
    write_parquet(b2, b2_path)
    logger.info("Rows out: B2 has %d phrases (%d from outlier documents only), written to %s",
                len(b2), len(b2) - len(b1), b2_path)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
