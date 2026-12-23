"""Code shared by stage 07 (B2 and B3) and stage 06 (E1): random seeds, the embedding
cache check, the topic-word vectoriser and reading the top words of each topic.

Moved here from scripts/07_bertopic.py, so that E1 names its groups exactly as B2 and B3
name their topics.
"""

import json
import random
import re
from collections import Counter

import numpy as np
import pandas as pd

from src.text import light_form, load_stopwords, word_run_vectorizer

OUTLIER_TOPIC = -1
TOPIC_WORD_COLUMNS = ["topic", "rank", "phrase", "weight"]
BERTOPIC_REMOVED = re.compile(r"[^A-Za-z0-9 ]+")   # what BERTopic removes before counting (English)


def set_seeds(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def make_vectorizer(settings):
    vectorizer_settings = settings["vectorizer"]
    min_words, max_words = vectorizer_settings["ngram_range"]
    stopwords = load_stopwords(vectorizer_settings["stop_words"])
    return word_run_vectorizer(min_words, max_words, stopwords, vectorizer_settings["min_df"])


def ngram_counts(token_streams, phrases, settings):
    """How often each of the given n-grams occurs in all the papers given to a model,
    counted with the topic-word vectoriser after BERTopic's own clean-up of the text
    (only letters A-Z, digits and spaces are kept), so the counts match what BERTopic saw."""
    analyzer = make_vectorizer(settings).build_analyzer()
    counts = Counter()
    for stream in token_streams:
        for ngram in analyzer(BERTOPIC_REMOVED.sub("", stream)):
            if ngram in phrases:
                counts[ngram] += 1
    return counts


def drop_contained(phrases, counts, min_share):
    """The phrases (in c-TF-IDF order) without those that a longer phrase of the same list
    contains, word for word, when the longer phrase accounts for at least min_share of the
    shorter one's occurrences."""
    kept = []
    for phrase in phrases:
        words = phrase.split()
        contained = False
        for longer in phrases:
            longer_words = longer.split()
            if len(longer_words) <= len(words) or not counts[phrase]:
                continue
            inside = sum(longer_words[start:start + len(words)] == words
                         for start in range(len(longer_words) - len(words) + 1))
            if inside and counts[longer] * inside >= min_share * counts[phrase]:
                contained = True
                break
        if not contained:
            kept.append(phrase)
    return kept


def topic_words_of(topic_model, topics, token_streams, settings):
    """Top words of every topic except the outlier topic -1.

    For each topic, the top bertopic.top_n_words (30) n-grams by c-TF-IDF are taken; an
    n-gram is dropped when a longer n-gram of the same 30 contains it and accounts for at
    least bertopic.contained_min_share (80%) of its occurrences in token_streams (all papers
    given to the model); the first bertopic.keep_words (10) that remain are kept, still in
    c-TF-IDF order (rank 1, 2, ...)."""
    candidates = {topic: [(phrase, weight) for phrase, weight in topic_model.get_topic(topic) if phrase]
                  for topic in sorted(set(topics)) if topic != OUTLIER_TOPIC}
    counts = ngram_counts(token_streams, {phrase for words in candidates.values() for phrase, _ in words}, settings)
    rows = []
    for topic, words in candidates.items():
        weight_of = dict(words)
        kept = drop_contained([phrase for phrase, _ in words], counts, settings["contained_min_share"])
        for rank, phrase in enumerate(kept[:settings["keep_words"]], start=1):
            rows.append({"topic": int(topic), "rank": rank, "phrase": light_form(phrase), "weight": float(weight_of[phrase])})
    return pd.DataFrame(rows, columns=TOPIC_WORD_COLUMNS)


def load_valid_embeddings(works, settings, embeddings_path, record_path):
    """The cached embeddings, which a separate step needs; stops if they are missing or do not match."""
    valid, reason = cache_is_valid(embeddings_path, record_path, works["doc_id"].tolist(), settings)
    if not valid:
        raise SystemExit(f"No valid embeddings ({reason}). Run first: python scripts/07_bertopic.py --step embeddings")
    return np.load(embeddings_path)
