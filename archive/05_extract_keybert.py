"""Stage 05 (E2): KeyBERT with SciBERT embeddings.

For each document, KeyBERT embeds the document and its candidate phrases with
the same model and keeps the top_n phrases closest to the document. The
similarity is the per-document score; keybert.aggregation turns these into one
score per phrase.

Candidates are KeyBERT's usual word n-grams (keybert.ngram_range), but built only
from runs of words with no stopword and no punctuation inside
(src/text.py word_run_ngrams), so every candidate appears word for word in the
text. KeyBERT's default vectorizer removes stopwords first and can join words
that are not next to each other.

SciBERT is not trained as a sentence-embedding model; sentence-transformers
adds mean pooling over its token vectors. The model is loaded from the local
safetensors copy in keybert.model (made once with tools/convert_scibert.py,
because the Hub copy uses an old pickle format that torch 2.6+ refuses to load).

Input:  data/interim/works_<run>.parquet
Output: data/interim/doc_candidates_E2_<run>.parquet   doc_id, phrase, score
        data/interim/candidates_raw_E2_<run>.parquet   phrase, score

Usage:
    python scripts/05_extract_keybert.py [--force] [--config path/to/config.yaml]
"""

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pyarrow as pa
import torch
from keybert import KeyBERT
from keybert.backend import BaseEmbedder
from sentence_transformers import SentenceTransformer

from src.config import DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, model_location, repo_path
from src.io import ParquetChunkWriter, iter_parquet_batches, read_parquet, write_parquet
from src.logging_setup import setup_logging
from src.text import aggregate_doc_scores, load_stopwords, word_run_vectorizer

STAGE = "05_extract_keybert"
METHOD = "E2"
DOC_SCHEMA = pa.schema([("doc_id", pa.string()), ("phrase", pa.string()), ("score", pa.float64())])


class BatchedEmbedder(BaseEmbedder):
    """Lets KeyBERT use a sentence-transformers model with the batch size from config."""

    def __init__(self, model, batch_size):
        super().__init__()
        self.model = model
        self.batch_size = batch_size

    def embed(self, documents, verbose=False):
        return self.model.encode(documents, batch_size=self.batch_size, show_progress_bar=verbose)


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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

    doc_output = data_file(config, "interim", f"doc_candidates_{METHOD}")
    output_path = candidates_file(config, METHOD, "raw")
    if output_path.exists() and not args.force:
        logger.info("Output exists, skipping (use --force to rerun): %s", output_path)
        return

    settings = config["keybert"]
    logger.info("Settings: %s", settings)
    set_seeds(config["project"]["seed"])

    location = model_location(settings["model"])
    logger.info("Embedding model loaded from: %s", location)
    model = SentenceTransformer(location, device=settings["device"])
    keybert = KeyBERT(model=BatchedEmbedder(model, settings["batch_size"]))

    docs_in = 0
    min_words, max_words = settings["ngram_range"]
    stopwords = load_stopwords(settings["stop_words"])
    works_path = data_file(config, "interim", "works")
    with ParquetChunkWriter(doc_output, DOC_SCHEMA) as writer:
        for works in iter_parquet_batches(works_path, settings["docs_per_chunk"], columns=["doc_id", "text"]):
            texts = works["text"].tolist()
            vectorizer = word_run_vectorizer(min_words, max_words, stopwords)
            results = keybert.extract_keywords(
                texts,
                vectorizer=vectorizer,
                top_n=settings["top_n"],
                use_mmr=settings["use_mmr"],
                diversity=settings["diversity"],
            )
            if len(texts) == 1:
                results = [results]  # KeyBERT returns a flat list for a single document

            rows = []
            for doc_id, keywords in zip(works["doc_id"], results):
                for phrase, score in keywords:
                    rows.append({"doc_id": doc_id, "phrase": phrase, "score": float(score)})
            writer.write(rows)
            docs_in += len(works)
            logger.info("Processed %d documents", docs_in)

    doc_scores = read_parquet(doc_output)
    candidates = aggregate_doc_scores(doc_scores, settings["aggregation"], config["project"]["seed"])
    write_parquet(candidates, output_path)

    logger.info("Rows in: %d documents", docs_in)
    logger.info("Rows out: %d document-phrase pairs, %d distinct phrases written to %s",
                len(doc_scores), len(candidates), output_path)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
