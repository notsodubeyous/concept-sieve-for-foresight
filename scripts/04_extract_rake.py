"""Stage 04 (E1): RAKE (Rapid Automatic Keyword Extraction) plus grammar patterns.

E1 forms its own candidates:
1. Standard RAKE candidates: each sentence is split at stopwords and punctuation;
   the remaining word runs are the candidates, scored by the degree-to-frequency
   ratio of their words within the document.
2. Grammar-pattern candidates: part-of-speech chunk patterns (config
   rake.grammar_patterns, NLTK syntax over Penn Treebank tags) matched in each
   sentence. These are E1's own patterns, separate from the shared noun phrases
   of stage 03. A pattern phrase gets the sum of its RAKE word scores.
rake.combine decides how the two sets are joined:
    union      all RAKE candidates plus all grammar-pattern candidates
    intersect  only RAKE candidates that also match a grammar pattern
Both kinds of candidate are contiguous in the text. spaCy (and RAKE) read the
text with the recased title of stage 02 (src/recase.py).

Per-document scores are turned into one score per phrase with rake.aggregation.

Input:  data/interim/works_<run>.parquet, sentences_<run>.parquet
Output: data/interim/doc_candidates_E1_<run>.parquet   doc_id, phrase, score
        data/interim/candidates_raw_E1_<run>.parquet   phrase, score

Usage:
    python scripts/04_extract_rake.py [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from bisect import bisect_right
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyarrow as pa
import spacy
from rake_nltk import Rake

from src.config import DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, repo_path
from src.io import ParquetChunkWriter, iter_parquet_batches, read_parquet, read_parquet_for_docs, write_parquet
from src.logging_setup import setup_logging
from src.recase import tagging_text
from src.text import (INNER_HYPHEN, aggregate_doc_scores, grammar_chunker, grammar_phrases, light_form,
                      load_stopwords)

STAGE = "04_extract_rake"
METHOD = "E1"
DOC_SCHEMA = pa.schema([("doc_id", pa.string()), ("phrase", pa.string()), ("score", pa.float64())])


def rake_scores_for_document(sentences, settings, stopwords):
    """Run RAKE on one document. Returns ({phrase: score}, {word: word score})."""
    rake = Rake(stopwords=stopwords, min_length=settings["min_words"], max_length=settings["max_words"],
                include_repeated_phrases=False)
    # hyphens inside words become spaces so 'low-Earth orbit' stays one run of words
    rake.extract_keywords_from_sentences([INNER_HYPHEN.sub(" ", sentence) for sentence in sentences])
    phrase_scores = {light_form(phrase): score for score, phrase in rake.get_ranked_phrases_with_scores()}
    word_scores = {word: rake.degree[word] / rake.frequency_dist[word] for word in rake.frequency_dist}
    return phrase_scores, word_scores


def grammar_candidates(doc, sentence_starts, chunker, max_words):
    """Grammar-pattern phrases of one spaCy document, matched sentence by sentence."""
    by_sentence = {}
    for token in doc:
        if token.is_space:
            continue
        sentence = bisect_right(sentence_starts, token.idx) - 1
        by_sentence.setdefault(sentence, []).append((token.text, token.tag_, token.idx, token.idx + len(token)))
    phrases = set()
    for tagged_tokens in by_sentence.values():
        for start, end in grammar_phrases(tagged_tokens, chunker, max_words):
            phrases.add(light_form(doc.text[start:end]))
    return phrases


def combine(phrase_scores, word_scores, pattern_phrases, how):
    """Join RAKE and grammar-pattern candidates. Returns {phrase: score}."""
    if how == "intersect":
        return {phrase: score for phrase, score in phrase_scores.items() if phrase in pattern_phrases}
    if how == "union":
        combined = dict(phrase_scores)
        for phrase in pattern_phrases:
            if phrase not in combined:
                combined[phrase] = sum(word_scores.get(word, 0.0) for word in phrase.split())
        return combined
    raise ValueError(f"rake.combine must be union or intersect, got {how!r}")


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

    settings = config["rake"]
    logger.info("Settings: %s", settings)
    stopwords = load_stopwords(settings["stopwords"])
    chunker = grammar_chunker(settings["grammar_patterns"])
    nlp = spacy.load(config["nlp"]["spacy_model"], disable=["parser", "ner", "lemmatizer"])
    works_path = data_file(config, "interim", "works")
    sentences_path = data_file(config, "interim", "sentences")

    docs_in = 0
    with ParquetChunkWriter(doc_output, DOC_SCHEMA) as writer:
        for works in iter_parquet_batches(works_path, config["nlp"]["docs_per_chunk"], columns=["doc_id", "text", "title_recased"]):
            doc_ids = works["doc_id"].tolist()
            texts = [tagging_text(text, title) for text, title in zip(works["text"], works["title_recased"])]
            sentences = read_parquet_for_docs(sentences_path, doc_ids)
            sentences_by_doc = {doc_id: group.sort_values("sentence_index")
                                for doc_id, group in sentences.groupby("doc_id")}

            rows = []
            for doc_id, text, doc in zip(doc_ids, texts, nlp.pipe(texts, batch_size=config["nlp"]["batch_size"])):
                doc_sentences = sentences_by_doc.get(doc_id)
                if doc_sentences is None:
                    continue
                starts = doc_sentences["start_char"].tolist()
                sentence_texts = [text[start:end] for start, end in zip(starts, doc_sentences["end_char"])]
                phrase_scores, word_scores = rake_scores_for_document(sentence_texts, settings, stopwords)
                pattern_phrases = grammar_candidates(doc, starts, chunker, settings["grammar_max_words"])
                combined = combine(phrase_scores, word_scores, pattern_phrases, settings["combine"])
                rows.extend({"doc_id": doc_id, "phrase": phrase, "score": float(score)}
                            for phrase, score in combined.items())
            writer.write(rows)
            docs_in += len(works)
            logger.info("Processed %d documents", docs_in)

    doc_scores = read_parquet(doc_output)
    candidates = aggregate_doc_scores(doc_scores, settings["aggregation"])
    write_parquet(candidates, output_path)

    logger.info("Rows in: %d documents", docs_in)
    logger.info("Rows out: %d document-phrase pairs, %d distinct phrases written to %s",
                len(doc_scores), len(candidates), output_path)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
