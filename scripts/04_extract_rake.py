"""Stage 04 (B1): plain RAKE (Rapid Automatic Keyword Extraction).

Each sentence is split at stopwords and punctuation; the remaining word runs are
the candidates, scored by the degree-to-frequency ratio of their words within the
document (a phrase's score is the sum of its word scores). Per-document scores are
turned into one score per phrase with rake.aggregation.

Hyphenated words ('low-ionization', 'STFT-based') stay one word during extraction,
so they are never cut at the hyphen and count as one word for min_words and
max_words. Word runs longer than max_words are dropped, never cut, but still count
for the word scores. Raw phrases keep their hyphens; stage 08 turns them into
spaces like every other method's phrases.

RAKE lowercases every word, so it reads the text itself (the recased title of
stage 02 would make no difference).

Input:  data/interim/works_<run>.parquet, sentences_<run>.parquet
Output: data/interim/doc_candidates_B1_<run>.parquet   doc_id, phrase, score
        data/interim/candidates_raw_B1_<run>.parquet   phrase, score

Usage:
    python scripts/04_extract_rake.py [--force] [--config path/to/config.yaml]
"""

import argparse
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyarrow as pa
from rake_nltk import Rake

from src.config import DEFAULT_CONFIG_PATH, candidates_file, data_file, load_config, repo_path
from src.io import ParquetChunkWriter, iter_parquet_batches, read_parquet, read_parquet_for_docs, write_parquet
from src.logging_setup import setup_logging
from src.text import INNER_HYPHEN, aggregate_doc_scores, clean_whitespace, load_stopwords

STAGE = "04_extract_rake"
REMOVED_TEXT = re.compile(r" {2,}")
# every Unicode punctuation character (categories P*: quotes such as ‘ ’ “ ”, dashes,
# brackets, ...). RAKE splits only at the ASCII punctuation it knows, so each of
# these is replaced by a comma before RAKE reads the sentence.
UNICODE_PUNCTUATION = re.compile("[" + "".join(re.escape(chr(code)) for code in range(sys.maxunicode + 1)
                                               if unicodedata.category(chr(code)).startswith("P")) + "]")
# a hyphen inside a word is kept (as '-'); any other punctuation character is a split point
RAKE_SPLIT = re.compile(f"(?P<hyphen>{INNER_HYPHEN.pattern})|{UNICODE_PUNCTUATION.pattern}")
# RAKE's word tokenizer: words with inner hyphens stay one token; other punctuation is its own token
RAKE_WORD = re.compile(r"\w+(?:-\w+)*|[^\w\s]")
METHOD = "B1"
DOC_SCHEMA = pa.schema([("doc_id", pa.string()), ("phrase", pa.string()), ("score", pa.float64())])


def rake_input(sentence):
    """Prepare a sentence for RAKE: a hyphen inside a word is kept, so 'low-Earth'
    stays one word; every other punctuation character and text removed in stage 02
    (two or more spaces) become a comma, where RAKE splits."""
    sentence = RAKE_SPLIT.sub(lambda m: "-" if m.group("hyphen") else " , ", sentence)
    return REMOVED_TEXT.sub(" , ", sentence)


def raw_form(phrase):
    """Lowercase and single spaces. Hyphens are kept; stage 08 normalises them."""
    return clean_whitespace(phrase.lower())


def rake_scores_for_document(sentences, settings, stopwords):
    """Run RAKE on one document. Returns ({phrase: score}, {word: word score}).

    Word scores (degree / frequency) come from all of the document's word runs,
    whatever their length; min_words and max_words only decide which runs become
    candidates. (rake-nltk's own min_length/max_length would also drop the long
    runs from the word scores, so they are not used.)
    """
    rake = Rake(stopwords=stopwords, include_repeated_phrases=False, word_tokenizer=RAKE_WORD.findall)
    rake.extract_keywords_from_sentences([rake_input(sentence) for sentence in sentences])
    phrase_scores = {raw_form(phrase): score for score, phrase in rake.get_ranked_phrases_with_scores()
                     if settings["min_words"] <= len(phrase.split()) <= settings["max_words"]}
    word_scores = {word: rake.degree[word] / rake.frequency_dist[word] for word in rake.frequency_dist}
    return phrase_scores, word_scores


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
    works_path = data_file(config, "interim", "works")
    sentences_path = data_file(config, "interim", "sentences")

    docs_in = 0
    with ParquetChunkWriter(doc_output, DOC_SCHEMA) as writer:
        for works in iter_parquet_batches(works_path, config["nlp"]["docs_per_chunk"], columns=["doc_id", "text"]):
            doc_ids = works["doc_id"].tolist()
            texts = works["text"].tolist()
            sentences = read_parquet_for_docs(sentences_path, doc_ids)
            sentences_by_doc = {doc_id: group.sort_values("sentence_index")
                                for doc_id, group in sentences.groupby("doc_id")}

            rows = []
            for doc_id, text in zip(doc_ids, texts):
                doc_sentences = sentences_by_doc.get(doc_id)
                if doc_sentences is None:
                    continue
                starts = doc_sentences["start_char"].tolist()
                sentence_texts = [text[start:end] for start, end in zip(starts, doc_sentences["end_char"])]
                phrase_scores, _ = rake_scores_for_document(sentence_texts, settings, stopwords)
                rows.extend({"doc_id": doc_id, "phrase": phrase, "score": float(score)}
                            for phrase, score in phrase_scores.items())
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
