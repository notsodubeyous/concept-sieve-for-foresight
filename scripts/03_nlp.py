"""Stage 03: shared language processing for all later stages.

For every work's text (spaCy reads the text with the recased title of stage 02,
src/recase.py; positions refer to the unchanged text):
- splits sentences (spaCy)
- finds shared noun phrases with part-of-speech patterns (used by B2 outliers and later E3;
  the extraction methods E1, E2 and B1 form their own candidates)
- counts how often each surface form of each word occurs, using the recased title
  (used by the clean-up rules to decide which words are abbreviations)
- finds abbreviation definitions with the Schwartz and Hearst algorithm (used by the clean-up rules)

Input:  data/interim/works_<run>.parquet
Output: data/interim/sentences_<run>.parquet       doc_id, sentence_index, start_char, end_char
        data/interim/noun_phrases_<run>.parquet    doc_id, sentence_index, phrase, start_char, end_char
        data/interim/token_forms_<run>.parquet     form, count
        data/interim/abbreviations_<run>.parquet   doc_id, short_form, long_form

Usage:
    python scripts/03_nlp.py [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pyarrow as pa
import spacy

from src.config import DEFAULT_CONFIG_PATH, data_file, load_config, repo_path
from src.io import ParquetChunkWriter, iter_parquet_batches, write_parquet
from src.logging_setup import setup_logging
from src.normalise import find_abbreviations, tokenize
from src.recase import tagging_text
from src.text import noun_phrase_regex, noun_phrases_in_sentence

STAGE = "03_nlp"

SENTENCE_SCHEMA = pa.schema([
    ("doc_id", pa.string()), ("sentence_index", pa.int32()),
    ("start_char", pa.int32()), ("end_char", pa.int32()),
])
NOUN_PHRASE_SCHEMA = pa.schema([
    ("doc_id", pa.string()), ("sentence_index", pa.int32()), ("phrase", pa.string()),
    ("start_char", pa.int32()), ("end_char", pa.int32()),
])
ABBREVIATION_SCHEMA = pa.schema([
    ("doc_id", pa.string()), ("short_form", pa.string()), ("long_form", pa.string()),
])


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

    input_path = data_file(config, "interim", "works")
    outputs = {
        "sentences": data_file(config, "interim", "sentences"),
        "noun_phrases": data_file(config, "interim", "noun_phrases"),
        "token_forms": data_file(config, "interim", "token_forms"),
        "abbreviations": data_file(config, "interim", "abbreviations"),
    }
    if all(path.exists() for path in outputs.values()) and not args.force:
        logger.info("Outputs exist, skipping (use --force to rerun): %s", list(outputs.values()))
        return

    nlp_config = config["nlp"]
    np_settings = nlp_config["noun_phrases"]
    logger.info("Settings: spacy_model=%s, batch_size=%s, docs_per_chunk=%s",
                nlp_config["spacy_model"], nlp_config["batch_size"], nlp_config["docs_per_chunk"])
    logger.info("Settings: noun_phrases=%s", np_settings)

    nlp = spacy.load(nlp_config["spacy_model"], disable=["ner", "lemmatizer"])
    pattern = noun_phrase_regex(np_settings)
    form_counts = Counter()
    docs_in = 0

    with ParquetChunkWriter(outputs["sentences"], SENTENCE_SCHEMA) as sentence_writer, \
         ParquetChunkWriter(outputs["noun_phrases"], NOUN_PHRASE_SCHEMA) as phrase_writer, \
         ParquetChunkWriter(outputs["abbreviations"], ABBREVIATION_SCHEMA) as abbreviation_writer:

        for works in iter_parquet_batches(input_path, nlp_config["docs_per_chunk"], columns=["doc_id", "text", "title_recased"]):
            sentence_rows, phrase_rows, abbreviation_rows = [], [], []
            texts = works["text"].tolist()
            spacy_texts = [tagging_text(text, title) for text, title in zip(texts, works["title_recased"])]
            doc_ids = works["doc_id"].tolist()

            for doc_id, text, doc in zip(doc_ids, texts, nlp.pipe(spacy_texts, batch_size=nlp_config["batch_size"])):
                for sentence_index, sentence in enumerate(doc.sents):
                    sentence_rows.append({"doc_id": doc_id, "sentence_index": sentence_index,
                                          "start_char": sentence.start_char, "end_char": sentence.end_char})
                    for phrase, start_char, end_char in noun_phrases_in_sentence(sentence, np_settings, pattern):
                        phrase_rows.append({"doc_id": doc_id, "sentence_index": sentence_index, "phrase": phrase,
                                            "start_char": start_char, "end_char": end_char})
                form_counts.update(token for token, _, _ in tokenize(doc.text))
                for short_form, long_form in find_abbreviations(text):
                    abbreviation_rows.append({"doc_id": doc_id, "short_form": short_form, "long_form": long_form})

            sentence_writer.write(sentence_rows)
            phrase_writer.write(phrase_rows)
            abbreviation_writer.write(abbreviation_rows)
            docs_in += len(works)
            logger.info("Processed %d documents", docs_in)

    token_forms = pd.DataFrame(form_counts.items(), columns=["form", "count"]).sort_values("form")
    write_parquet(token_forms, outputs["token_forms"])

    logger.info("Rows in: %d documents", docs_in)
    logger.info("Rows out: %d sentences, %d noun phrase occurrences, %d word forms, %d abbreviation definitions",
                sentence_writer.rows_written, phrase_writer.rows_written, len(token_forms),
                abbreviation_writer.rows_written)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
