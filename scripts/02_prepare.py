"""Stage 02: turn raw OpenAlex records into a clean table of works.

- first drops works whose primary topic is in excluded_topics (config.yaml), in both
  windows and also for works found by keyword; works with no primary topic are kept
  and counted. Stops with an error if an excluded topic is still left afterwards
- rebuilds abstracts from the inverted index
- builds the text used by all later stages: title + ". " + abstract when
  text.use_title is true (just the title when the abstract is missing), the
  abstract alone when it is false; abstract_start is the character offset in
  text where the abstract begins (equal to the length of text when there is
  no abstract), so later stages can tell title mentions from abstract mentions
- cleans that text (text.clean): removes LaTeX math ($...$, $$...$$, \\(...\\),
  \\[...\\]) and LaTeX commands (\\tau), URLs and email addresses, and turns every
  Unicode hyphen or dash into '-', and blanks the "%%%%" that OpenAlex puts
  between abstract sections. Removed parts become spaces, so the length and
  all character positions stay the same as in text_original (the text before
  cleaning); later stages treat two or more spaces as a phrase boundary
- keeps id, title, year, abstract, topics (all levels) and referenced works
- assigns each work to a period
- records where each work came from: found_by is 'topic' (primary topic in
  topics.txt), 'keyword' (no topic match) or 'both' (topic match and a keyword
  phrase in the title or abstract); matched_keywords lists the phrases found
  (whole words, case ignored, hyphens and spaces treated as equal)
- recases titles written in ALL CAPS or Title Case (src/recase.py) when
  text.recase_titles.enabled is true: title_recased holds the recased title,
  or nothing when the title was left as it is. Stage 03 gives spaCy the
  text with this title; text itself is unchanged. Recasing reads the cleaned
  title and abstract (from text). The spelling counts come from
  the full run of the same window once its works file exists, otherwise from
  this run (never from the other window), and are cached in data/interim/spellings_<run or full>.parquet
- drops works outside the years, works with no text, and duplicates
- drops works that are not English (text.language_filter): the abstract (or the
  title, when there is no abstract) must be mostly Latin letters and contain enough
  common English words (text.language_filter.english_words); the number dropped and some examples are logged
- document_types: logs how many works each type outside document_types.allowed
  would remove, and removes them only when document_types.apply is true

Input:  data/raw/works_raw_<run>.jsonl.gz
Output: data/interim/works_<run>.parquet
        data/interim/spellings_<run or full>.parquet (+ .json): cached spelling counts

Usage:
    python scripts/02_prepare.py [--window early|late] [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import DEFAULT_CONFIG_PATH, data_file, is_sample_run, load_config, read_list_file, repo_path
from src.io import read_jsonl_gz, read_parquet, write_parquet
from src.logging_setup import setup_logging
from src.recase import (ALL_CAPS, TITLE_CASE, load_or_build_spellings, recase_title, spelling_lookup,
                        title_style)
from src.text import (assign_period, build_text, clean_processing_text, clean_whitespace, find_keywords, found_by,
                      is_english, keyword_key, keyword_pattern, keyword_prefixes, load_stopwords, rebuild_abstract)

STAGE = "02_prepare"


def short_id(openalex_url):
    """'https://openalex.org/W123' -> 'W123'."""
    return openalex_url.rsplit("/", 1)[-1] if openalex_url else None


def drop_excluded_topics(works, excluded_topics, logger):
    """Drop works whose primary topic is in excluded_topics. Ids are compared in short
    form, so 'T10039' and 'https://openalex.org/T10039' are the same topic. Works with no
    primary topic are kept. Raises ValueError if an excluded topic is still present."""
    excluded = {short_id(str(topic)) for topic in excluded_topics}
    topic = works["primary_topic_id"].map(lambda value: short_id(value) if isinstance(value, str) and value else None)
    removed = topic.isin(excluded)
    logger.info("Excluded topics: %d works before the filter", len(works))
    for topic_id in sorted(excluded):
        logger.info("Excluded topics: %d works removed with primary topic %s", int((topic == topic_id).sum()), topic_id)
    logger.info("Excluded topics: %d works with no primary topic (kept)", int(topic.isna().sum()))
    kept = works[~removed].copy()
    kept["primary_topic_id"] = topic[~removed]
    left = kept["primary_topic_id"].isin(excluded)
    if left.any():
        raise ValueError(f"{int(left.sum())} works still have an excluded primary topic after the filter")
    logger.info("Excluded topics: %d works removed, %d left", int(removed.sum()), len(kept))
    return kept.reset_index(drop=True)


def topic_record(topic):
    """Flatten one OpenAlex topic with its subfield, field and domain."""
    return {
        "topic_id": short_id(topic.get("id")),
        "topic": topic.get("display_name"),
        "score": topic.get("score"),
        "subfield_id": short_id((topic.get("subfield") or {}).get("id")),
        "subfield": (topic.get("subfield") or {}).get("display_name"),
        "field_id": short_id((topic.get("field") or {}).get("id")),
        "field": (topic.get("field") or {}).get("display_name"),
        "domain_id": short_id((topic.get("domain") or {}).get("id")),
        "domain": (topic.get("domain") or {}).get("display_name"),
    }


def prepare_work(raw, config):
    years = config["years"]
    title = clean_whitespace(raw.get("title"))
    abstract = rebuild_abstract(raw.get("abstract_inverted_index"))
    text, abstract_start = build_text(title, abstract, config["text"]["use_title"])
    year = raw.get("publication_year")
    primary = raw.get("primary_topic") or {}
    return {
        "doc_id": short_id(raw["id"]),
        "title": title,
        "year": year,
        "period": assign_period(year, years["start"], years["end"], config["periods"]["length_years"]),
        "type": raw.get("type"),
        "abstract": abstract,
        "text": text,
        "abstract_start": abstract_start,
        "primary_topic_id": short_id(primary.get("id")),
        "topics": [topic_record(topic) for topic in raw.get("topics") or []],
        "referenced_works": [short_id(work) for work in raw.get("referenced_works") or []],
    }


def add_provenance(works, config):
    """Add found_by and matched_keywords (see module docstring)."""
    topic_ids = set(read_list_file(repo_path(config["paths"]["topics_file"])))
    keywords = read_list_file(repo_path(config["paths"]["keywords_file"]))
    keyword_by_key = {}
    for keyword in keywords:
        keyword_by_key.setdefault(keyword_key(keyword), keyword)
    pattern = keyword_pattern(keywords) if keywords else None
    prefixes = keyword_prefixes(keywords)

    matched, sources = [], []
    for title, abstract, primary_topic in zip(works["title"], works["abstract"], works["primary_topic_id"]):
        found = find_keywords(f"{title}\n{abstract}", pattern, keyword_by_key, prefixes) if pattern else []
        matched.append(found)
        sources.append(found_by(primary_topic in topic_ids, bool(found)))
    return works.assign(found_by=sources, matched_keywords=matched)


def clean_texts(works, config, logger):
    """Clean text (see module docstring); keep the text before cleaning in text_original."""
    settings = config["text"]["clean"]
    cleaned, changed = [], {}
    for text in works["text"]:
        new_text, steps = clean_processing_text(text, settings)
        cleaned.append(new_text)
        for step, was_changed in steps.items():
            changed[step] = changed.get(step, 0) + was_changed
    logger.info("Cleaning settings: %s", settings)
    for step, label in (("latex", "LaTeX math or commands removed"), ("urls_emails", "URLs or email addresses removed"),
                        ("dashes", "dashes turned into hyphens"),
                        ("section_separators", "section separators removed")):
        if step in changed:
            logger.info("Works with %s: %d of %d", label, changed[step], len(works))
    return works.assign(text_original=works["text"], text=cleaned)


def drop_non_english(works, config, logger):
    """Drop works whose abstract (or title, when there is no abstract) is not English."""
    settings = config["text"]["language_filter"]
    if not settings["enabled"]:
        logger.info("Language filter: off")
        return works
    checked = [text[start:] if start < len(text) else text
               for text, start in zip(works["text"], works["abstract_start"])]
    english = pd.Series([is_english(text, settings) for text in checked], index=works.index)
    logger.info("Language filter settings: %s", settings)
    logger.info("Dropped %d of %d works that are not English", int((~english).sum()), len(works))
    for doc_id, title in zip(works.loc[~english, "doc_id"].head(10), works.loc[~english, "title"].head(10)):
        logger.info("  not English: %s %s", doc_id, str(title)[:80])
    return works[english]


def filter_document_types(works, config, logger):
    """Log how many works each type outside document_types.allowed removes; remove them if apply is true."""
    settings = config["document_types"]
    excluded = works.loc[~works["type"].isin(settings["allowed"]), "type"]
    logger.info("Document types: allowed %s, apply=%s", settings["allowed"], settings["apply"])
    logger.info("Works per type: %s", works["type"].value_counts().to_dict())
    logger.info("Works an excluded type would remove: %d of %d, per type %s",
                len(excluded), len(works), excluded.value_counts().to_dict())
    if not settings["apply"]:
        logger.info("Document type filter not applied (document_types.apply is false)")
        return works
    return works[works["type"].isin(settings["allowed"])]


def cleaned_title_and_abstract(works):
    """Title and abstract as they appear in the cleaned text (text starts with the title)."""
    titles = [text[:len(title)] if start > 0 else "" for text, title, start
              in zip(works["text"], works["title"], works["abstract_start"])]
    abstracts = [text[start:] for text, start in zip(works["text"], works["abstract_start"])]
    return works[["doc_id"]].assign(title=titles, abstract=abstracts)


def add_recased_titles(works, config, force, logger):
    """Add title_recased (see module docstring) and log how many titles were recased."""
    settings = config["text"]["recase_titles"]
    if not (settings["enabled"] and config["text"]["use_title"]):
        logger.info("Recasing titles: off (recase_titles.enabled=%s, use_title=%s)",
                    settings["enabled"], config["text"]["use_title"])
        return works.assign(title_recased=None)

    stopwords = load_stopwords(settings["stopwords"])
    clean = cleaned_title_and_abstract(works)
    styles = [title_style(title, stopwords, settings) for title in clean["title"]]
    with_title = max(int((works["title"] != "").sum()), 1)
    for style, label in ((ALL_CAPS, "ALL CAPS"), (TITLE_CASE, "Title Case")):
        count = styles.count(style)
        logger.info("Titles in %s: %d of %d titles (%.1f%%)", label, count, with_title, 100 * count / with_title)

    full_works = repo_path(config["paths"]["interim"]) / f"works_{config['window']}_full.parquet"
    if is_sample_run(config) and full_works.exists():
        source = cleaned_title_and_abstract(read_parquet(full_works, columns=["doc_id", "title", "text",
                                                                               "abstract_start"]))
        cache_path = repo_path(config["paths"]["interim"]) / f"spellings_{config['window']}_full.parquet"
        logger.info("Spelling counts: from the full corpus (%s)", full_works)
    else:
        source = clean
        cache_path = data_file(config, "interim", "spellings")
        logger.info("Spelling counts: from this run's works")
    spellings = load_or_build_spellings(source, cache_path, stopwords, settings, force, logger)
    abstract_spelling, capital_in_titles = spelling_lookup(spellings)

    recased, titles_changed, words_changed = [], 0, 0
    for title, style in zip(clean["title"], styles):
        new_title, changed = recase_title(title, style, abstract_spelling, capital_in_titles)
        recased.append(new_title if changed else None)
        titles_changed += bool(changed)
        words_changed += changed
    logger.info("Recased %d titles (%.1f%% of titles), %d title words changed",
                titles_changed, 100 * titles_changed / with_title, words_changed)
    return works.assign(title_recased=recased)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--window", choices=["early", "late"], default="early",
                        help="Which papers: early (read by every method) or late (only counted). Default: early.")
    parser.add_argument("--force", action="store_true", help="Run even if the output already exists.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config, args.window)
    logger = setup_logging(STAGE, repo_path(config["paths"]["logs"]))
    start_time = time.time()
    logger.info("Starting %s (window: %s, %s-%s)", STAGE, args.window,
                config["years"]["start"], config["years"]["end"])

    input_path = data_file(config, "raw", "works_raw", "jsonl.gz")
    output_path = data_file(config, "interim", "works")
    if output_path.exists() and not args.force:
        logger.info("Output exists, skipping (use --force to rerun): %s", output_path)
        return

    logger.info("Settings: years=%s-%s, period_length=%s, use_title=%s",
                config["years"]["start"], config["years"]["end"], config["periods"]["length_years"],
                config["text"]["use_title"])

    rows = []
    rows_in = 0
    for raw in read_jsonl_gz(input_path):
        rows_in += 1
        rows.append(prepare_work(raw, config))
    works = pd.DataFrame(rows)
    logger.info("Rows in: %d raw records from %s", rows_in, input_path)
    works = drop_excluded_topics(works, config["excluded_topics"], logger)

    before = len(works)
    works = works.drop_duplicates("doc_id")
    logger.info("Dropped %d duplicate ids", before - len(works))

    before = len(works)
    works = works[works["period"].notna()]
    logger.info("Dropped %d works outside the years", before - len(works))

    works = clean_texts(works, config, logger)
    before = len(works)
    works = works[works["text"].str.strip() != ""]
    logger.info("Dropped %d works with no text", before - len(works))
    works = drop_non_english(works, config, logger)
    works = filter_document_types(works, config, logger)
    title_only = int((works["abstract"] == "").sum())
    logger.info("Works with a title but no abstract (text = title only): %d", title_only)

    works = add_provenance(works, config)
    works = add_recased_titles(works, config, args.force, logger)
    works = works.sort_values("doc_id").reset_index(drop=True)
    write_parquet(works, output_path)

    logger.info("Works per period: %s", works["period"].value_counts().sort_index().to_dict())
    logger.info("Works per found_by: %s", works["found_by"].value_counts().to_dict())
    logger.info("Rows out: %d works written to %s", len(works), output_path)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
