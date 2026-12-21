"""Stage 02: turn raw OpenAlex records into a clean table of works.

- rebuilds abstracts from the inverted index
- builds the text used by all later stages: title + ". " + abstract when
  text.use_title is true (just the title when the abstract is missing), the
  abstract alone when it is false; abstract_start is the character offset in
  text where the abstract begins (equal to the length of text when there is
  no abstract), so later stages can tell title mentions from abstract mentions
- keeps id, title, year, abstract, topics (all levels) and referenced works
- assigns each work to a period
- records where each work came from: found_by is 'topic' (primary topic in
  topics.txt), 'keyword' (no topic match) or 'both' (topic match and a keyword
  phrase in the title or abstract); matched_keywords lists the phrases found
  (whole words, case ignored, hyphens and spaces treated as equal)
- recases titles written in ALL CAPS or Title Case (src/recase.py) when
  text.recase_titles.enabled is true: title_recased holds the recased title,
  or nothing when the title was left as it is. Stages 03 and 04 give spaCy the
  text with this title; text itself is unchanged. The spelling counts come from
  the full corpus once data/interim/works_full.parquet exists, otherwise from
  this run, and are cached in data/interim/spellings_<run or full>.parquet
- drops works outside the years, works with no text, and duplicates

Input:  data/raw/works_raw_<run>.jsonl.gz
Output: data/interim/works_<run>.parquet
        data/interim/spellings_<run or full>.parquet (+ .json): cached spelling counts

Usage:
    python scripts/02_prepare.py [--force] [--config path/to/config.yaml]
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
from src.text import (assign_period, build_text, clean_whitespace, find_keywords, found_by, keyword_key,
                      keyword_pattern, keyword_prefixes, load_stopwords, rebuild_abstract)

STAGE = "02_prepare"


def short_id(openalex_url):
    """'https://openalex.org/W123' -> 'W123'."""
    return openalex_url.rsplit("/", 1)[-1] if openalex_url else None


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


def add_recased_titles(works, config, force, logger):
    """Add title_recased (see module docstring) and log how many titles were recased."""
    settings = config["text"]["recase_titles"]
    if not (settings["enabled"] and config["text"]["use_title"]):
        logger.info("Recasing titles: off (recase_titles.enabled=%s, use_title=%s)",
                    settings["enabled"], config["text"]["use_title"])
        return works.assign(title_recased=None)

    stopwords = load_stopwords(settings["stopwords"])
    styles = [title_style(title, stopwords, settings) for title in works["title"]]
    with_title = max(int((works["title"] != "").sum()), 1)
    for style, label in ((ALL_CAPS, "ALL CAPS"), (TITLE_CASE, "Title Case")):
        count = styles.count(style)
        logger.info("Titles in %s: %d of %d titles (%.1f%%)", label, count, with_title, 100 * count / with_title)

    full_works = repo_path(config["paths"]["interim"]) / "works_full.parquet"
    if is_sample_run(config) and full_works.exists():
        source = read_parquet(full_works, columns=["doc_id", "title", "abstract"])
        cache_path = repo_path(config["paths"]["interim"]) / "spellings_full.parquet"
        logger.info("Spelling counts: from the full corpus (%s)", full_works)
    else:
        source = works[["doc_id", "title", "abstract"]]
        cache_path = data_file(config, "interim", "spellings")
        logger.info("Spelling counts: from this run's works")
    spellings = load_or_build_spellings(source, cache_path, stopwords, settings, force, logger)
    abstract_spelling, capital_in_titles = spelling_lookup(spellings)

    recased, titles_changed, words_changed = [], 0, 0
    for title, style in zip(works["title"], styles):
        new_title, changed = recase_title(title, style, abstract_spelling, capital_in_titles)
        recased.append(new_title if changed else None)
        titles_changed += bool(changed)
        words_changed += changed
    logger.info("Recased %d titles (%.1f%% of titles), %d title words changed",
                titles_changed, 100 * titles_changed / with_title, words_changed)
    return works.assign(title_recased=recased)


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
    logger.info("Starting %s", STAGE)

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

    before = len(works)
    works = works.drop_duplicates("doc_id")
    logger.info("Dropped %d duplicate ids", before - len(works))

    before = len(works)
    works = works[works["period"].notna()]
    logger.info("Dropped %d works outside the years", before - len(works))

    before = len(works)
    works = works[works["text"].str.strip() != ""]
    logger.info("Dropped %d works with no text", before - len(works))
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
