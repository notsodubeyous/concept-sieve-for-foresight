"""Stage 01: download space-related works from OpenAlex.

Selection: OpenAlex topics (topics.txt) and keyword phrases (keywords.txt),
combined as set in config.yaml, plus the year, language, abstract, work type and
excluded-source filters. With topic_match 'primary' and keyword_mode 'union', the
keyword query leaves out works whose primary topic is in topics.txt, so the two
queries do not overlap.

Trial run (project.sample_size set): sample_size is split between the queries in
proportion to their counts, and each query is sampled with its share.

Full run (sample_size null): each query is downloaded year by year. Every finished
part is saved at once to data/raw/parts/ with its filter, so a run stopped by the
OpenAlex daily budget can be started again and skips finished parts. A part whose
filter changed is downloaded again. --force downloads every part again.

The two windows (windows in config.yaml) are downloaded separately with --window. The
yearly parts of a full run are shared, since a part depends only on its year and filter.

Output: data/raw/works_raw_<run>.jsonl.gz with the raw OpenAlex records; <run> starts
with the window.
Abstracts stay as inverted indexes here; stage 02 rebuilds the text.

Usage:
    python scripts/01_collect.py [--window early|late] [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_CONFIG_PATH, load_config, read_list_file, repo_path, run_label
from src.io import write_jsonl_gz
from src.logging_setup import setup_logging
from src.openalex import (DailyBudgetExceeded, OpenAlexClient, build_queries, collect_sample, combine_parts,
                          download_parts, queries_can_overlap)

STAGE = "01_collect"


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

    output_path = repo_path(config["paths"]["raw"]) / f"works_raw_{run_label(config)}.jsonl.gz"
    if output_path.exists() and not args.force:
        logger.info("Output exists, skipping (use --force to rerun): %s", output_path)
        return

    topic_ids = read_list_file(repo_path(config["paths"]["topics_file"]))
    keywords = read_list_file(repo_path(config["paths"]["keywords_file"]))
    sample_size = config["project"]["sample_size"]
    seed = config["project"]["seed"]

    logger.info("Settings: years=%s-%s, language=%s, work_types=%s, exclude_sources=%s",
                config["years"]["start"], config["years"]["end"], config["openalex"]["language"],
                config["openalex"]["work_types"], config["openalex"]["exclude_sources"])
    logger.info("Settings: per_page=%s, pause_seconds=%s, keyword_field=%s", config["openalex"]["per_page"],
                config["openalex"]["pause_seconds"], config["openalex"]["keyword_field"])
    logger.info("Settings: topic_match=%s, keyword_mode=%s, sample_size=%s, seed=%s",
                config["openalex"]["topic_match"], config["openalex"]["keyword_mode"], sample_size, seed)
    logger.info("Input: %d topic ids, %d keywords", len(topic_ids), len(keywords))

    queries = build_queries(config, topic_ids, keywords)
    for number, filter_string in enumerate(queries, start=1):
        logger.info("Query %d filter: %s", number, filter_string)

    client = OpenAlexClient(config, logger)
    try:
        if sample_size is not None:
            works = collect_sample(client, queries, sample_size, seed, queries_can_overlap(config, queries), logger)
        else:
            years = range(config["years"]["start"], config["years"]["end"] + 1)
            parts = download_parts(client, queries, years, repo_path(config["paths"]["raw_parts"]),
                                   args.force, logger)
            works = combine_parts(parts)
        written = write_jsonl_gz(works, output_path)
    except DailyBudgetExceeded as error:
        logger.error("%s", error)
        logger.info("Requests sent: %d", client.request_count)
        sys.exit(1)

    logger.info("Requests sent: %d", client.request_count)
    logger.info("Rows out: %d works written to %s", written, output_path)
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
