"""Small client for the OpenAlex works endpoint: building filters, paging, retries,
trial samples and resumable full downloads."""

import json
import os
import random
import time

import requests

from src.io import read_jsonl_gz, write_jsonl_gz

RETRY_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_SAMPLE_SIZE = 10000  # OpenAlex limit for the sample parameter


class DailyBudgetExceeded(RuntimeError):
    """OpenAlex refused a request because the daily budget of the API key is used up."""


# ---------------------------------------------------------------------------
# Filters and queries
# ---------------------------------------------------------------------------

def base_filters(config):
    """Filters shared by every query: years, language, abstract present, work types, excluded sources."""
    oa = config["openalex"]
    filters = [
        f"publication_year:{config['years']['start']}-{config['years']['end']}",
        f"language:{oa['language']}",
        "has_abstract:true",
    ]
    if oa["work_types"]:
        filters.append("type:" + "|".join(oa["work_types"]))
    if oa.get("exclude_sources"):
        filters.append("primary_location.source.id:!" + "|".join(oa["exclude_sources"]))
    return filters


def topic_filter(config, topic_ids):
    """Filter for works carrying one of the topics (any topic or primary topic, set in config)."""
    match = config["openalex"]["topic_match"]
    if match == "any":
        field = "topics.id"
    elif match == "primary":
        field = "primary_topic.id"
    else:
        raise ValueError(f"openalex.topic_match must be 'any' or 'primary', got {match!r}")
    return f"{field}:" + "|".join(topic_ids)


def keyword_filter(config, keywords):
    """Filter for works whose title or abstract contains one of the phrases."""
    for keyword in keywords:
        if "," in keyword or '"' in keyword:
            raise ValueError(f"Keyword must not contain commas or quotes: {keyword!r}")
    phrases = " OR ".join(f'"{keyword}"' for keyword in keywords)
    return f"{config['openalex']['keyword_field']}:{phrases}"


def build_queries(config, topic_ids, keywords):
    """Return a list of filter strings. Each filter is one query; results are merged by work id.

    union:  one query for the topics and one for the keywords. With topic_match
            'primary', the keyword query leaves out works whose primary topic is in
            the topic list, so the two queries never overlap.
    narrow: one query that requires a topic and a keyword at the same time.
    """
    shared = base_filters(config)
    mode = config["openalex"]["keyword_mode"]

    if not topic_ids and not keywords:
        raise ValueError("Both the topics file and the keywords file are empty.")
    if mode not in ("union", "narrow"):
        raise ValueError(f"openalex.keyword_mode must be 'union' or 'narrow', got {mode!r}")
    if mode == "narrow" and not (topic_ids and keywords):
        raise ValueError("keyword_mode 'narrow' needs both topics and keywords.")

    if mode == "narrow":
        return [",".join(shared + [topic_filter(config, topic_ids), keyword_filter(config, keywords)])]

    queries = []
    if topic_ids:
        queries.append(",".join(shared + [topic_filter(config, topic_ids)]))
    if keywords:
        keyword_part = shared + [keyword_filter(config, keywords)]
        if topic_ids and config["openalex"]["topic_match"] == "primary":
            keyword_part.append("primary_topic.id:!" + "|".join(topic_ids))
        queries.append(",".join(keyword_part))
    return queries


def queries_can_overlap(config, queries):
    """True if one work can be returned by more than one query."""
    oa = config["openalex"]
    return len(queries) > 1 and oa["keyword_mode"] == "union" and oa["topic_match"] == "any"


def with_year(filter_string, year):
    """The same filter restricted to one publication year."""
    parts = [part for part in filter_string.split(",") if not part.startswith("publication_year:")]
    return ",".join([f"publication_year:{year}"] + parts)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class OpenAlexClient:
    def __init__(self, config, logger):
        oa = config["openalex"]
        self.base_url = oa["base_url"]
        self.per_page = oa["per_page"]
        self.max_retries = oa["max_retries"]
        self.retry_wait = oa["retry_wait_seconds"]
        self.pause = oa["pause_seconds"]
        self.timeout = oa["timeout_seconds"]
        self.fields = ",".join(oa["fields"])
        self.logger = logger
        self.session = requests.Session()
        self.request_count = 0

        self.mailto = os.environ.get(oa["mailto_env"])
        self.api_key = os.environ.get(oa["api_key_env"])
        if not self.mailto:
            logger.warning("No mailto found in environment variable %s.", oa["mailto_env"])
        if not self.api_key:
            logger.warning("No API key found in environment variable %s. "
                           "Paging past the first page may fail.", oa["api_key_env"])

    def get(self, params):
        """GET one page of works, retrying on rate limits and server errors.

        A 429 response whose body gives the reason 'daily_budget' stops at once with
        DailyBudgetExceeded. Other 429 responses wait for the Retry-After header if
        there is one, otherwise for the doubling retry wait.
        """
        params = dict(params)
        params["select"] = self.fields
        if self.mailto:
            params["mailto"] = self.mailto
        if self.api_key:
            params["api_key"] = self.api_key

        wait = self.retry_wait
        for attempt in range(1, self.max_retries + 1):
            pause_for = wait
            try:
                response = self.session.get(self.base_url, params=params, timeout=self.timeout)
            except requests.RequestException as error:
                self.logger.warning("Request failed (attempt %d): %s", attempt, error)
            else:
                self.request_count += 1
                if response.status_code == 200:
                    time.sleep(self.pause)
                    return response.json()
                if response.status_code == 429:
                    if rate_limit_reason(response) == "daily_budget":
                        raise DailyBudgetExceeded(
                            "OpenAlex daily budget is used up. It refills at midnight UTC; "
                            "run the script again after that. Finished parts are kept.")
                    retry_after = response.headers.get("Retry-After")
                    if retry_after and retry_after.strip().isdigit():
                        pause_for = int(retry_after)
                elif response.status_code not in RETRY_STATUS_CODES:
                    raise RuntimeError(f"OpenAlex returned {response.status_code}: {response.text[:500]}")
                self.logger.warning("OpenAlex returned %d (attempt %d), waiting %s seconds",
                                    response.status_code, attempt, pause_for)
            time.sleep(pause_for)
            wait *= 2
        raise RuntimeError(f"OpenAlex request failed after {self.max_retries} attempts.")

    def count(self, filter_string):
        """Number of works matching a filter."""
        data = self.get({"filter": filter_string, "per_page": 1})
        return data["meta"]["count"]

    def iterate_all(self, filter_string):
        """Yield every work matching a filter, using cursor paging."""
        cursor = "*"
        page = 0
        while cursor:
            data = self.get({"filter": filter_string, "per_page": self.per_page, "cursor": cursor})
            for work in data["results"]:
                yield work
            page += 1
            if page % 50 == 0:
                self.logger.info("Downloaded %d pages (%d works) for this query", page, page * self.per_page)
            cursor = data["meta"].get("next_cursor")
            if not data["results"]:
                break

    def iterate_sample(self, filter_string, sample_size, seed):
        """Yield a random sample of works matching a filter. The same seed gives the same sample."""
        if sample_size > MAX_SAMPLE_SIZE:
            raise ValueError(f"OpenAlex samples are limited to {MAX_SAMPLE_SIZE} works.")
        page = 1
        returned = 0
        while returned < sample_size:
            data = self.get({"filter": filter_string, "per_page": self.per_page,
                             "sample": sample_size, "seed": seed, "page": page})
            if not data["results"]:
                break
            for work in data["results"]:
                yield work
                returned += 1
            page += 1


def rate_limit_reason(response):
    """The 'reason' field of a 429 response body, or None."""
    try:
        body = response.json()
    except ValueError:
        return None
    return body.get("reason") if isinstance(body, dict) else None


# ---------------------------------------------------------------------------
# Trial sample
# ---------------------------------------------------------------------------

def split_sample(counts, sample_size):
    """Split sample_size between queries in proportion to their counts.

    Largest-remainder rounding, so the shares add up to sample_size exactly
    (or to the total count, if that is smaller). Returns a list of ints.
    """
    total = sum(counts)
    if total == 0:
        return [0] * len(counts)
    target = min(sample_size, total)
    exact = [target * count / total for count in counts]
    shares = [int(value) for value in exact]
    remainders = sorted(range(len(counts)), key=lambda i: (exact[i] - shares[i], counts[i]), reverse=True)
    for i in remainders[:target - sum(shares)]:
        shares[i] += 1
    return shares


def collect_sample(client, queries, sample_size, seed, can_overlap, logger):
    """Yield a seeded trial sample of works.

    Queries that cannot overlap: sample_size is split between the queries in
    proportion to their counts, and each query is sampled with its share.
    Queries that can overlap: each query is sampled with sample_size, the samples
    are merged, and sample_size works are drawn from the merged set. That sample is
    not proportional to the queries' sizes.
    """
    counts = [client.count(filter_string) for filter_string in queries]

    if not can_overlap:
        shares = split_sample(counts, sample_size)
        for number, (count, share) in enumerate(zip(counts, shares), start=1):
            logger.info("Query %d of %d: %d works, sample share %d", number, len(queries), count, share)
        seen_ids = set()
        for filter_string, share in zip(queries, shares):
            if share == 0:
                continue
            for work in client.iterate_sample(filter_string, share, seed):
                if work["id"] not in seen_ids:  # duplicate check kept as a safeguard
                    seen_ids.add(work["id"])
                    yield work
        return

    logger.warning("The queries can overlap (topic_match 'any'), so the trial sample is not "
                   "proportional to the queries' sizes.")
    merged = {}
    for number, (filter_string, count) in enumerate(zip(queries, counts), start=1):
        logger.info("Query %d of %d: %d works", number, len(queries), count)
        for work in client.iterate_sample(filter_string, sample_size, seed):
            merged.setdefault(work["id"], work)
    logger.info("Merged sample before final draw: %d works", len(merged))
    ids = sorted(merged)
    if len(ids) > sample_size:
        ids = sorted(random.Random(seed).sample(ids, sample_size))
    for work_id in ids:
        yield merged[work_id]


# ---------------------------------------------------------------------------
# Full run: one part per query and year, so an interrupted download can resume
# ---------------------------------------------------------------------------

def part_paths(parts_dir, query_number, year):
    stem = f"q{query_number}_{year}"
    return parts_dir / f"{stem}.jsonl.gz", parts_dir / f"{stem}.json"


def part_is_finished(data_path, meta_path, filter_string):
    """True if the part was completed earlier with exactly the same filter."""
    if not (data_path.exists() and meta_path.exists()):
        return False
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return meta.get("filter") == filter_string


def download_parts(client, queries, years, parts_dir, force, logger):
    """Download every query split by publication year, one file per part.

    Each part is saved as soon as it is complete, with its filter stored next to it.
    A part is skipped if it is finished and its filter is unchanged, unless force is set.
    Returns the list of part data files, in query and year order.
    """
    parts_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for number, query in enumerate(queries, start=1):
        for year in years:
            filter_string = with_year(query, year)
            data_path, meta_path = part_paths(parts_dir, number, year)
            paths.append(data_path)
            if not force and part_is_finished(data_path, meta_path, filter_string):
                logger.info("Part q%d %d: finished earlier, skipping", number, year)
                continue
            written = write_jsonl_gz(client.iterate_all(filter_string), data_path)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({"filter": filter_string, "works": written}, f, indent=2)
            logger.info("Part q%d %d: %d works saved to %s", number, year, written, data_path)
    return paths


def combine_parts(part_files):
    """Yield the works of all parts, each work once (first occurrence wins)."""
    seen_ids = set()
    for path in part_files:
        for work in read_jsonl_gz(path):
            if work["id"] not in seen_ids:
                seen_ids.add(work["id"])
                yield work
