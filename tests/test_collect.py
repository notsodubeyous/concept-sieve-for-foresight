"""Tests for paper selection and downloading in src/openalex.py (stage 01).
No internet connection is used: the OpenAlex client is replaced by fakes.
Run with: pytest tests"""

import json
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io import read_jsonl_gz
from src.openalex import (DailyBudgetExceeded, OpenAlexClient, base_filters, build_queries, collect_sample,
                          combine_parts, download_parts, queries_can_overlap, split_sample, with_year)

LOGGER = logging.getLogger("test")


def make_config(**openalex_changes):
    openalex = {
        "base_url": "https://api.openalex.org/works", "mailto_env": "TEST_NO_MAILTO", "api_key_env": "TEST_NO_KEY",
        "per_page": 100, "max_retries": 3, "retry_wait_seconds": 0, "pause_seconds": 0, "timeout_seconds": 1,
        "language": "en", "work_types": ["article", "review"], "topic_match": "primary",
        "keyword_mode": "union", "keyword_field": "title_and_abstract.search.exact",
        "exclude_sources": ["S4377196257"], "fields": ["id", "title"],
    }
    openalex.update(openalex_changes)
    return {"openalex": openalex, "years": {"start": 2015, "end": 2025}}


# --- filters and queries ---------------------------------------------------

def test_excluded_source_filter():
    filters = base_filters(make_config())
    assert "primary_location.source.id:!S4377196257" in filters


def test_several_excluded_sources_share_one_negation():
    filters = base_filters(make_config(exclude_sources=["S1", "S2"]))
    assert "primary_location.source.id:!S1|S2" in filters


def test_no_excluded_source_filter_when_list_is_empty():
    filters = base_filters(make_config(exclude_sources=[]))
    assert not any(f.startswith("primary_location.source.id") for f in filters)


def test_primary_union_builds_two_queries_without_overlap():
    queries = build_queries(make_config(), ["T11082", "T12042"], ["space debris", "cubesat"])
    assert len(queries) == 2
    topic_query, keyword_query = queries
    assert "primary_topic.id:T11082|T12042" in topic_query.split(",")
    assert "primary_topic.id:!T11082|T12042" in keyword_query.split(",")
    assert 'title_and_abstract.search.exact:"space debris" OR "cubesat"' in keyword_query.split(",")
    assert not queries_can_overlap(make_config(), queries)


def test_any_topic_keeps_overlapping_queries():
    config = make_config(topic_match="any")
    queries = build_queries(config, ["T11082"], ["space debris"])
    assert not any("!T11082" in query for query in queries)
    assert queries_can_overlap(config, queries)


def test_narrow_mode_unchanged():
    queries = build_queries(make_config(keyword_mode="narrow"), ["T11082"], ["space debris"])
    assert len(queries) == 1
    assert "!T11082" not in queries[0]


def test_with_year_replaces_the_year_range():
    query = build_queries(make_config(), ["T1"], [])[0]
    yearly = with_year(query, 2019)
    assert "publication_year:2019" in yearly.split(",")
    assert "publication_year:2015-2025" not in yearly


# --- proportional trial sample ----------------------------------------------

@pytest.mark.parametrize("counts, sample_size", [
    ([300000, 65000], 2000), ([1, 1, 1], 2000), ([7, 0, 3], 5), ([123457, 98765, 5], 1000)])
def test_sample_split_adds_up(counts, sample_size):
    shares = split_sample(counts, sample_size)
    assert sum(shares) == min(sample_size, sum(counts))
    assert all(share <= count for share, count in zip(shares, counts))


def test_sample_split_is_proportional():
    assert split_sample([3000, 1000], 2000) == [1500, 500]
    assert split_sample([10, 0], 4) == [4, 0]


class FakeClient:
    """Stands in for OpenAlexClient: each filter string maps to a list of works."""

    def __init__(self, works_by_filter):
        self.works_by_filter = works_by_filter
        self.calls = []

    def count(self, filter_string):
        return len(self.works_by_filter[filter_string])

    def iterate_sample(self, filter_string, sample_size, seed):
        self.calls.append(("sample", filter_string, sample_size))
        return iter(self.works_by_filter[filter_string][:sample_size])

    def iterate_all(self, filter_string):
        self.calls.append(("all", filter_string))
        return iter(self.works_by_filter.get(filter_string, []))


def test_proportional_sample_skips_zero_shares():
    client = FakeClient({"a": [{"id": f"A{i}"} for i in range(90)], "b": [{"id": f"B{i}"} for i in range(10)],
                         "c": []})
    works = list(collect_sample(client, ["a", "b", "c"], 20, 42, False, LOGGER))
    assert len(works) == 20
    assert ("sample", "a", 18) in client.calls and ("sample", "b", 2) in client.calls
    assert not any(call[1] == "c" for call in client.calls)


# --- resumable full download --------------------------------------------------

def test_finished_parts_are_skipped(tmp_path):
    query = "publication_year:2015-2016,language:en"
    works = {with_year(query, 2015): [{"id": "W1"}], with_year(query, 2016): [{"id": "W2"}, {"id": "W1"}]}
    client = FakeClient(works)

    parts = download_parts(client, [query], [2015, 2016], tmp_path, False, LOGGER)
    assert len(client.calls) == 2
    assert [work["id"] for work in combine_parts(parts)] == ["W1", "W2"]  # duplicates removed

    client.calls.clear()
    download_parts(client, [query], [2015, 2016], tmp_path, False, LOGGER)
    assert client.calls == []  # nothing downloaded again

    download_parts(client, [query], [2015, 2016], tmp_path, True, LOGGER)
    assert len(client.calls) == 2  # --force downloads everything again


def test_part_with_changed_filter_is_downloaded_again(tmp_path):
    old_query = "publication_year:2015-2015,language:en"
    new_query = "publication_year:2015-2015,language:de"
    client = FakeClient({with_year(old_query, 2015): [{"id": "W1"}], with_year(new_query, 2015): [{"id": "W9"}]})
    download_parts(client, [old_query], [2015], tmp_path, False, LOGGER)
    client.calls.clear()

    parts = download_parts(client, [new_query], [2015], tmp_path, False, LOGGER)
    assert client.calls == [("all", with_year(new_query, 2015))]
    assert [work["id"] for work in read_jsonl_gz(parts[0])] == ["W9"]
    meta = json.loads((tmp_path / "q1_2015.json").read_text())
    assert meta["filter"] == with_year(new_query, 2015)


# --- rate limits ----------------------------------------------------------------

class FakeResponse:
    def __init__(self, status_code, body, headers=None):
        self.status_code = status_code
        self.body = body
        self.headers = headers or {}
        self.text = json.dumps(body)

    def json(self):
        return self.body


def client_with_responses(responses):
    client = OpenAlexClient(make_config(), LOGGER)
    queue = list(responses)
    client.session.get = lambda *args, **kwargs: queue.pop(0)
    return client


def test_daily_budget_stops_at_once():
    client = client_with_responses([FakeResponse(429, {"reason": "daily_budget"}),
                                    FakeResponse(200, {"meta": {"count": 1}, "results": []})])
    with pytest.raises(DailyBudgetExceeded, match="midnight UTC"):
        client.get({"filter": "x"})
    assert client.request_count == 1


def test_other_rate_limit_waits_and_retries():
    client = client_with_responses([FakeResponse(429, {"reason": "too_many_requests"}, {"Retry-After": "0"}),
                                    FakeResponse(200, {"meta": {"count": 5}, "results": []})])
    assert client.count("x") == 5
    assert client.request_count == 2


def test_topics_only_with_the_real_keywords_file():
    """keywords.txt has every line commented out: works are selected by topics only."""
    from src.config import load_config, read_list_file, repo_path
    keywords = read_list_file(repo_path(load_config()["paths"]["keywords_file"]))
    assert keywords == []
    queries = build_queries(make_config(), ["T11082", "T12042"], keywords)
    assert len(queries) == 1
    assert "primary_topic.id:T11082|T12042" in queries[0] and "search" not in queries[0]
    assert not queries_can_overlap(make_config(), queries)
