"""Tests for recording where each paper came from (stage 02, found_by).
Run with: pytest tests"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.text import build_text, find_keywords, found_by, keyword_key, keyword_pattern, keyword_prefixes

KEYWORDS = ["space debris", "active debris removal", "debris removal", "on-orbit servicing", "cubesat",
            "space robot", "space robotics"]


def find(text):
    keyword_by_key = {}
    for keyword in KEYWORDS:
        keyword_by_key.setdefault(keyword_key(keyword), keyword)
    return find_keywords(text, keyword_pattern(KEYWORDS), keyword_by_key, keyword_prefixes(KEYWORDS))


def test_whole_words_case_and_hyphens():
    assert find("Space-Debris and On orbit servicing") == ["space debris", "on-orbit servicing"]
    assert find("CubeSats are small") == []          # 'cubesats' is not the whole word 'cubesat'
    assert find("A space robotics lab") == ["space robotics"]


def test_overlapping_keywords_are_all_found():
    assert find("Active debris removal works.") == ["active debris removal", "debris removal"]


def test_keyword_that_starts_another_keyword():
    keywords = ["space debris", "space debris removal"]
    keyword_by_key = {keyword_key(k): k for k in keywords}
    found = find_keywords("Space debris removal", keyword_pattern(keywords), keyword_by_key,
                          keyword_prefixes(keywords))
    assert found == ["space debris", "space debris removal"]


def test_found_by():
    assert found_by(topic_match=True, keyword_match=False) == "topic"
    assert found_by(topic_match=True, keyword_match=True) == "both"
    assert found_by(topic_match=False, keyword_match=True) == "keyword"
    assert found_by(topic_match=False, keyword_match=False) == "keyword"


def test_build_text_title_and_abstract():
    text, abstract_start = build_text("Space Debris Removal", "We study debris.", use_title=True)
    assert text == "Space Debris Removal. We study debris."
    assert text[abstract_start:] == "We study debris."


def test_build_text_title_only_and_abstract_only():
    assert build_text("Space Debris", "", use_title=True) == ("Space Debris", len("Space Debris"))
    assert build_text("", "We study debris.", use_title=True) == ("We study debris.", 0)
    assert build_text("Space Debris", "We study debris.", use_title=False) == ("We study debris.", 0)
    assert build_text("", "", use_title=True) == ("", 0)
