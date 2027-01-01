"""Tests for recording where each paper came from (stage 02, found_by).
Run with: pytest tests"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.text import build_text, clean_processing_text, find_keywords, found_by, keyword_key, keyword_pattern, keyword_prefixes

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


CLEAN = {"remove_latex": True, "max_inline_math_chars": 200, "remove_urls_emails": True, "normalise_dashes": True,
         "section_separator": "%%%%"}


def test_clean_removes_latex_and_keeps_length():
    text = r"A flux of $S_{\rm 1}=0.3\pm0.1$ mJy at $z$ near \(x^2\) and \[y\] with \tau decay."
    cleaned, changed = clean_processing_text(text, CLEAN)
    assert len(cleaned) == len(text) and changed["latex"]
    assert "$" not in cleaned and "\\" not in cleaned and "mJy" in cleaned and "decay" in cleaned


def test_clean_keeps_dollar_amounts():
    text = "It costs $5 million and $3 more."
    assert clean_processing_text(text, CLEAN)[0] == text


def test_clean_removes_urls_and_emails():
    text = "Data at https://doi.org/10.5281/zenodo.1. Contact a.b@c-d.org now."
    cleaned, changed = clean_processing_text(text, CLEAN)
    assert "doi" not in cleaned and "@" not in cleaned and changed["urls_emails"]
    assert cleaned.split() == ["Data", "at", ".", "Contact", "now."]


def test_clean_normalises_dashes():
    cleaned, _ = clean_processing_text("Earth\u2013Moon, low\u2010Earth, \u2212 5, a\u2014b", CLEAN)
    assert cleaned == "Earth-Moon, low-Earth, - 5, a-b"


def test_section_separator_is_blanked_and_length_kept():
    text = "Introduction.%%%%Methods are new."
    clean, changed = clean_processing_text(text, CLEAN)
    assert clean == "Introduction.    Methods are new." and len(clean) == len(text)
    assert changed["section_separators"]


def test_language_filter():
    from src.config import load_config
    from src.text import is_english
    settings = load_config()["text"]["language_filter"]
    assert is_english("We study the orbit of a small satellite and its decay.", settings)
    assert not is_english("北斗卫星伪距观测值存在一类与卫星相关的系统误差", settings)
    assert not is_english("En este trabajo se presenta un estudio de la dinámica orbital de los satélites.", settings)
    assert not is_english("Wir untersuchen die Umlaufbahn eines kleinen Satelliten und seinen Zerfall.", settings)


def test_provenance_with_an_empty_keyword_list(tmp_path):
    """Stage 02 with keywords.txt fully commented out: every work is found by topic."""
    import importlib.util

    import pandas as pd

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("prepare_stage", root / "scripts" / "02_prepare.py")
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    (tmp_path / "topics.txt").write_text("T1\n")
    (tmp_path / "keywords.txt").write_text("# space debris\n# cubesat\n")
    config = {"paths": {"topics_file": str(tmp_path / "topics.txt"), "keywords_file": str(tmp_path / "keywords.txt")}}
    works = pd.DataFrame({"title": ["Space debris"], "abstract": ["A cubesat study."], "primary_topic_id": ["T1"]})
    result = stage.add_provenance(works, config)
    assert result["found_by"].tolist() == ["topic"] and result["matched_keywords"].tolist() == [[]]


def load_prepare_stage():
    import importlib.util
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("prepare_stage_topics", root / "scripts" / "02_prepare.py")
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    return stage


def test_excluded_topics_are_dropped_in_both_id_formats():
    import logging

    import pandas as pd

    stage = load_prepare_stage()
    works = pd.DataFrame({
        "doc_id": ["W1", "W2", "W3", "W4", "W5", "W6"],
        "primary_topic_id": ["T10039", "https://openalex.org/T10026", "T11082", None,
                             "https://openalex.org/T11701", "T10039"],
        "found_by": ["topic", "topic", "topic", "keyword", "topic", "keyword"],   # W6: found by keyword only
    })
    excluded = ["T10039", "https://openalex.org/T10026"]
    kept = stage.drop_excluded_topics(works, excluded, logging.getLogger("test"))
    assert kept["doc_id"].tolist() == ["W3", "W4", "W5"]       # kept topic, no primary topic, full-address id
    assert kept["primary_topic_id"].tolist()[0] == "T11082" and kept["primary_topic_id"].isna().tolist()[1]


def test_real_config_lists_the_six_excluded_topics():
    from src.config import load_config, read_list_file, repo_path

    for window in ("early", "late"):
        config = load_config(window=window)
        excluded = set(config["excluded_topics"])
        assert excluded == {"T10039", "T10026", "T10477", "T10744", "T10463", "T11323"}
        assert not excluded & set(read_list_file(repo_path(config["paths"]["topics_file"])))
