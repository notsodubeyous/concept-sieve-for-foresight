"""Tests for the shared ranking (src/text.py, rank_phrases) and E1 word scores.
Run with: pytest tests"""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.text import load_stopwords, rank_phrases

REPO = Path(__file__).resolve().parent.parent


def table(phrases, scores):
    return pd.DataFrame({"phrase": phrases, "score": scores})


def test_highest_score_first():
    ranked = rank_phrases(table(["a", "b", "c"], [1.0, 3.0, 2.0]), seed=42)
    assert ranked["phrase"].tolist() == ["b", "c", "a"]


def test_ties_do_not_depend_on_input_order_and_repeat_with_seed():
    phrases = [f"phrase {i:02d}" for i in range(30)]
    forward = rank_phrases(table(phrases, [1.0] * 30), seed=42)["phrase"].tolist()
    backward = rank_phrases(table(phrases[::-1], [1.0] * 30), seed=42)["phrase"].tolist()
    assert forward == backward
    assert forward != sorted(phrases)                       # not alphabetical
    assert rank_phrases(table(phrases, [1.0] * 30), seed=7)["phrase"].tolist() != forward


def test_rake_word_scores_use_long_runs():
    spec = importlib.util.spec_from_file_location("e1", REPO / "scripts" / "04_extract_rake.py")
    e1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e1)
    settings = {"min_words": 1, "max_words": 2}
    sentences = ["Large variations of solar wind speed occur.", "Large variations matter."]
    phrases, words = e1.rake_scores_for_document(sentences, settings, load_stopwords("spacy_english"))
    # the four-word run is too long to be a candidate, but its words still get scores
    assert "solar wind speed occur" not in phrases
    assert words["solar"] > 0 and words["large"] > 0
    assert phrases["large variations"] == words["large"] + words["variations"]


def test_rake_splits_at_unicode_punctuation():
    spec = importlib.util.spec_from_file_location("e1", REPO / "scripts" / "04_extract_rake.py")
    e1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e1)
    settings = {"min_words": 1, "max_words": 4}
    sentence = "The \u2018Infinity\u2019 nebula and \u201cserve\u201d selection [new] stars \u2013 chapter five."
    phrases, _ = e1.rake_scores_for_document([sentence], settings, load_stopwords("spacy_english"))
    assert "infinity" in phrases and "nebula" in phrases
    assert not any(char in phrase for phrase in phrases for char in "\u2018\u2019\u201c\u201d[]\u2013")
    assert "stars chapter" not in " | ".join(phrases)
