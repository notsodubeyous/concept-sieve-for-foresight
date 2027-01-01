"""Tests for the shared ranking (src/text.py, rank_phrases).
Run with: pytest tests"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.text import rank_phrases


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
