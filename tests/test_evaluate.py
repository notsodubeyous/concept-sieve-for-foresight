"""Stage 12: scoring candidate lists against the checklist. Run with: pytest tests"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import bootstrap_interval, chance_in_list  # noqa: E402

spec = importlib.util.spec_from_file_location("evaluate_stage", ROOT / "scripts" / "12_evaluate.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)

SETTINGS = {"full_list_methods": ["B2", "B3"], "early_groups": {"1": [1, 1], "2-5": [2, 5]}, "bootstrap_samples": 200,
            "extra_list_sizes": [1, 100]}
CHECKLIST = pd.DataFrame({"phrase": ["space debris removal", "micro satellite", "solar sail", "lunar base"],
                          "early_abstracts": [1, 1, 3, 5]})


def table(*rows):
    return pd.DataFrame(rows, columns=["phrase", "score"])


def test_ties_at_the_cut_share_the_places_left():
    candidates = table(("a b", 9.0), ("c d", 5.0), ("e f", 5.0), ("g h", 5.0), ("i j", 1.0))
    chances = chance_in_list(candidates, 2)
    assert chances["ab"] == 1.0 and chances["cd"] == pytest.approx(1 / 3) and "ij" not in chances
    assert sum(chances.values()) == pytest.approx(2)
    assert sum(chance_in_list(candidates, None).values()) == 5
    assert chance_in_list(candidates, 0) == {}


def test_results_at_equal_size():
    candidates = {"B1": table(("solar sail", 9.0), ("lunar base", 8.0), ("microsatellite", 7.0)),
                  "B2": table(("debris", 0.9), ("micro satellite", 0.5)), "B3": table()}
    results, by_group = stage.evaluate(candidates, CHECKLIST, SETTINGS, 42)
    row = results.set_index(["size_from", "method"])
    assert row.loc[("B2", "B1"), "phrases_in_list"] == 2          # cut to B2's size
    assert row.loc[("B2", "B1"), "share_found"] == 0.5
    assert row.loc[("B2", "B2"), "share_found"] == 0.25           # 'debris' is only a part, so it does not count
    assert row.loc[("whole list", "B1"), "share_found"] == 0.75   # 'microsatellite' = 'micro satellite'
    assert row.loc[("B3", "B3"), "found"] == 0 and row.loc[("B3", "B1"), "phrases_in_list"] == 0
    assert ("B2", "B3") not in row.index                          # full lists are not cut to each other's size
    assert row.loc[("top 1", "B1"), "found"] == 1 and ("top 1", "B2") not in row.index
    assert ("top 100", "B1") not in row.index                     # B1 has only 3 phrases
    groups = by_group.set_index(["size_from", "method", "early_abstracts"])
    assert groups.loc[("whole list", "B1", "2-5"), "share_found"] == 1.0


def test_interval_contains_the_mean():
    low, high = bootstrap_interval([1, 0, 1, 0, 1, 0, 0, 0, 1, 0], 500, 42)
    assert low < 0.4 < high
