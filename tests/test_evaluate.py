"""Stage 12: scoring candidate lists against the checklist. Run with: pytest tests"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import bootstrap_interval, chance_in_list, loose_chances, loose_found  # noqa: E402

spec = importlib.util.spec_from_file_location("evaluate_stage", ROOT / "scripts" / "12_evaluate.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)

SETTINGS = {"full_list_methods": ["B2", "B3"], "early_groups": {"1": [1, 1], "2-5": [2, 5]}, "bootstrap_samples": 200,
            "extra_list_sizes": [1, 100], "loose_match_topic_methods": ["B2", "B3"],
            "word_groups": {"1 word": [1, 1], "2+ words": [2, 4]}}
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
    candidates = {"E1": table(("solar sail", 9.0), ("lunar base", 8.0), ("microsatellite", 7.0)),
                  "B2": table(("debris", 0.9), ("micro satellite", 0.5)), "B3": table()}
    results, by_group = stage.evaluate(candidates, CHECKLIST, SETTINGS, 42)
    row = results.set_index(["size_from", "method"])
    assert row.loc[("B2", "E1"), "phrases_in_list"] == 2          # cut to B2's size
    assert row.loc[("B2", "E1"), "share_found"] == 0.5
    assert row.loc[("B2", "B2"), "share_found"] == 0.25           # 'debris' is only a part, so it does not count
    assert row.loc[("whole list", "E1"), "share_found"] == 0.75   # 'microsatellite' = 'micro satellite'
    assert row.loc[("B3", "B3"), "found"] == 0 and row.loc[("B3", "E1"), "phrases_in_list"] == 0
    assert ("B2", "B3") not in row.index                          # full lists are not cut to each other's size
    assert row.loc[("top 1", "E1"), "found"] == 1 and ("top 1", "B2") not in row.index
    assert ("top 100", "E1") not in row.index                     # E1 has only 3 phrases
    groups = by_group.set_index(["size_from", "method", "early_abstracts"])
    assert groups.loc[("whole list", "E1", "2-5"), "share_found"] == 1.0


def test_interval_contains_the_mean():
    low, high = bootstrap_interval([1, 0, 1, 0, 1, 0, 0, 0, 1, 0], 500, 42)
    assert low < 0.4 < high


def test_results_without_e1():
    candidates = {"B2": table(("solar sail", 0.9)), "B3": table(("lunar base", 0.4))}
    results, _ = stage.evaluate(candidates, CHECKLIST, SETTINGS, 42)
    assert set(results["method"]) == {"B2", "B3"}
    loose, labels = stage.evaluate_loose(candidates, CHECKLIST, SETTINGS, {"B2": [], "B3": []})
    assert set(loose["method"]) == {"B2", "B3"} and labels["B2"] == ["", "", "exact", ""]


def loose_of(checklist_phrases, candidate_phrases, topic_words=None, size=None):
    candidates = table(*[(phrase, 1.0) for phrase in candidate_phrases])
    return loose_found(*loose_chances(checklist_phrases, candidates, size, topic_words))


def test_loose_match_inside_a_longer_phrase():
    loose, parts = loose_of(["light pollution", "space debris"], ["satellite light pollution", "space debris"])
    assert list(loose) == [1.0, 1.0] and list(parts["inside"]) == [1.0, 0.0] and list(parts["exact"]) == [0.0, 1.0]


def test_loose_match_needs_whole_words_in_order():
    loose, _ = loose_of(["ion", "pollution light"], ["ionosphere model", "satellite light pollution"])
    assert list(loose) == [0.0, 0.0]


def test_loose_match_within_one_topic_only():
    same_topic = [{"light", "pollution", "sky"}]
    two_topics = [{"light", "sky"}, {"pollution", "noise"}]
    assert list(loose_of(["light pollution"], [], same_topic)[1]["topic"]) == [1.0]
    assert list(loose_of(["light pollution"], [], two_topics)[0]) == [0.0]
    assert list(loose_of(["light pollution"], [], None)[0]) == [0.0]          # E1 has no topics


def test_each_phrase_is_counted_once_in_the_order_exact_inside_topic():
    loose, parts = loose_of(["light pollution"], ["light pollution", "satellite light pollution"],
                            [{"light", "pollution"}])
    assert loose[0] == 1.0 and parts["exact"][0] == 1.0 and parts["inside"][0] == 0.0 and parts["topic"][0] == 0.0


def test_loose_table_reports_sources_and_word_groups():
    checklist = pd.DataFrame({"phrase": ["light pollution", "exomoon", "solar sail"], "early_abstracts": [1, 2, 3]})
    candidates = {"B2": table(("satellite light pollution", 0.9), ("solar sail", 0.5)),
                  "B3": table(("moon", 0.1)), "E1": table(("exomoon search", 2.0), ("solar sail", 1.0))}
    topic_sets = {"B2": [{"satellite", "light", "pollution"}], "B3": [{"exomoon", "dust"}]}
    loose, labels = stage.evaluate_loose(candidates, checklist, SETTINGS, topic_sets)
    row = loose.set_index(["size_from", "method", "words"])
    assert row.loc[("whole list", "B2", "all"), "found_exact"] == 1
    assert row.loc[("whole list", "B2", "all"), "from_inside"] == 1
    assert row.loc[("whole list", "B3", "1 word"), "from_topic"] == 1
    assert row.loc[("whole list", "E1", "1 word"), "from_inside"] == 1
    assert row.loc[("whole list", "E1", "all"), "from_topic"] == 0
    assert row.loc[("whole list", "E1", "2+ words"), "checklist_phrases"] == 2
    assert labels == {"B2": ["inside", "", "exact"], "B3": ["", "topic", ""], "E1": ["", "inside", "exact"]}
