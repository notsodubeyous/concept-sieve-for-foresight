"""Stage 13: labels for checklist phrases by the B2 topics of their early papers, and the
check on missing method files. Run with: pytest tests"""

import importlib.util
import logging
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, methods_with_input  # noqa: E402

spec = importlib.util.spec_from_file_location("absorption_stage", ROOT / "scripts" / "13_absorption.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
LOGGER = logging.getLogger("test")


def test_each_label():
    assert stage.absorption_label(True, [3, -1]) == "kept"
    assert stage.absorption_label(False, [3, 5]) == "absorbed"
    assert stage.absorption_label(False, [-1, -1]) == "set aside"
    assert stage.absorption_label(False, [3, -1]) == "mixed"


def test_every_phrase_gets_one_label():
    checklist = pd.DataFrame({"phrase": ["solar sail", "exomoon", "light pollution", "lunar base", "space tug"],
                              "early_abstracts": [1, 2, 1, 2, 1]})
    papers = {"solar sail": ["W1"], "exomoon": ["W2", "W3"], "light pollution": ["W4"],
              "lunar base": ["W1", "W4"], "space tug": ["W5"]}
    doc_topic = {"W1": 0, "W2": 0, "W3": 1, "W4": -1, "W5": -1}
    b2 = pd.DataFrame({"phrase": ["solar sail", "satellite light pollution"], "score": [0.9, 0.5]})
    b3 = pd.DataFrame({"phrase": ["space tug"], "score": [0.3]})
    table = stage.absorption_table(checklist, papers, doc_topic, b2, b3, [{"exomoon", "dust"}])
    assert table["label"].tolist() == ["kept", "absorbed", "set aside", "mixed", "set aside"]
    assert table["in_B3"].tolist() == [None, False, False, False, True]
    assert table["B2_loose"].tolist() == ["exact", "topic", "inside", "", ""]
    assert table.loc[1, "topics"] == "0;1" and table.loc[1, "topic_sizes"] == "2;1"
    summary = stage.label_summary(table).set_index("label")
    assert summary["phrases"].sum() == len(checklist) and summary.loc["set aside", "in_B3"] == 1


def test_a_different_early_count_is_an_error():
    checklist = pd.DataFrame({"phrase": ["solar sail"], "early_abstracts": [2]})
    with pytest.raises(ValueError, match="different number of early papers"):
        stage.check_counts(checklist, {"solar sail": ["W1"]})
    stage.check_counts(checklist, {"solar sail": ["W1", "W2"]})


def test_early_papers_are_counted_as_in_stage_05(tmp_path):
    from src.normalise import build_resources, segmented_tokens

    texts = ["Solar sail. A solar-sail mission", "Lunar base", "Solar sails for cubesats"]
    works = pd.DataFrame({"doc_id": ["W1", "W2", "W3"], "text": texts, "abstract_start": [12, 10, 12]})
    works.to_parquet(tmp_path / "works.parquet")
    counts = {}
    for text in texts:
        for token, _, _, _ in segmented_tokens(text):
            counts[token] = counts.get(token, 0) + 1
    resources = build_resources(counts.items(), [], load_config()["cleanup"])
    papers = stage.early_papers(["solar sail"], tmp_path / "works.parquet", resources, 2)
    assert papers == {"solar sail": ["W1", "W3"]}


def test_a_paper_without_b2_topic_is_an_error():
    checklist = pd.DataFrame({"phrase": ["solar sail"], "early_abstracts": [1]})
    with pytest.raises(ValueError, match="no B2 topic"):
        stage.absorption_table(checklist, {"solar sail": ["W9"]}, {}, pd.DataFrame({"phrase": [], "score": []}),
                               pd.DataFrame({"phrase": [], "score": []}), [])


# --- missing method files (src/config.py methods_with_input, stages 08 to 13) ----------

def config_in(tmp_path):
    config = load_config()
    config["paths"] = {**config["paths"], "interim": str(tmp_path / "interim"), "processed": str(tmp_path / "processed")}
    return config


def write_list(config, method, rows):
    from src.config import candidates_file
    path = candidates_file(config, method, "clean")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"phrase": [f"p{i}" for i in range(rows)], "score": [1.0] * rows}).to_parquet(path)


def test_missing_e1_is_skipped_with_a_message(tmp_path, caplog):
    config = config_in(tmp_path)
    write_list(config, "B2", 2)
    write_list(config, "B3", 1)
    with caplog.at_level(logging.INFO):
        assert methods_with_input(config, ["B2", "B3", "E1"], "clean", LOGGER, explicit=False) == ["B2", "B3"]
    assert "E1: no output yet" in caplog.text and "08_cleanup.py" in caplog.text


def test_missing_b2_or_b3_stops_with_the_file_and_script(tmp_path):
    config = config_in(tmp_path)
    write_list(config, "B2", 2)
    with pytest.raises(SystemExit, match=r"B3: .*candidates_clean_B3.* Run first: python scripts/08_cleanup.py"):
        methods_with_input(config, ["B2", "B3", "E1"], "clean", LOGGER, explicit=False)
    with pytest.raises(SystemExit, match=r"Run first: python scripts/07_bertopic.py"):
        methods_with_input(config, ["B3"], "raw", LOGGER, explicit=False)


def test_empty_b3_list_gives_a_warning(tmp_path, caplog):
    config = config_in(tmp_path)
    write_list(config, "B2", 2)
    write_list(config, "B3", 0)
    with caplog.at_level(logging.WARNING):
        assert methods_with_input(config, ["B2", "B3"], "clean", LOGGER, explicit=False) == ["B2", "B3"]
    assert "B3: the candidate list is empty" in caplog.text


def test_explicit_methods_check_only_those_selected(tmp_path):
    config = config_in(tmp_path)
    write_list(config, "B2", 2)
    assert methods_with_input(config, ["B2"], "clean", LOGGER, explicit=True) == ["B2"]   # B3 not selected
    with pytest.raises(SystemExit, match="E1: "):
        methods_with_input(config, ["B2", "E1"], "clean", LOGGER, explicit=True)          # E1 selected
