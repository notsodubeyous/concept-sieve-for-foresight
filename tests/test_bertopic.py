"""Stage 07: B3 sees only B2's outlier papers, and the embedding cache is tied to its ids and model."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("bertopic_stage", ROOT / "scripts" / "07_bertopic.py")
bertopic_stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bertopic_stage)

SETTINGS = {"embedding_model": "gebhart/scitbert-2015-ci", "embedding_input": "text"}


def test_b3_gets_only_outlier_papers_with_their_own_embedding_rows():
    doc_topics = pd.DataFrame({"doc_id": ["W1", "W2", "W3", "W4", "W5"], "topic": [0, -1, 1, -1, -1]})
    embeddings = np.arange(10, dtype=float).reshape(5, 2)   # row i belongs to doc i
    positions, ids, rows = bertopic_stage.outlier_subset(doc_topics, embeddings)
    assert ids == ["W2", "W4", "W5"]
    assert rows.tolist() == [[2.0, 3.0], [6.0, 7.0], [8.0, 9.0]]
    assert positions.tolist() == [1, 3, 4]


def save_cache(tmp_path, doc_ids, settings, n_rows):
    embeddings_path, record_path = tmp_path / "embeddings.npy", tmp_path / "embeddings.json"
    np.save(embeddings_path, np.zeros((n_rows, 2)))
    record_path.write_text(json.dumps(bertopic_stage.embedding_record(doc_ids, settings)))
    return embeddings_path, record_path


def test_cache_needs_same_ids_order_model_and_input(tmp_path):
    paths = save_cache(tmp_path, ["W1", "W2"], SETTINGS, 2)
    assert bertopic_stage.cache_is_valid(*paths, ["W1", "W2"], SETTINGS)[0]
    assert not bertopic_stage.cache_is_valid(*paths, ["W2", "W1"], SETTINGS)[0]          # same count, other order
    assert not bertopic_stage.cache_is_valid(*paths, ["W1", "W3"], SETTINGS)[0]          # same count, other ids
    assert not bertopic_stage.cache_is_valid(*paths, ["W1", "W2"], dict(SETTINGS, embedding_model="other"))[0]
    assert not bertopic_stage.cache_is_valid(*paths, ["W1", "W2"],
                                             dict(SETTINGS, embedding_input="title_sep_abstract"))[0]


def test_cache_without_record_is_not_used(tmp_path):
    embeddings_path = tmp_path / "embeddings.npy"
    np.save(embeddings_path, np.zeros((2, 2)))
    assert not bertopic_stage.cache_is_valid(embeddings_path, tmp_path / "embeddings.json", ["W1", "W2"], SETTINGS)[0]
