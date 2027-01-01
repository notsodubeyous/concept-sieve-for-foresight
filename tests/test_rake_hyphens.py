"""E1 keeps hyphenated words whole and drops (never cuts) runs longer than max_words."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.text import load_stopwords  # noqa: E402

spec = importlib.util.spec_from_file_location("rake_stage", ROOT / "scripts" / "04_extract_rake.py")
rake_stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rake_stage)

SETTINGS = {"min_words": 1, "max_words": 4}


def test_hyphenated_word_is_one_word():
    phrases, _ = rake_stage.rake_scores_for_document(
        ["We study the low-ionization emission region."], SETTINGS, load_stopwords("spacy_english"))
    assert "low-ionization emission region" in phrases
    assert "ionization emission region" not in phrases


def test_long_runs_are_dropped_not_cut():
    phrases, words = rake_stage.rake_scores_for_document(
        ["A STFT-based jamming mitigation system test failed."], SETTINGS, load_stopwords("spacy_english"))
    # 'stft-based jamming mitigation system test' has 5 words: dropped, no shorter piece kept
    assert not any("jamming" in phrase for phrase in phrases)
    assert "jamming" in words   # still counts for the word scores


def test_spacy_tokens_split_at_hyphen_are_joined():
    tokens = [("STFT", "NNP", 0, 4), ("-", "HYPH", 4, 5), ("based", "VBN", 5, 10), ("system", "NN", 11, 17)]
    assert rake_stage.merge_hyphenated(tokens) == [("STFT-based", "VBN", 0, 10), ("system", "NN", 11, 17)]
    spaced = [("a", "DT", 0, 1), ("-", "HYPH", 2, 3), ("b", "NN", 4, 5)]
    assert rake_stage.merge_hyphenated(spaced) == spaced
