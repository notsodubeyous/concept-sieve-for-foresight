"""B1 (RAKE) keeps hyphenated words whole and drops (never cuts) runs longer than max_words."""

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


def test_b1_has_no_grammar_pattern_phrases():
    """Every B1 phrase is a whole RAKE word run: no phrase is a shorter piece cut out of a
    longer run, as the old grammar patterns produced ('mass loss rate' inside a 5-word run)."""
    sentence = "Large stellar mass loss rate measurements disagree. Small cubesat missions are popular."
    phrases, _ = rake_stage.rake_scores_for_document([sentence], SETTINGS, load_stopwords("spacy_english"))
    # "large stellar mass loss rate measurements disagree" is one 7-word run: dropped whole
    assert set(phrases) == {"small cubesat missions", "popular"}
    assert not hasattr(rake_stage, "grammar_candidates") and not hasattr(rake_stage, "combine")
