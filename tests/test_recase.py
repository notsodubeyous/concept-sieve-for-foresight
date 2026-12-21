"""Tests for src/recase.py. Run with: pytest tests"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.recase import (ALL_CAPS, OTHER, TITLE_CASE, build_spellings, recase_title, spelling_lookup, tagging_text,
                        title_style)
from src.text import load_stopwords

SETTINGS = {"min_words": 2, "title_case_min_share": 0.8, "stopwords": "sklearn_english"}
STOPWORDS = load_stopwords("sklearn_english")
ABSTRACTS = ["Solar flares were detected in ionospheric data from GPS and LEO satellites.",
             "Deep learning helps. The Sun and Mars were studied with deep learning."]
TITLES = ["SAR imaging of Mars", "DETECTION OF SOLAR FLARES", "A Survey of SAR Missions"]


def lookup():
    return spelling_lookup(build_spellings(ABSTRACTS, TITLES, STOPWORDS, SETTINGS))


def test_title_style():
    assert title_style("DETECTION OF SOLAR FLARES USING GPS", STOPWORDS, SETTINGS) == ALL_CAPS
    assert title_style("Detection of Solar Flares Using Deep Learning", STOPWORDS, SETTINGS) == TITLE_CASE
    assert title_style("Detection of solar flares using deep learning", STOPWORDS, SETTINGS) == OTHER
    assert title_style("Mars", STOPWORDS, SETTINGS) == OTHER


def test_most_common_spelling_in_abstracts():
    spelling, _ = lookup()
    assert spelling["deep"] == "deep" and spelling["sun"] == "Sun" and spelling["leo"] == "LEO"


def test_all_caps_title():
    spelling, capitals = lookup()
    title = "DETECTION OF SOLAR FLARES USING SAR AND GPS NEAR ARAM CHAOS"
    recased, changed = recase_title(title, ALL_CAPS, spelling, capitals)
    # in abstracts: solar, flares, GPS; capitals in another title: SAR; others lowercased
    assert recased == "detection of solar flares using SAR and GPS near aram chaos"
    assert len(recased) == len(title) and changed == 9


def test_title_case_title():
    spelling, capitals = lookup()
    title = "Velocity Fluctuations Near the Sun Seen by CubeSat Missions"
    recased, _ = recase_title(title, TITLE_CASE, spelling, capitals)
    # first word kept, Sun from abstracts, CubeSat kept (two capitals), the rest lowercased
    assert recased == "Velocity fluctuations near the Sun seen by CubeSat missions"


def test_other_titles_unchanged():
    spelling, capitals = lookup()
    assert recase_title("Solar flares on Mars", OTHER, spelling, capitals) == ("Solar flares on Mars", 0)


def test_tagging_text_keeps_positions():
    text = "SOLAR FLARES. We study flares."
    spacy_text = tagging_text(text, "solar flares")
    assert spacy_text == "solar flares. We study flares." and len(spacy_text) == len(text)
    assert tagging_text(text, None) == text and tagging_text(text, float("nan")) == text
