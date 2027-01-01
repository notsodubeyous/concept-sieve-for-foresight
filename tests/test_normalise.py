"""Tests for src/normalise.py. Run with: pytest tests"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.normalise import (BOUNDARY, match_key, build_resources, canonical_phrase, clean_phrase, find_abbreviations,
                           looks_like_abbreviation, normalised_copy, segmented_tokens, singularise, tokenize,
                           vectorizer_tokens, vocabulary_term)

CLEANUP_SETTINGS = {
    "abbreviation_case_min_share": 0.5,
    "singular_min_word_length": 3,
    "singular_keep_endings": ["ss", "us", "is", "ics"],
    "singular_exceptions": ["news", "series", "species"],

    "abbreviation_full_form_min_share": 0.8,
}

# word forms with their corpus counts, as stage 03 would count them
FORM_COUNTS = [
    ("satellite", 10), ("satellites", 8), ("constellation", 5), ("constellations", 4),
    ("debris", 6), ("removal", 6), ("active", 3), ("Active", 1),
    ("LEO", 7), ("leo", 1), ("orbit", 9), ("orbits", 2), ("low", 4), ("Earth", 6),
    ("microsatellite", 3), ("micro", 1), ("body", 2), ("bodies", 2),
    ("dynamics", 4), ("dynamic", 2), ("mass", 3), ("analysis", 2), ("CubeSat", 5), ("CubeSats", 2),
    ("ADR", 3), ("Mars", 3), ("MARS", 1),
]
DEFINITIONS = [("ADR", "active debris removal"), ("ADR", "active debris removal"), ("ADR", "Active Debris Removal")]


def resources():
    return build_resources(FORM_COUNTS, DEFINITIONS, CLEANUP_SETTINGS)


def test_tokenize_splits_hyphens_and_keeps_offsets():
    tokens = tokenize("on-orbit servicing")
    assert [t for t, _, _ in tokens] == ["on", "orbit", "servicing"]
    assert tokens[1][1:] == (3, 8)


def test_looks_like_abbreviation():
    assert looks_like_abbreviation("LEO")
    assert looks_like_abbreviation("CubeSat")
    assert not looks_like_abbreviation("Earth")


def test_lowercase_but_keep_abbreviations():
    r = resources()
    assert canonical_phrase("Active Debris Removal", r) == "active debris removal"
    assert canonical_phrase("LEO satellites", r) == "LEO satellite"
    assert canonical_phrase("CubeSats", r) == "CubeSat"
    assert canonical_phrase("Mars", r) == "mars"  # written as MARS only once, so not an abbreviation


def test_singular_plural():
    r = resources()
    assert singularise("satellites", r["vocabulary"], r["singular_settings"]) == "satellite"
    assert singularise("bodies", r["vocabulary"], r["singular_settings"]) == "body"
    assert singularise("dynamics", r["vocabulary"], r["singular_settings"]) == "dynamics"
    assert singularise("mass", r["vocabulary"], r["singular_settings"]) == "mass"
    assert singularise("analysis", r["vocabulary"], r["singular_settings"]) == "analysis"
    assert canonical_phrase("satellite constellations", r) == "satellite constellation"


def test_hyphen_and_spacing_variants():
    r = resources()
    assert canonical_phrase("low-Earth orbit", r) == canonical_phrase("low Earth orbit", r) == "low earth orbit"
    # a hyphen becomes a space and words are never joined; spacing variants share the matching key
    assert canonical_phrase("micro satellite", r) == "micro satellite"
    assert canonical_phrase("micro-satellites", r) == "micro satellite"
    assert canonical_phrase("low-ionization", r) == "low ionization"
    keys = {match_key(canonical_phrase(p, r).split()) for p in ["micro satellite", "micro-satellite", "microsatellite"]}
    assert keys == {"microsatellite"}


def test_schwartz_hearst_long_form_then_short_form():
    text = "We review active debris removal (ADR) concepts. ADR missions are costly."
    assert find_abbreviations(text) == [("ADR", "active debris removal")]


def test_schwartz_hearst_short_form_then_long_form():
    text = "Missions in LEO (low Earth orbit) face congestion."
    assert find_abbreviations(text) == [("LEO", "low Earth orbit")]


def test_schwartz_hearst_rejects_unrelated_parenthesis():
    assert find_abbreviations("The mission (2019) failed.") == []
    assert find_abbreviations("We use a new method (XYZ) here.") == []


def test_abbreviation_replaced_by_full_form():
    r = resources()
    assert clean_phrase("ADR", r) == "active debris removal"
    assert clean_phrase("active debris removal", r) == "active debris removal"


def test_ambiguous_abbreviation_kept():
    definitions = [("SAR", "synthetic aperture radar"), ("SAR", "search and rescue")]
    r = build_resources(FORM_COUNTS + [("SAR", 4)], definitions, CLEANUP_SETTINGS)
    assert clean_phrase("SAR", r) == "SAR"


def test_segments_break_at_punctuation_but_not_inside_words():
    segments = [segment for _, _, _, segment in segmented_tokens("On-orbit U.S. debris, removal.")]
    # 'On-orbit U.S' | 'debris' | 'removal'
    assert segments == [0, 0, 0, 0, 1, 2]


def test_vectorizer_tokens_mark_boundaries():
    assert vectorizer_tokens("Space debris. Removal costs") == ["space", "debris", BOUNDARY, "removal", "costs"]


def test_vocabulary_term():
    assert vocabulary_term("low-Earth orbit") == "low earth orbit"
    assert vocabulary_term("debris, removal") is None


def test_normalised_copy_maps_back_to_original_positions():
    text = "LEO satellites, on-orbit"
    copy = normalised_copy(text, resources())
    assert [normalised for normalised, *_ in copy] == ["LEO", "satellite", "on", "orbit"]
    for normalised, original, start, end, _ in copy:
        assert text[start:end] == original


def test_long_form_starts_after_slash_or_bracket():
    text = ("using the Stratospheric Observatory for Infrared Astronomy (SOFIA)/High-resolution "
            "Airborne Wideband Camera+ (HAWC+) and")
    assert ("HAWC+", "High-resolution Airborne Wideband Camera+") in find_abbreviations(text)


def test_short_form_rules():
    assert find_abbreviations("the axis of symmetry (asymmetry) is") == []           # no capital letter
    assert find_abbreviations("low Earth orbit (LEO sat) is") == []                  # two tokens
    assert find_abbreviations("a very long name here (ABCDEFGHIJK) is") == []        # 11 characters
    assert find_abbreviations("coronal mass ejections (CMEs) are") == [("CMEs", "coronal mass ejections")]
