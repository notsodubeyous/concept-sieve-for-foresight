"""Candidates and the searchable text use the same normalisation: every candidate,
cleaned as in stage 08, must be found in the text it came from, normalised as in
stage 09. Run with: pytest tests"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matching import build_phrase_index, find_mentions
from src.normalise import build_resources, clean_phrase, find_abbreviations, segmented_tokens
from src.text import light_form

CLEANUP_SETTINGS = {
    "abbreviation_case_min_share": 0.5, "singular_min_word_length": 3,
    "singular_keep_endings": ["ss", "us", "is", "ics"], "singular_exceptions": [],
    "abbreviation_full_form_min_share": 0.8,
}
TEXTS = [
    "Halo CMEs were recorded. A CME hit the Earth. Daily GAL DCBs and satellite DCBs are estimated.",
    "The High-resolution Airborne Wideband Camera+ (HAWC+) observed the quasar.",
    "HAWC observations of the quasar host galaxy.",
    "Active debris removal (ADR) and on-orbit servicing of CubeSats in low-Earth orbit.",
    "ADR missions use micro satellites; microsatellites and Microsatellites are common.",
]


def resources():
    counts = {}
    for text in TEXTS:
        for token, _, _, _ in segmented_tokens(text):
            counts[token] = counts.get(token, 0) + 1
    definitions = [pair for text in TEXTS for pair in find_abbreviations(text)]
    return build_resources(counts.items(), definitions, CLEANUP_SETTINGS)


def raw_candidates(text, max_words=3):
    """Every contiguous run of 1 to max_words tokens, written as the methods write them:
    as in the text (noun phrases) and lowercased with hyphens as spaces (E1, E2, B1)."""
    tokens = segmented_tokens(text)
    for first in range(len(tokens)):
        for last in range(first, min(first + max_words, len(tokens))):
            if tokens[last][3] != tokens[first][3]:
                break
            span = text[tokens[first][1]:tokens[last][2]]
            yield span
            yield light_form(span)


def test_every_candidate_is_found_in_its_own_text():
    res = resources()
    for text in TEXTS:
        candidates = {raw: clean_phrase(raw, res) for raw in raw_candidates(text)}
        index, max_tokens = build_phrase_index(set(candidates.values()))
        found = {phrase for phrase, _, _, _ in find_mentions(text, index, max_tokens, res)}
        missing = {raw: phrase for raw, phrase in candidates.items() if phrase not in found}
        assert not missing, f"not found in its own text: {missing}"


def test_abbreviation_case_does_not_matter():
    res = resources()
    assert clean_phrase("cmes", res) == clean_phrase("CMEs", res) == clean_phrase("CME", res)
    assert clean_phrase("dcbs", res) == clean_phrase("DCBs", res)
    assert clean_phrase("hawc", res) == "high resolution airborne wideband camera"
