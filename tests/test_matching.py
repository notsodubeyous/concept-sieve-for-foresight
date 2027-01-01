"""Tests for src/matching.py. Run with: pytest tests"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matching import build_phrase_index, find_mentions, section_of, sentence_index_of
from src.normalise import build_resources

CLEANUP_SETTINGS = {
    "abbreviation_case_min_share": 0.5,
    "singular_min_word_length": 3,
    "singular_keep_endings": ["ss", "us", "is", "ics"],
    "singular_exceptions": [],

    "abbreviation_full_form_min_share": 0.8,
    "abbreviation_min_defining_papers": 2,
    "singular_min_share": 0.05,
}
FORM_COUNTS = [
    ("satellite", 10), ("satellites", 5), ("constellation", 4), ("constellations", 3),
    ("debris", 5), ("removal", 5), ("active", 3), ("orbit", 5), ("low", 3), ("Earth", 4),
    ("microsatellite", 3), ("micro", 1), ("LEO", 5), ("ADR", 2), ("servicing", 2), ("on", 9),
]


def resources():
    return build_resources(FORM_COUNTS, [], CLEANUP_SETTINGS)


def mentions(text, phrases):
    index, max_tokens = build_phrase_index(phrases)
    return [(phrase, text[start:end]) for phrase, start, end, _ in find_mentions(text, index, max_tokens, resources())]


def test_finds_plural_and_case_variants():
    text = "Satellite constellations grow. A satellite constellation is planned."
    found = mentions(text, ["satellite constellation"])
    assert found == [("satellite constellation", "Satellite constellations"),
                     ("satellite constellation", "satellite constellation")]


def test_finds_hyphen_and_spacing_variants():
    text = "On-orbit servicing and on orbit servicing. Micro-satellites and microsatellites."
    found = mentions(text, ["on orbit servicing", "microsatellite"])
    assert [m for _, m in found] == ["On-orbit servicing", "on orbit servicing", "Micro-satellites", "microsatellites"]


def test_nested_phrases_are_both_found():
    found = mentions("Active debris removal works.", ["active debris removal", "debris removal"])
    assert sorted(phrase for phrase, _ in found) == ["active debris removal", "debris removal"]


def test_no_match_across_punctuation():
    assert mentions("We studied debris. Removal was hard.", ["debris removal"]) == []


def test_character_positions_point_to_the_text():
    text = "Risks in low Earth orbit rise."
    index, max_tokens = build_phrase_index(["low earth orbit"])
    (phrase, start, end, matched), = find_mentions(text, index, max_tokens, resources())
    assert (start, end, matched) == (9, 24, "low Earth orbit")


def test_short_form_defined_in_text_counts_as_full_form():
    text = "Active debris removal (ADR) is costly. ADR needs new policy."
    found = mentions(text, ["active debris removal"])
    assert [m for _, m in found] == ["Active debris removal", "ADR", "ADR"]


def test_short_form_not_defined_in_text_is_not_matched():
    assert mentions("ADR needs new policy.", ["active debris removal"]) == []


def test_sentence_index():
    starts = [0, 20, 45]
    assert sentence_index_of(0, starts) == 0
    assert sentence_index_of(25, starts) == 1
    assert sentence_index_of(50, starts) == 2


def test_no_match_across_comma():
    assert mentions("We studied debris, removal was hard.", ["debris removal"]) == []


def test_no_match_across_title_abstract_boundary():
    # the boundary holds even without punctuation between title and abstract
    text = "Orbital Debris Active debris removal is hard."
    abstract_start = text.index("Active")
    index, max_tokens = build_phrase_index(["debris active", "active debris removal", "debris"])
    found = find_mentions(text, index, max_tokens, resources(), abstract_start)
    phrases = sorted(phrase for phrase, _, _, _ in found)
    assert phrases == ["active debris removal", "debris", "debris"]


def test_section_of_mentions():
    text = "Space Debris. We remove debris."
    abstract_start = text.index("We")
    index, max_tokens = build_phrase_index(["debris"])
    sections = [section_of(start, abstract_start)
                for _, start, _, _ in find_mentions(text, index, max_tokens, resources(), abstract_start)]
    assert sections == ["title", "abstract"]


def test_no_match_across_removed_text():
    # stage 02 replaces removed LaTeX by spaces; two or more spaces are a boundary
    text = "magnetic          field and magnetic field"
    index, max_tokens = build_phrase_index(["magnetic field"])
    found = find_mentions(text, index, max_tokens, resources())
    assert [start for _, start, _, _ in found] == [text.rindex("magnetic")]


def test_phrase_shown_with_a_space_is_found_in_every_spelling():
    text = "A micro satellite, a microsatellite and a micro-satellite were launched."
    found = mentions(text, ["micro satellite"])
    assert [m for _, m in found] == ["micro satellite", "microsatellite", "micro-satellite"]


def test_two_methods_with_different_spacing_are_both_found():
    text = "Microsatellites are small."
    index, max_tokens = build_phrase_index(["micro satellite", "microsatellite"])
    found = sorted(phrase for phrase, _, _, _ in find_mentions(text, index, max_tokens, resources()))
    assert found == ["micro satellite", "microsatellite"]


def test_defined_short_form_needs_two_capitals_to_count():
    text = "The Titan Mare Explorer (TiME) was proposed. TiME would land; it takes time."
    found = [m for _, m in mentions(text, ["titan mare explorer"])]
    assert found == ["Titan Mare Explorer", "TiME", "TiME"]
