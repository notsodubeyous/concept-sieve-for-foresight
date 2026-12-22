"""Tests for the shared noun phrases (src/text.py). Needs the spaCy model in config.
Run with: pytest tests"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src.config import load_config
from src.text import noun_phrase_regex, noun_phrases_in_sentence

spacy = pytest.importorskip("spacy")


@pytest.fixture(scope="module")
def find():
    config = load_config()
    settings = config["nlp"]["noun_phrases"]
    nlp = spacy.load(config["nlp"]["spacy_model"])
    pattern = noun_phrase_regex(settings)

    def phrases(text):
        return [phrase for sentence in nlp(text).sents
                for phrase, _, _ in noun_phrases_in_sentence(sentence, settings, pattern)]
    return phrases


def test_participles_modify_a_noun(find):
    assert find("A tethered satellite was used for distributed sensing.") == ["tethered satellite",
                                                                             "distributed sensing"]


def test_number_before_a_noun(find):
    assert "3D printing" in find("3D printing of lunar regolith is studied.")


def test_number_is_never_the_head_word(find):
    assert find("The launch was in 2019.") == ["launch"]


def test_plain_counts_do_not_modify_a_noun(find):
    found = find("We launched 12 CubeSats and two rovers in 2020.")
    assert "12 CubeSats" not in found and "two rovers" not in found
    assert "CubeSats" in found and "rovers" in found


def test_number_with_digit_and_letter_modifies_a_noun():
    from src.text import has_digit_and_letter
    assert has_digit_and_letter("3D") and has_digit_and_letter("5G") and has_digit_and_letter("3U")
    assert not has_digit_and_letter("12") and not has_digit_and_letter("two") and not has_digit_and_letter("2020")


def test_number_split_by_spacy_is_kept_whole(find):
    # spaCy splits '5G' into '5' and 'G'; the phrase must still start at '5'
    assert "5G networks" in find("5G networks use 3U CubeSats.")


def test_participle_needs_amod(find):
    found = find("We used the measured values and the data obtained by the orbiting telescope.")
    assert "measured values" in found and "orbiting telescope" in found
    assert not any(phrase.startswith("data obtained") or phrase.startswith("obtained") for phrase in found)


def test_no_noun_phrase_across_removed_text(find):
    found = find("The magnetic                field is strong.")
    assert "magnetic field" not in " ".join(found)
