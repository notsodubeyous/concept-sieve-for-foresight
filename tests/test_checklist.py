"""Stage 05: the checklist holds noun phrases that are rare early and common late. Run with: pytest tests"""

import importlib.util
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.checklist import (documents_with, find_fragments, frequent_phrases, load_or_build_tags,  # noqa: E402
                           noun_phrases, word_tags)
from src.config import load_config  # noqa: E402
from src.normalise import build_resources, segmented_tokens  # noqa: E402
from src.text import load_stopwords  # noqa: E402

spec = importlib.util.spec_from_file_location("checklist_stage", ROOT / "scripts" / "05_checklist.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
CONFIG = load_config()
SETTINGS = CONFIG["checklist"]
STOPWORDS = load_stopwords(SETTINGS["stopwords"])
NLP = stage.load_tagger(CONFIG["nlp"], SETTINGS)
LOGGER = logging.getLogger("test")


def load_stage(name, file_name):
    stage_spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file_name)
    module = importlib.util.module_from_spec(stage_spec)
    stage_spec.loader.exec_module(module)
    return module


def reasons_for(phrases):
    """Step 4 reasons with the real settings; every phrase has its own late abstracts, so
    none is a piece of another."""
    table = pd.DataFrame({"phrase": phrases})
    late = {phrase: {position} for position, phrase in enumerate(phrases)}
    return dict(zip(phrases, stage.drop_reasons(table, late, SETTINGS, CONFIG["cleanup"]["phrase_filter"])))


def resources_for(texts, definitions=()):
    counts = {}
    for text in texts:
        for token, _, _, _ in segmented_tokens(text):
            counts[token] = counts.get(token, 0) + 1
    return build_resources(counts.items(), definitions, CONFIG["cleanup"])


def tags_for(text):
    return word_tags(text, NLP(text))


def phrases(text, resources=None, abstract_start=None):
    resources = resources or resources_for([text])
    return set(noun_phrases(text, abstract_start, tags_for(text), resources, STOPWORDS, SETTINGS).values())


def test_every_part_of_a_noun_phrase_is_collected():
    found = phrases("Active debris removal is hard.")
    assert {"active debris removal", "debris removal", "debris", "removal"} <= found
    assert found - {"active debris removal", "debris removal", "debris", "removal"} == {"active debris"}   # also fits
    assert "active" not in found and "hard" not in found      # an adjective alone does not end in a noun


def test_participles_and_verbs_end_no_phrase():
    found = phrases("A satellite based system. Observations suggest a new orbit")
    assert "satellite based" not in found and "observations suggest" not in found and "observation suggest" not in found
    assert "satellite" in found and "new orbit" in found


def test_hyphenated_words_are_matched_by_position():
    text = "On-orbit servicing in low-Earth orbit"
    assert len(tags_for(text)) == len(segmented_tokens(text))
    found = phrases(text)
    assert {"orbit servicing", "low earth orbit"} <= found


def test_phrases_do_not_cross_punctuation_or_title_and_abstract():
    text = "Lunar dust Shield design. Removal of space debris, launch costs"
    found = phrases(text, abstract_start=11)
    assert "dust shield" not in found and "lunar dust" in found
    assert "debris launch" not in found and "design removal" not in found
    assert {"space debris", "launch cost"} & found


def test_tags_that_do_not_fit_the_text_are_refused():
    text = "Active debris removal"
    try:
        noun_phrases(text, None, ["JJ"], resources_for([text]), STOPWORDS, SETTINGS)
    except ValueError:
        return
    raise AssertionError("a wrong number of tags must raise an error")


def test_frequent_phrases_count_documents_not_mentions():
    texts = ["Space debris and space debris", "space-debris", "solar wind"]
    resources = resources_for(texts)
    documents = [(text, None, tags_for(text)) for text in texts]
    found = frequent_phrases(lambda: iter(documents), 2,
                             lambda text, start, tags: noun_phrases(text, start, tags, resources, STOPWORDS, SETTINGS))
    assert set(found.values()) == {"space debris", "debris", "space"}


class FakeTagger:
    """Stands in for spaCy in the saved-tag test: counts how often it tags."""

    def __init__(self, version="1.0"):
        self.meta, self.calls = {"version": version}, 0

    def pipe(self, texts, batch_size):
        for text in texts:
            self.calls += 1
            yield NLP(text)


def test_saved_tags_are_reused_and_rebuilt_when_texts_or_model_change(tmp_path):
    works = pd.DataFrame({"doc_id": ["W1", "W2"], "text": ["ACTIVE DEBRIS. Removal of debris", "Solar wind"],
                          "title_recased": ["active debris", None]})
    path = tmp_path / "checklist_tags_late.parquet"
    tagger = FakeTagger()
    assert load_or_build_tags(lambda: iter([works]), path, tagger, "model", 32, False, LOGGER)
    assert tagger.calls == 2
    saved = pd.read_parquet(path)
    assert saved["doc_id"].tolist() == ["W1", "W2"]
    assert saved["tags"][0].split(" ") == word_tags(works["text"][0], NLP("active debris" + works["text"][0][13:]))
    assert not load_or_build_tags(lambda: iter([works]), path, tagger, "model", 32, False, LOGGER)   # reused
    assert tagger.calls == 2
    changed_title = works.assign(title_recased=["Active debris", None])                          # recasing changed
    assert load_or_build_tags(lambda: iter([changed_title]), path, tagger, "model", 32, False, LOGGER)
    assert load_or_build_tags(lambda: iter([changed_title]), path, FakeTagger("2.0"), "model", 32, False, LOGGER)
    assert load_or_build_tags(lambda: iter([changed_title]), path, tagger, "other_model", 32, False, LOGGER)
    assert json.loads(path.with_suffix(".json").read_text())["spacy_model"] == "other_model"
    assert load_or_build_tags(lambda: iter([changed_title]), path, tagger, "other_model", 32, True, LOGGER)  # force


def test_tagged_reader_gives_text_and_tags(tmp_path):
    works = pd.DataFrame({"doc_id": ["W1"], "text": ["Solar wind"], "abstract_start": [10], "title_recased": [None]})
    works_path, tags_path = tmp_path / "works.parquet", tmp_path / "tags.parquet"
    works.to_parquet(works_path)
    load_or_build_tags(lambda: iter([works]), tags_path, FakeTagger(), "model", 32, False, LOGGER)
    assert list(stage.tagged_reader(works_path, tags_path, 10)()) == [("Solar wind", 10, tags_for("Solar wind"))]


def test_counts_match_mention_finding_with_abbreviations():
    texts = ["Active debris removal (ADR) is new", "Active debris removal (ADR) and ADR", "ADR missions"]
    definitions = [(0, "ADR", "Active debris removal"), (1, "ADR", "Active debris removal")]
    counts = documents_with(["active debris removal"], [(text, None) for text in texts],
                            resources_for(texts, definitions))
    assert counts["active debris removal"] == 3


def test_fragments_are_found_only_when_mostly_inside_the_longer_phrase():
    late = {"active debris removal": {1, 2, 3, 4}, "active debris": {1, 2, 3, 4, 5}, "debris removal": set(range(20))}
    assert find_fragments(late, 0.8) == {"active debris": "active debris removal"}


def test_drop_reasons():
    table = pd.DataFrame({"phrase": ["active debris", "active debris removal", "notably"]})
    late = {"active debris": {1, 2}, "active debris removal": {1, 2}, "notably": {1, 2, 3}}
    reasons = stage.drop_reasons(table, late, SETTINGS, CONFIG["cleanup"]["phrase_filter"])
    assert reasons == ["part of: active debris removal", None, "common English word"]


def test_windows_have_their_own_file_names_and_years():
    early, late = load_config(window="early"), load_config(window="late")
    assert early["years"] == {"start": 2010, "end": 2015} and late["years"] == {"start": 2020, "end": 2025}
    assert stage.data_file(early, "interim", "works") != stage.data_file(late, "interim", "works")


def test_every_checklist_phrase_length_is_possible_for_all_methods():
    longest = CONFIG["checklist"]["max_words"]
    assert CONFIG["rake"]["max_words"] >= longest
    assert CONFIG["bertopic"]["vectorizer"]["ngram_range"][1] >= longest


def test_content_words_are_not_stopwords():
    found = phrases("The solar system and a thin film. CO emission during re-entry")
    assert {"solar system", "thin film", "CO emission"} <= found
    assert not any(phrase.split()[0] in {"the", "and", "during"} for phrase in found)
    reasons = reasons_for(["solar system", "thin film", "CO emission", "re entry"])
    assert reasons == dict.fromkeys(reasons)


def test_single_words_must_be_rare_in_everyday_english():
    reasons = reasons_for(["exomoon", "nanosatellite", "notably", "creating"])
    assert reasons == {"exomoon": None, "nanosatellite": None,
                       "notably": "common English word", "creating": "common English word"}


def test_single_word_that_is_a_piece_of_a_longer_phrase_is_dropped():
    table = pd.DataFrame({"phrase": ["exomoon", "exomoon candidate"]})
    late = {"exomoon": {1, 2, 3, 4, 5}, "exomoon candidate": {1, 2, 3, 4, 5}}
    reasons = stage.drop_reasons(table, late, SETTINGS, CONFIG["cleanup"]["phrase_filter"])
    assert reasons == ["part of: exomoon candidate", None]


def test_rake_bertopic_and_checklist_share_stopwords_txt():
    assert CONFIG["rake"]["stopwords"] == CONFIG["bertopic"]["vectorizer"]["stop_words"] \
        == CONFIG["checklist"]["stopwords"] == "stopwords.txt"
    assert "the" in STOPWORDS and "using" in STOPWORDS
    for word in ("system", "thin", "de", "re", "co", "un", "ca"):
        assert word not in STOPWORDS, word
    for word in ("well", "one", "three", "first"):
        assert word in STOPWORDS, word

    rake = load_stage("rake_stage", "04_extract_rake.py")
    scores, _ = rake.rake_scores_for_document(["The solar system and the thin film"], CONFIG["rake"],
                                              load_stopwords(CONFIG["rake"]["stopwords"]))
    assert {"solar system", "thin film"} <= {phrase.lower() for phrase in scores}

    bertopic = load_stage("bertopic_stage_for_checklist", "07_bertopic.py")
    vectorizer = bertopic.make_vectorizer(CONFIG["bertopic"]).fit(["The solar system and the thin film"])
    vocabulary = set(vectorizer.get_feature_names_out())
    assert {"solar system", "thin film"} <= vocabulary and not any("the" in term.split() for term in vocabulary)
