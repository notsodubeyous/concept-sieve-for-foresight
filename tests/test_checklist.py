"""Stage 05: the checklist holds phrases that are rare early and common late. Run with: pytest tests"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.checklist import document_phrases, documents_with, find_fragments, frequent_phrases, general_wording  # noqa: E402
from src.config import load_config, read_list_file  # noqa: E402
from src.normalise import build_resources, segmented_tokens  # noqa: E402

spec = importlib.util.spec_from_file_location("checklist_stage", ROOT / "scripts" / "05_checklist.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
CONFIG = load_config()
STOPWORDS = {"the", "of", "is", "for", "and", "a", "in"}


def resources_for(texts, definitions=()):
    counts = {}
    for text in texts:
        for token, _, _, _ in segmented_tokens(text):
            counts[token] = counts.get(token, 0) + 1
    return build_resources(counts.items(), definitions, CONFIG["cleanup"])


def phrases(text, resources, abstract_start=None):
    return set(document_phrases(text, abstract_start, resources, STOPWORDS, 2, 4).values())


def test_phrases_have_no_stopword_or_punctuation_inside():
    text = "Active debris removal is hard. Removal of space debris, launch costs"
    assert phrases(text, resources_for([text])) == {
        "active debris", "debris removal", "active debris removal", "space debris", "launch costs"}


def test_phrases_do_not_cross_title_and_abstract():
    text = "Lunar dust Shield design"
    assert "dust shield" not in phrases(text, resources_for([text]), abstract_start=11)


def test_frequent_phrases_count_documents_not_mentions():
    texts = ["Space debris and space debris", "space-debris", "solar wind"]
    resources = resources_for(texts)
    documents = [(text, None) for text in texts]
    found = frequent_phrases(lambda: iter(documents), 2,
                             lambda text, start: document_phrases(text, start, resources, STOPWORDS, 2, 4))
    assert set(found.values()) == {"space debris"}


def test_counts_match_mention_finding_with_abbreviations():
    texts = ["Active debris removal (ADR) is new", "Active debris removal (ADR) and ADR", "ADR missions"]
    definitions = [(0, "ADR", "Active debris removal"), (1, "ADR", "Active debris removal")]
    counts = documents_with(["active debris removal"], [(text, None) for text in texts],
                            resources_for(texts, definitions))
    assert counts["active debris removal"] == 3


def test_fragments_are_found_only_when_mostly_inside_the_longer_phrase():
    late = {"active debris removal": {1, 2, 3, 4}, "active debris": {1, 2, 3, 4, 5}, "debris removal": set(range(20))}
    assert find_fragments(late, 0.8) == {"active debris": "active debris removal"}


def test_general_wording_with_the_real_lists():
    general = set(read_list_file(ROOT / CONFIG["checklist"]["general_words_file"]))
    edge = set(read_list_file(ROOT / CONFIG["checklist"]["edge_words_file"]))
    for phrase in ("recent year", "significant increase", "results show", "using machine learning", "machine learning based"):
        assert general_wording(phrase, general, edge), phrase
    for phrase in ("machine learning", "active debris removal", "mega constellation", "space situational awareness",
                   "time domain", "deep field", "gravitational wave event", "digital twin", "ground state",
                   "large scale structure", "decision making"):
        assert general_wording(phrase, general, edge) is None, phrase


def test_drop_reasons():
    table = pd.DataFrame({"phrase": ["active debris", "active debris removal", "recent year"]})
    late = {"active debris": {1, 2}, "active debris removal": {1, 2}, "recent year": {1, 2, 3}}
    reasons = stage.drop_reasons(table, late, CONFIG["checklist"], CONFIG["cleanup"]["phrase_filter"],
                                 {"recent", "year"}, set())
    assert reasons == ["part of: active debris removal", None, "general words"]


def test_windows_have_their_own_file_names_and_years():
    early, late = load_config(window="early"), load_config(window="late")
    assert early["years"] == {"start": 2010, "end": 2015} and late["years"] == {"start": 2020, "end": 2025}
    assert stage.data_file(early, "interim", "works") != stage.data_file(late, "interim", "works")


def test_every_checklist_phrase_length_is_possible_for_all_methods():
    longest = CONFIG["checklist"]["max_words"]
    assert CONFIG["rake"]["max_words"] >= longest
    assert CONFIG["bertopic"]["vectorizer"]["ngram_range"][1] >= longest
