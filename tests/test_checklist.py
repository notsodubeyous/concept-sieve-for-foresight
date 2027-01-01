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
from src.text import load_stopwords  # noqa: E402

spec = importlib.util.spec_from_file_location("checklist_stage", ROOT / "scripts" / "05_checklist.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
CONFIG = load_config()
STOPWORDS = {"the", "of", "is", "for", "and", "a", "in"}
SHARED_STOPWORDS = load_stopwords(CONFIG["checklist"]["stopwords"])
GENERAL = set(read_list_file(ROOT / CONFIG["checklist"]["general_words_file"]))
EDGE = set(read_list_file(ROOT / CONFIG["checklist"]["edge_words_file"]))


def load_stage(name, file_name):
    stage_spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file_name)
    module = importlib.util.module_from_spec(stage_spec)
    stage_spec.loader.exec_module(module)
    return module


def reasons_for(phrases):
    """Step 4 reasons with the real settings and word lists; every phrase has its own late
    abstracts, so none is a piece of another."""
    table = pd.DataFrame({"phrase": phrases})
    late = {phrase: {position} for position, phrase in enumerate(phrases)}
    reasons = stage.drop_reasons(table, late, CONFIG["checklist"], CONFIG["cleanup"]["phrase_filter"], GENERAL, EDGE)
    return dict(zip(phrases, reasons))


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
    general, edge = GENERAL, EDGE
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


def test_content_words_are_not_stopwords():
    text = "The solar system and a thin film. CO emission during re-entry"
    found = set(document_phrases(text, None, resources_for([text]), SHARED_STOPWORDS, 1, 4).values())
    assert {"solar system", "thin film", "CO emission", "re entry"} <= found
    assert not any(phrase.split()[0] in {"the", "and", "during"} for phrase in found)
    reasons = reasons_for(["solar system", "thin film", "CO emission", "re entry"])
    assert reasons == dict.fromkeys(reasons)


def test_edge_words():
    reasons = reasons_for(["s band", "land use", "remaining useful life", "planet s"])
    assert reasons == {"s band": None, "land use": None, "remaining useful life": None, "planet s": "edge word"}


def test_single_words_must_be_rare_in_everyday_english():
    reasons = reasons_for(["exomoon", "nanosatellite", "notably", "creating"])
    assert reasons == {"exomoon": None, "nanosatellite": None,
                       "notably": "common English word", "creating": "common English word"}


def test_single_word_that_is_a_piece_of_a_longer_phrase_is_dropped():
    table = pd.DataFrame({"phrase": ["exomoon", "exomoon candidate"]})
    late = {"exomoon": {1, 2, 3, 4, 5}, "exomoon candidate": {1, 2, 3, 4, 5}}
    reasons = stage.drop_reasons(table, late, CONFIG["checklist"], CONFIG["cleanup"]["phrase_filter"], GENERAL, EDGE)
    assert reasons == ["part of: exomoon candidate", None]


def test_rake_bertopic_and_checklist_share_stopwords_txt():
    assert CONFIG["rake"]["stopwords"] == CONFIG["bertopic"]["vectorizer"]["stop_words"] \
        == CONFIG["checklist"]["stopwords"] == "stopwords.txt"
    assert "the" in SHARED_STOPWORDS and "using" in SHARED_STOPWORDS
    for word in ("system", "thin", "de", "re", "co", "un", "ca"):
        assert word not in SHARED_STOPWORDS, word
    for word in ("well", "one", "three", "first"):
        assert word in SHARED_STOPWORDS, word

    rake = load_stage("rake_stage", "04_extract_rake.py")
    scores, _ = rake.rake_scores_for_document(["The solar system and the thin film"], CONFIG["rake"],
                                              load_stopwords(CONFIG["rake"]["stopwords"]))
    assert {"solar system", "thin film"} <= {phrase.lower() for phrase in scores}

    bertopic = load_stage("bertopic_stage_for_checklist", "07_bertopic.py")
    vectorizer = bertopic.make_vectorizer(CONFIG["bertopic"]).fit(["The solar system and the thin film"])
    vocabulary = set(vectorizer.get_feature_names_out())
    assert {"solar system", "thin film"} <= vocabulary and not any("the" in term.split() for term in vocabulary)
