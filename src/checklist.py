"""The checklist for the evaluation: phrases that are rare in the early window and
common in the late one. Built by plain counting, without any extraction method.

A phrase here is a run of min_words to max_words words with no stopword and no
punctuation inside; a single word must also be rare in everyday English. Words are
normalised with the same rules as every method's candidates (src/normalise.py), and
abstracts are counted with the same mention finding as stage 09 (src/matching.py), so
a phrase and a method's candidate are the same thing when their match keys are equal.
"""

from collections import Counter, defaultdict

import numpy as np

from src.matching import build_phrase_index, find_mentions
from src.normalise import match_key, normalised_copy

HASH_SLOTS = 2 ** 26


def document_phrases(text, abstract_start, resources, stopwords, min_words, max_words):
    """The distinct phrases of one document as {match key: phrase}."""
    copy = normalised_copy(text, resources, break_at=abstract_start)
    full_forms = resources["abbreviation_full_forms"]
    phrases = {}
    for first in range(len(copy)):
        words = []
        for last in range(first, min(first + max_words, len(copy))):
            word, original, _, _, segment = copy[last]
            if segment != copy[first][4] or original.lower() in stopwords:
                break
            words.append(word)
            if len(words) >= min_words:
                phrases.setdefault(match_key(words), " ".join(words))
        full_form = full_forms.get(copy[first][0])   # an abbreviation counts as its full form
        if full_form and min_words <= len(full_form.split()) <= max_words:
            phrases.setdefault(match_key(full_form.split()), full_form)
    return phrases


def frequent_phrases(read_documents, min_documents, phrases_of):
    """Phrases found in at least min_documents documents.

    read_documents() must give a new iterator of (text, abstract_start) each time: the
    documents are read twice. The first pass counts hash slots in a fixed amount of
    memory (a slot's count is never below the count of a phrase in it), the second
    counts only phrases whose slot is large enough, so the result is exact.
    Returns {match key: most common written form}.
    """
    slots = np.zeros(HASH_SLOTS, dtype=np.uint32)
    for text, abstract_start in read_documents():
        hashes = {hash(key) % HASH_SLOTS for key in phrases_of(text, abstract_start)}
        slots[list(hashes)] += 1
    possible = slots >= min_documents
    del slots

    counts, forms = Counter(), defaultdict(Counter)
    for text, abstract_start in read_documents():
        for key, phrase in phrases_of(text, abstract_start).items():
            if possible[hash(key) % HASH_SLOTS]:
                counts[key] += 1
                forms[key][phrase] += 1
    return {key: min(forms[key].items(), key=lambda item: (-item[1], item[0]))[0]
            for key, count in counts.items() if count >= min_documents}


def documents_with(phrases, documents, resources, keep_ids=False):
    """How many documents mention each phrase, counted as in stages 09 and 10.

    documents: iterable of (text, abstract_start). Returns {phrase: number of documents},
    or {phrase: set of document positions} when keep_ids is true.
    """
    index, max_tokens = build_phrase_index(phrases)
    found = defaultdict(set) if keep_ids else Counter()
    for position, (text, abstract_start) in enumerate(documents):
        mentioned = {mention[0] for mention in find_mentions(text, index, max_tokens, resources, abstract_start)}
        for phrase in mentioned:
            if keep_ids:
                found[phrase].add(position)
            else:
                found[phrase] += 1
    return found


def general_wording(phrase, general_words, edge_words, end_only_words=()):
    """Why a phrase counts as general academic wording ('general words' or 'edge word'), or None.

    end_only_words are edge words only at the end of a phrase: with 's', 'planet s' is
    dropped and 's band' is kept.
    """
    words = phrase.lower().split()
    if all(word in general_words or word in edge_words or word.isdigit() for word in words):
        return "general words"
    if words[0] in edge_words or words[-1] in edge_words or words[-1] in end_only_words:
        return "edge word"
    return None


def common_single_word(phrase, max_zipf):
    """True when a one-word phrase is a common English word: its Zipf frequency in the
    wordfreq package, looked up in lower case ('exoplanet', 'jwst'), is at least max_zipf.
    Used for the checklist only, never for a method's list."""
    from wordfreq import zipf_frequency
    words = phrase.split()
    return len(words) == 1 and zipf_frequency(words[0].lower(), "en") >= max_zipf


def find_fragments(late_documents, min_share):
    """Phrases that are mostly a piece of a longer phrase in the same set.

    late_documents: {phrase: set of late document positions}. 'active debris' is a
    fragment of 'active debris removal' when at least min_share of the documents with the
    short phrase also have the long one. Returns {fragment: longer phrase}.
    """
    fragments = {}
    for long_phrase in sorted(late_documents, key=lambda phrase: (-len(phrase.split()), phrase)):
        words = long_phrase.split()
        for size in range(1, len(words)):
            for start in range(len(words) - size + 1):
                short = " ".join(words[start:start + size])
                if short in late_documents and short not in fragments:
                    documents = late_documents[short]
                    if len(documents & late_documents[long_phrase]) >= min_share * len(documents):
                        fragments[short] = long_phrase
    return fragments
