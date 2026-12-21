"""Finding every mention of a set of cleaned phrases in a text.

Mention finding searches a normalised copy of each text (src/normalise.py,
normalised_copy): the text is split into tokens and every token is normalised
with the same rules as the candidates. Each normalised token keeps the
character positions of the original token, so every match maps back to the
original text.

A run of tokens is a mention of a phrase when
- the tokens are contiguous in the text (no punctuation boundary between them), and
- the normalised tokens written without spaces equal the phrase's match key.
This finds singular/plural, case, hyphen and spacing variants with one lookup.
A mention never spans the boundary between title and abstract (abstract_start).

A short form defined in the same text ('active debris removal (ADR)') also
counts as a mention of its full form within that text, when the full form is a
candidate.
"""

from bisect import bisect_right

from src.normalise import canonical_phrase, find_abbreviations, match_key, normalised_copy


def build_phrase_index(phrases):
    """Map each phrase's match key to the phrase. Returns (index, longest phrase in tokens)."""
    index = {}
    max_tokens = 1
    for phrase in phrases:
        tokens = phrase.split()
        if not tokens:
            continue
        index[match_key(tokens)] = phrase
        # a joined word ('microsatellite') can appear in text as two tokens, so allow one extra
        max_tokens = max(max_tokens, len(tokens) + 1)
    return index, max_tokens


def section_of(start_char, abstract_start):
    """'title' when a mention starts before the abstract, otherwise 'abstract'."""
    return "title" if start_char < abstract_start else "abstract"


def sentence_index_of(position, sentence_starts):
    """Index of the sentence containing a character position. sentence_starts must be sorted."""
    return max(bisect_right(sentence_starts, position) - 1, 0)


def find_mentions(text, phrase_index, max_tokens, resources, abstract_start=None):
    """Return a list of (phrase, start_char, end_char, matched_text).

    Every matching span is returned, including spans inside longer spans,
    because each candidate's own mentions are counted separately.
    abstract_start: character offset where the abstract begins; no mention crosses it.
    """
    copy = normalised_copy(text, resources, break_at=abstract_start)
    mentions = []
    for first in range(len(copy)):
        key = ""
        for last in range(first, min(first + max_tokens, len(copy))):
            if copy[last][4] != copy[first][4]:
                break  # crossed a punctuation boundary
            key += copy[last][0]
            if key in phrase_index:
                start_char, end_char = copy[first][2], copy[last][3]
                mentions.append((phrase_index[key], start_char, end_char, text[start_char:end_char]))

    mentions.extend(short_form_mentions(text, copy, phrase_index, resources))
    return mentions


def short_form_mentions(text, copy, phrase_index, resources):
    """Mentions of a short form whose full form is defined in this text and is a candidate."""
    local_full_forms = {}
    for short_form, long_form in find_abbreviations(text):
        key = match_key(canonical_phrase(long_form, resources).split())
        if key in phrase_index:
            local_full_forms[short_form] = phrase_index[key]
    if not local_full_forms:
        return []

    mentions = []
    for normalised, original, start_char, end_char, _ in copy:
        phrase = local_full_forms.get(original)
        # skip when the short form is itself the same candidate (already matched above)
        if phrase is not None and normalised != match_key(phrase.split()):
            mentions.append((phrase, start_char, end_char, original))
    return mentions
