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
candidate and that occurrence has at least two capital letters ('ADR' yes, 'adr'
no; 'TiME' defined in a paper does not make every 'time' in it a mention). A short form that the clean-up replaces by its corpus full form
(src/normalise.py, rule 4) counts as a mention of that full form in every text,
so a candidate that came from the short form is always found where it came from.
"""

from bisect import bisect_right

from src.normalise import canonical_phrase, find_abbreviations, looks_like_abbreviation, match_key, normalised_copy


def build_phrase_index(phrases):
    """Map each match key to the phrases with that key. Returns (index, longest phrase in tokens).

    Several phrases can share a key when methods show the same concept in different
    spacing ('micro satellite' in one method, 'microsatellite' in another); each is
    found wherever the key matches.
    """
    index = {}
    max_tokens = 1
    for phrase in sorted(phrases):
        tokens = phrase.split()
        if not tokens:
            continue
        index.setdefault(match_key(tokens), []).append(phrase)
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
                for phrase in phrase_index[key]:
                    mentions.append((phrase, start_char, end_char, text[start_char:end_char]))

    found = {(phrase, start_char) for phrase, start_char, _, _ in mentions}
    for mention in corpus_short_form_mentions(copy, phrase_index, resources) + \
            short_form_mentions(text, copy, phrase_index, resources):
        if (mention[0], mention[1]) not in found:
            found.add((mention[0], mention[1]))
            mentions.append(mention)
    return mentions


def corpus_short_form_mentions(copy, phrase_index, resources):
    """Mentions of short forms that the clean-up replaces by their corpus full form."""
    full_forms = resources["abbreviation_full_forms"]
    mentions = []
    for normalised, original, start_char, end_char, _ in copy:
        long_form = full_forms.get(normalised)
        if long_form is not None:
            for phrase in phrase_index.get(match_key(long_form.split()), []):
                mentions.append((phrase, start_char, end_char, original))
    return mentions


def short_form_mentions(text, copy, phrase_index, resources):
    """Mentions of a short form whose full form is defined in this text and is a candidate.

    The short form is normalised with the same function as the text, so 'HAWC+'
    defined in the text matches the token 'HAWC', and 'CMEs' matches 'CME'. Only
    occurrences written with at least two capital letters count.
    """
    local_full_forms = {}
    for short_form, long_form in find_abbreviations(text):
        key = match_key(canonical_phrase(long_form, resources).split())
        short_tokens = canonical_phrase(short_form, resources).split()
        if key in phrase_index and len(short_tokens) == 1:
            local_full_forms[short_tokens[0]] = key
    if not local_full_forms:
        return []

    mentions = []
    for normalised, original, start_char, end_char, _ in copy:
        key = local_full_forms.get(normalised)
        # skip when the short form is itself the same candidate (already matched above)
        if key is not None and normalised != key and looks_like_abbreviation(original):
            for phrase in phrase_index[key]:
                mentions.append((phrase, start_char, end_char, original))
    return mentions
