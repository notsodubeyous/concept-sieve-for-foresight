"""Recasing titles written in ALL CAPS or Title Case.

spaCy tags most capitalised title words as proper nouns, which splits or joins
phrases in the wrong place. The recased title is used only as input to spaCy
(stage 03: sentence splitting) and for the word-form counts that decide which words are
abbreviations in the clean-up step. The stored text and all character positions
stay unchanged: recasing only changes the case of letters, never the length.

A title is
- 'all_caps'   when it has no lowercase letters, and
- 'title_case' when at least title_case_min_share of its content words (not
               stopwords) start with a capital letter,
both only when it has at least min_words words; any other title is left as it is.

Rules for each word of an ALL CAPS or Title Case title:
1. A word that appears in the abstracts takes its most common spelling there.
   Words at the start of a sentence are not counted (their capital says nothing),
   unless they have two or more capital letters.
2. Otherwise, in an ALL CAPS title, the word is lowercased unless it is written
   in capitals in another title that is not ALL CAPS (a likely abbreviation
   such as LEO or SAR).
3. Otherwise, in a Title Case title, the word is lowercased unless it is the
   first word or has two or more capital letters (CubeSat, LEO): Title Case only
   capitalises the first letter, so other capitals were written on purpose.
"""

import hashlib
import json
from collections import Counter, defaultdict

import pandas as pd

from src.io import read_parquet, write_parquet
from src.normalise import looks_like_abbreviation, tokenize

ALL_CAPS = "all_caps"
TITLE_CASE = "title_case"
OTHER = "other"


def title_words(title):
    """Tokens of a title that contain at least one letter: (token, start_char, end_char)."""
    return [(token, start, end) for token, start, end in tokenize(title or "")
            if any(char.isalpha() for char in token)]


def title_style(title, stopwords, settings):
    """'all_caps', 'title_case' or 'other' (see the module docstring)."""
    words = [token for token, _, _ in title_words(title)]
    if len(words) < settings["min_words"]:
        return OTHER
    if not any(char.islower() for word in words for char in word):
        return ALL_CAPS
    content = [word for word in words if word.lower() not in stopwords]
    if not content:
        return OTHER
    capitalised = sum(1 for word in content if word[0].isupper())
    if capitalised / len(content) >= settings["title_case_min_share"]:
        return TITLE_CASE
    return OTHER


def is_sentence_start(text, start):
    """True when the token at start begins the text or follows '.', '!' or '?' and a space."""
    before = text[:start].rstrip()
    return before == "" or (before[-1] in ".!?" and len(before) < start)


def build_spellings(abstracts, titles, stopwords, settings):
    """One pass over the corpus. Returns a table with one row per lowercase word:
    key, spelling (most common spelling in the abstracts, or None) and
    capital_in_titles (True when written in capitals in a title that is not ALL CAPS)."""
    abstract_forms = defaultdict(Counter)
    for abstract in abstracts:
        abstract = abstract or ""
        for token, start, _ in tokenize(abstract):
            if is_sentence_start(abstract, start) and not looks_like_abbreviation(token):
                continue
            abstract_forms[token.lower()][token] += 1
    capital_in_titles = set()
    for title in titles:
        if title_style(title, stopwords, settings) == ALL_CAPS:
            continue
        for token, _, _ in title_words(title):
            if token.isupper() and len(token) > 1:
                capital_in_titles.add(token.lower())

    keys = sorted(set(abstract_forms) | capital_in_titles)
    spellings = []
    for key in keys:
        forms = abstract_forms.get(key)
        # most common spelling; ties go to the alphabetically first form so the result is fixed
        spellings.append(min(forms.items(), key=lambda item: (-item[1], item[0]))[0] if forms else None)
    return pd.DataFrame({"key": keys, "spelling": spellings,
                         "capital_in_titles": [key in capital_in_titles for key in keys]})


def corpus_signature(doc_ids):
    """Short fingerprint of a set of works, used to see whether the corpus has changed."""
    return hashlib.sha1("\n".join(sorted(doc_ids)).encode("utf-8")).hexdigest()


def load_or_build_spellings(works, cache_path, stopwords, settings, force, logger):
    """Spelling table for a corpus (doc_id, title, abstract), cached at cache_path.

    The cache is rebuilt when the corpus changes (other doc ids), when the
    recasing settings change, or with force.
    """
    meta_path = cache_path.with_suffix(".json")
    signature = {"corpus": corpus_signature(works["doc_id"]), "works": len(works), "settings": settings}
    if not force and cache_path.exists() and meta_path.exists():
        if json.loads(meta_path.read_text()) == signature:
            logger.info("Spelling counts: using cache %s", cache_path)
            return read_parquet(cache_path)
    spellings = build_spellings(works["abstract"], works["title"], stopwords, settings)
    write_parquet(spellings, cache_path)
    meta_path.write_text(json.dumps(signature, indent=2))
    logger.info("Spelling counts: built from %d works, %d words -> %s", len(works), len(spellings), cache_path)
    return spellings


def spelling_lookup(spellings):
    """(key -> spelling in abstracts, set of keys written in capitals in other titles)."""
    known = spellings[spellings["spelling"].notna()]
    return dict(zip(known["key"], known["spelling"])), set(spellings.loc[spellings["capital_in_titles"], "key"])


def recase_title(title, style, abstract_spelling, capital_in_titles):
    """Return (recased title, number of words changed). Same length as the title."""
    if style == OTHER:
        return title, 0
    characters = list(title)
    changed = 0
    for position, (token, start, end) in enumerate(title_words(title)):
        key = token.lower()
        if key in abstract_spelling:
            new = abstract_spelling[key]
        elif style == ALL_CAPS:
            new = token if key in capital_in_titles else key
        elif position == 0 or looks_like_abbreviation(token):
            new = token
        else:
            new = key
        if new != token and len(new) == len(token):
            characters[start:end] = new
            changed += 1
    return "".join(characters), changed


def tagging_text(text, title_recased):
    """Text given to spaCy: the recased title followed by the rest of the text.

    title_recased is missing (None, NaN or empty) when the title was not recased.
    """
    if not isinstance(title_recased, str) or not title_recased:
        return text
    return title_recased + text[len(title_recased):]
