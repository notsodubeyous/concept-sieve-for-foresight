"""Text helpers used when preparing the works: rebuilding abstracts and assigning periods."""

import re

import numpy as np

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from src.normalise import BOUNDARY, vectorizer_tokens, vocabulary_term

WHITESPACE = re.compile(r"\s+")


def rebuild_abstract(inverted_index):
    """Rebuild plain text from an OpenAlex abstract inverted index (word -> list of positions)."""
    if not inverted_index:
        return ""
    positions = []
    for word, word_positions in inverted_index.items():
        for position in word_positions:
            positions.append((position, word))
    positions.sort()
    return clean_whitespace(" ".join(word for _, word in positions))


def clean_whitespace(text):
    """Collapse runs of whitespace into one space and strip the ends."""
    if not text:
        return ""
    return WHITESPACE.sub(" ", text).strip()


def build_text(title, abstract, use_title):
    """Text used by all later stages and the offset where the abstract starts in it.

    use_title true:  title + ". " + abstract, or just the title when the abstract is
                     missing (abstract_start is then the length of the text).
    use_title false: the abstract alone (abstract_start 0).
    Returns (text, abstract_start); text is '' when there is nothing to use.
    """
    if not use_title or not title:
        return abstract, 0
    if not abstract:
        return title, len(title)
    text = f"{title}. {abstract}"
    return text, len(text) - len(abstract)


# ---------------------------------------------------------------------------
# Cleaning the processing text (stage 02)
# ---------------------------------------------------------------------------
# Every step keeps the length of the text: removed parts are replaced by spaces
# and dashes by one hyphen, so character positions in the processing text are
# also positions in the original text. A run of two or more spaces therefore
# marks removed text, and no phrase may cross it (see src/normalise.py,
# segmented_tokens).

DISPLAY_MATH = re.compile(r"\$\$.+?\$\$|\\\[.+?\\\]|\\\(.+?\\\)", re.DOTALL)
INLINE_MATH = re.compile(r"\$([^$]+)\$")
MATH_SIGNS = re.compile(r"[\\^_{}=]")
LATEX_COMMAND = re.compile(r"\\(?:[A-Za-z]+\*?|[^A-Za-z\s])")   # \tau, \mathrm, \%, \,
URL = re.compile(r"(?:https?://|www\.)\S+?(?=[.,;:)\]]*(?:\s|$))")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
DASHES = re.compile("[\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d]")
LETTER = re.compile(r"[^\W\d_]")
LATIN_LETTER = re.compile("[A-Za-z\u00c0-\u024f]")
LATIN_WORD = re.compile("[A-Za-z\u00c0-\u024f]+")


def blank(match):
    """Replace a match by spaces of the same length."""
    return " " * len(match.group())


def is_inline_math(content, max_chars):
    """'$...$' counts as math when it holds a math sign (backslash, ^, _, braces, =)
    or no space ('$x$', '$10$'); '$5 million and $' does not."""
    return len(content) <= max_chars and (bool(MATH_SIGNS.search(content)) or not any(c.isspace() for c in content))


def clean_processing_text(text, settings):
    """Remove LaTeX math and commands, URLs and email addresses, and turn every
    dash variant into a plain hyphen. Returns (clean text, {step: changed?}).
    The clean text has the same length as the input."""
    changed = {}
    if settings["remove_latex"]:
        new = DISPLAY_MATH.sub(blank, text)
        new = INLINE_MATH.sub(lambda m: blank(m) if is_inline_math(m.group(1), settings["max_inline_math_chars"])
                              else m.group(), new)
        new = LATEX_COMMAND.sub(blank, new)
        changed["latex"], text = new != text, new
    if settings["remove_urls_emails"]:
        new = EMAIL.sub(blank, URL.sub(blank, text))
        changed["urls_emails"], text = new != text, new
    if settings["normalise_dashes"]:
        new = DASHES.sub("-", text)
        changed["dashes"], text = new != text, new
    if settings["section_separator"]:
        new = text.replace(settings["section_separator"], " " * len(settings["section_separator"]))
        changed["section_separators"], text = new != text, new
    return text, changed


def english_shares(text, english_words):
    """Two signs that a text is English: the share of its letters written in the
    Latin alphabet, and the share of its Latin-alphabet words found in english_words."""
    letters = LETTER.findall(text)
    latin_share = len(LATIN_LETTER.findall(text)) / len(letters) if letters else 0.0
    words = LATIN_WORD.findall(text.lower())
    word_share = sum(word in english_words for word in words) / len(words) if words else 0.0
    return latin_share, word_share


def is_english(text, settings):
    """True when both shares of english_shares reach the minimums in text.language_filter."""
    latin_share, word_share = english_shares(text, set(settings["english_words"]))
    return (latin_share >= settings["min_latin_letter_share"]
            and word_share >= settings["min_english_word_share"])


def period_labels(start_year, end_year, length_years):
    """List of period labels, for example ['2015-2017', '2018-2020', ...]. The last period may be shorter."""
    labels = []
    first = start_year
    while first <= end_year:
        last = min(first + length_years - 1, end_year)
        labels.append(f"{first}-{last}")
        first = last + 1
    return labels


def assign_period(year, start_year, end_year, length_years):
    """Return the label of the period a year falls in, or None if outside the range."""
    if year is None or year < start_year or year > end_year:
        return None
    first = start_year + ((year - start_year) // length_years) * length_years
    last = min(first + length_years - 1, end_year)
    return f"{first}-{last}"


# ---------------------------------------------------------------------------
# Noun phrases from a spaCy sentence, using part-of-speech patterns
# ---------------------------------------------------------------------------

HYPHENS = {"-", "‐", "‑"}


def has_digit_and_letter(text):
    return any(char.isdigit() for char in text) and any(char.isalpha() for char in text)


def number_word(token):
    """The token's text plus the next token when it is attached with no space ('5' + 'G')."""
    if not token.whitespace_ and token.i + 1 < len(token.doc):
        return token.text + token.nbor(1).text
    return token.text


def token_symbol(token, settings):
    """One letter per token, so noun-phrase patterns can be written as a regular expression.

    H = head word (also allowed as modifier), M = modifier, - = hyphen inside a word,
    C = connector word, O = anything else.
    A token is a modifier when its coarse word type (pos_, e.g. ADJ, NUM) is in
    modifier_pos, or when its fine-grained tag (tag_, e.g. VBN, VBG) is in
    modifier_tags and its dependency label (dep_) is in modifier_tags_dep (amod:
    'the measured values' yes, 'the data obtained by' no).
    Only word types in head_pos can end a phrase, so a number (NUM) or a participle
    can come before a noun ("3D printing", "tethered satellite") but never ends one.
    A number is a modifier only when it has at least one digit and one letter
    ("3D", "5G", "3U"); plain counts and years ("12", "two", "2020") are not.
    spaCy sometimes splits such a word ("5G" -> "5" + "G"), so the letters of a
    directly attached next token count too.
    """
    if token.pos_ in settings["head_pos"]:
        return "H"
    if token.pos_ == "NUM" and not has_digit_and_letter(number_word(token)):
        return "O"
    if token.pos_ in settings["modifier_pos"]:
        return "M"
    if token.tag_ in settings["modifier_tags"] and token.dep_ in settings["modifier_tags_dep"]:
        return "M"
    if token.text in HYPHENS and not token.whitespace_ and token.i > 0 and not token.nbor(-1).whitespace_:
        return "-"
    if token.lower_ in settings["connector_words"]:
        return "C"
    return "O"


def noun_phrase_regex(settings):
    """Pattern: modifiers (optionally hyphenated) ending in a head word, optionally
    followed by a connector word and a second noun phrase."""
    single = r"(?:[MH]-?)*H"
    if settings["connector_words"]:
        return re.compile(f"{single}(?:C{single})?")
    return re.compile(single)


def noun_phrases_in_sentence(sentence, settings, pattern):
    """Return a list of (phrase_text, start_char, end_char) for one spaCy sentence."""
    tokens = list(sentence)
    symbols = "".join(token_symbol(token, settings) for token in tokens)
    phrases = []
    for match in pattern.finditer(symbols):
        span_tokens = tokens[match.start():match.end()]
        word_count = sum(1 for token in span_tokens if token.text not in HYPHENS)
        if word_count > settings["max_words"]:
            continue
        start_char = span_tokens[0].idx
        end_char = span_tokens[-1].idx + len(span_tokens[-1].text)
        phrase = sentence.doc.text[start_char:end_char]
        if vocabulary_term(phrase) is None:
            continue  # crosses punctuation (for example 'U.S. policy'), so it could never be matched as one phrase
        phrases.append((phrase, start_char, end_char))
    return phrases


# ---------------------------------------------------------------------------
# Candidate lists
# ---------------------------------------------------------------------------

INNER_HYPHEN = re.compile(r"(?<=\w)[-‐‑](?=\w)")


def light_form(phrase):
    """Lowercase, hyphens inside words become spaces, single spaces. Used only to
    group a method's own raw output; the full clean-up happens in stage 08."""
    return clean_whitespace(INNER_HYPHEN.sub(" ", phrase.lower()))


def rank_phrases(candidates, seed):
    """Sort candidates by score, highest first. Phrases with the same score are put
    in a random order drawn with the seed, so ties are not ordered alphabetically.

    The random order depends only on the set of phrases and the seed (not on the
    order of the input rows), so the same list always gets the same ranking.
    Used by every method and by stages 08 and 11.
    """
    ordered = candidates.sort_values("phrase").reset_index(drop=True)
    tie_breaker = np.random.default_rng(seed).permutation(len(ordered))
    ordered = ordered.assign(_tie=tie_breaker).sort_values(["score", "_tie"], ascending=[False, True])
    return ordered.drop(columns="_tie").reset_index(drop=True)


def aggregate_doc_scores(doc_scores, how, seed):
    """Turn per-document scores (columns doc_id, phrase, score) into one score per phrase.

    how: 'max', 'mean' or 'sum'. Returns a DataFrame with columns phrase, score,
    ranked with rank_phrases.
    """
    if how not in ("max", "mean", "sum"):
        raise ValueError(f"aggregation must be max, mean or sum, got {how!r}")
    result = doc_scores.groupby("phrase", as_index=False)["score"].agg(how)
    return rank_phrases(result, seed)


def load_stopwords(name):
    """Stopword list named in config: sklearn_english (the list KeyBERT and BERTopic use
    by default) or spacy_english."""
    if name == "sklearn_english":
        return set(ENGLISH_STOP_WORDS)
    if name == "spacy_english":
        from spacy.lang.en.stop_words import STOP_WORDS
        return set(STOP_WORDS)
    raise ValueError(f"Unknown stopword list {name!r}")


def word_runs(tokens, stopwords):
    """Split a token list into runs of contiguous words with no stopword and no
    punctuation boundary inside."""
    runs, current = [], []
    for token in tokens:
        if token == BOUNDARY or token in stopwords:
            if current:
                runs.append(current)
            current = []
        else:
            current.append(token)
    if current:
        runs.append(current)
    return runs


def word_run_ngrams(text, min_n, max_n, stopwords):
    """Word n-grams (min_n to max_n words) taken only from contiguous runs of words
    with no stopword and no punctuation inside. Every n-gram therefore appears word
    for word in the text, unlike the default scikit-learn n-grams, which are formed
    after stopwords are removed."""
    ngrams = []
    for run in word_runs(vectorizer_tokens(text), stopwords):
        for n in range(min_n, max_n + 1):
            for start in range(len(run) - n + 1):
                ngrams.append(" ".join(run[start:start + n]))
    return ngrams


def word_run_vectorizer(min_n, max_n, stopwords, min_df=1):
    """CountVectorizer that uses word_run_ngrams as its analyzer. Shared by KeyBERT (E2)
    and BERTopic (B1, B2), so both form candidates the same, contiguous way."""
    return CountVectorizer(analyzer=lambda text: word_run_ngrams(text, min_n, max_n, stopwords), min_df=min_df)


# ---------------------------------------------------------------------------
# E1 grammar patterns (part-of-speech chunk patterns in NLTK syntax)
# ---------------------------------------------------------------------------

def grammar_chunker(patterns):
    """NLTK chunker for patterns such as '<JJ.*|NN.*>*<NN.*>' over Penn Treebank tags."""
    from nltk import RegexpParser
    rules = "\n".join(f"CANDIDATE: {{{pattern}}}" for pattern in patterns)
    return RegexpParser(rules)


def grammar_phrases(tagged_tokens, chunker, max_words):
    """Phrases matching the grammar patterns in one sentence.

    tagged_tokens: list of (token_text, penn_tag, start_char, end_char) for one sentence.
    Returns a list of (start_char, end_char). Chunks cannot contain punctuation tags
    (unless a pattern allows them), so they are contiguous in the text.
    """
    if not tagged_tokens:
        return []
    tree = chunker.parse([((i, text), tag) for i, (text, tag, _, _) in enumerate(tagged_tokens)])
    spans = []
    for subtree in tree.subtrees(filter=lambda t: t.label() == "CANDIDATE"):
        indices = [leaf[0][0] for leaf in subtree.leaves()]
        if len(indices) <= max_words:
            spans.append((tagged_tokens[indices[0]][2], tagged_tokens[indices[-1]][3]))
    return spans


# ---------------------------------------------------------------------------
# Where each paper came from (stage 02)
# ---------------------------------------------------------------------------

KEYWORD_GAP = r"[\s\-\u2010\u2011\u2012\u2013]+"   # spaces and hyphens count as the same


def keyword_key(phrase):
    """Lowercase phrase with hyphens and spaces made equal: 'On-orbit  Servicing' -> 'on orbit servicing'."""
    return " ".join(re.split(KEYWORD_GAP, phrase.strip().lower()))


def keyword_pattern(keywords):
    """One compiled pattern that finds every keyword as whole words, ignoring case and
    treating hyphens and spaces as equal. The lookahead lets matches overlap, so
    'debris removal' is found inside 'active debris removal' too."""
    keys = sorted({keyword_key(keyword) for keyword in keywords}, key=len, reverse=True)
    alternatives = [KEYWORD_GAP.join(re.escape(word) for word in key.split()) for key in keys]
    return re.compile(r"(?=(?<!\w)(" + "|".join(alternatives) + r")(?!\w))", re.IGNORECASE)


def keyword_prefixes(keywords):
    """For each keyword key, the other keywords that are whole-word prefixes of it.
    Needed because two keywords starting at the same place give only one match."""
    keys = {keyword_key(keyword) for keyword in keywords}
    return {key: [other for other in keys if other != key and key.startswith(other + " ")] for key in keys}


def find_keywords(text, pattern, keyword_by_key, prefixes):
    """Keywords (as written in keywords.txt) that occur in the text, in keywords-file order."""
    found = set()
    for match in pattern.finditer(text):
        key = keyword_key(match.group(1))
        found.add(key)
        found.update(prefixes.get(key, []))
    return [keyword for key, keyword in keyword_by_key.items() if key in found]


def found_by(topic_match, keyword_match):
    """'topic', 'keyword' or 'both'. A paper without a topic match came from the keyword query."""
    if topic_match:
        return "both" if keyword_match else "topic"
    return "keyword"
