"""Clean-up rules shared by all methods.

The rules only use the phrase itself and counts taken from the whole corpus,
never the output of another method, so adding a method later does not change
the clean-up of the others. Nothing here merges phrases by meaning or context.

Rules:
1. Lowercase every word, except words that the corpus mostly writes as an
   abbreviation (two or more capital letters, for example LEO, GNSS, CubeSat).
2. Join singular and plural: a plural word becomes singular when the singular
   form occurs in the corpus at least singular_min_share times as often as the
   plural (so two uses of 'mar' do not turn 'mars' into 'mar').
3. Hyphen and spacing variants: a hyphen between two words becomes a space and
   words are never joined ('low-ionization' -> 'low ionization'). Variants that
   differ only in spacing ('micro satellite', 'micro-satellite', 'microsatellite')
   share one matching key (match_key: the words written without spaces), so
   stage 08 merges them into one candidate and stage 09 finds every spelling.
4. Abbreviations: a phrase that is only an abbreviation is replaced by its full
   form across the corpus when (a) the corpus mostly writes that word as an
   abbreviation (rule 1), (b) its definitions (Schwartz and Hearst) agree on one
   dominant full form and (c) at least abbreviation_min_defining_papers different
   papers use that full form. So one paper defining 'TiME' does not turn every
   'time' into 'Titan Mare Explorer'.
"""

import re
import unicodedata
from collections import Counter, defaultdict

from src.config import data_file
from src.io import read_parquet

TOKEN_PATTERN = re.compile(r"[^\W_]+")  # letters and digits; hyphens, spaces and punctuation separate tokens

# A single one of these characters between two tokens, with no spaces, keeps the
# tokens in the same stretch of text: 'on-orbit', 'U.S.', 'CubeSat's'.
# Any other punctuation (or one of these next to a space) is a boundary that no
# phrase may cross: 'debris. Removal', 'debris, removal'.
JOINERS = {"-", "\u2010", "\u2011", ".", "'", "\u2019"}

# Token written between stretches of text when text is turned into a token stream
# for BERTopic. Letters only, so BERTopic's own clean-up keeps it.
BOUNDARY = "phraseboundary"


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

def tokenize(text):
    """Split text into (token, start_char, end_char) tuples."""
    return [(match.group(), match.start(), match.end()) for match in TOKEN_PATTERN.finditer(text)]


def segmented_tokens(text, break_at=None):
    """Split text into (token, start_char, end_char, segment) tuples.

    segment is a number that goes up at every boundary (see JOINERS), so two tokens
    with the same segment number are contiguous in the text. break_at is an extra
    boundary at a character position (the start of the abstract after the title).
    A run of two or more spaces is also a boundary: it marks text removed in
    stage 02 (LaTeX, URLs, email addresses), which phrases must not cross.
    """
    result = []
    segment = 0
    previous_end = None
    for token, start, end in tokenize(text):
        if previous_end is not None:
            gap = text[previous_end:start]
            crosses_break = break_at is not None and previous_end <= break_at <= start
            removed_text = "  " in gap
            if crosses_break or removed_text or not (gap.strip() == "" or (len(gap) == 1 and gap in JOINERS)):
                segment += 1
        result.append((token, start, end, segment))
        previous_end = end
    return result


def vectorizer_tokens(text):
    """Lowercase tokens with BOUNDARY between stretches of text.

    Used as the tokenizer of the BERTopic vectorizer, so their
    n-grams are always contiguous in the text and never cross punctuation.
    """
    tokens = []
    previous_segment = None
    for token, _, _, segment in segmented_tokens(text):
        if previous_segment is not None and segment != previous_segment:
            tokens.append(BOUNDARY)
        tokens.append(token.lower())
        previous_segment = segment
    return tokens


def looks_like_abbreviation(token):
    """True if the token has two or more capital letters (LEO, GNSS, CubeSat, SmallSats)."""
    return sum(1 for char in token if char.isupper()) >= 2


def build_abbreviation_forms(form_counts, min_share):
    """Decide which words are kept in capitals.

    form_counts: iterable of (surface_form, count) over the whole corpus.
    Returns {lowercase word: most common capitalised form} for words written as an
    abbreviation in at least min_share of their occurrences.
    """
    total = Counter()
    capitalised = defaultdict(Counter)
    for form, count in form_counts:
        lower = form.lower()
        total[lower] += count
        if looks_like_abbreviation(form):
            capitalised[lower][form] += count

    forms = {}
    for lower, counter in capitalised.items():
        if sum(counter.values()) / total[lower] >= min_share:
            forms[lower] = counter.most_common(1)[0][0]
    return forms


def build_vocabulary(form_counts):
    """Return {lowercase word: corpus count}."""
    vocabulary = Counter()
    for form, count in form_counts:
        vocabulary[form.lower()] += count
    return vocabulary


def singularise(word, vocabulary, settings):
    """Turn a lowercase plural word into its singular form if that form occurs in the
    corpus at least settings['min_share'] times as often as the plural."""
    if len(word) <= settings["min_word_length"] or word in settings["exceptions"]:
        return word
    if any(word.endswith(ending) for ending in settings["keep_endings"]):
        return word
    candidates = []
    if word.endswith("ies"):
        candidates.append(word[:-3] + "y")
    if word.endswith("s"):
        candidates.append(word[:-1])
    if word.endswith("es"):
        candidates.append(word[:-2])
    plural_count = vocabulary.get(word, 0)
    for candidate in candidates:
        count = vocabulary.get(candidate, 0)
        if count > 0 and count >= settings["min_share"] * plural_count:
            return candidate
    return word


def normalise_token(token, resources):
    """Apply rules 1 and 2 to one token.

    This is the one normalisation used for candidates and for the searchable text.
    The result depends only on the lowercase word, never on how this occurrence is
    written, so 'CMEs', 'cmes' and 'Cmes' always give the same form. Results are
    remembered, since the same words repeat often.
    """
    lower = token.lower()
    cache = resources.setdefault("token_cache", {})
    if lower not in cache:
        cache[lower] = _normalise_lower(lower, resources)
    return cache[lower]


def _normalise_lower(lower, resources):
    abbreviations = resources["abbreviation_forms"]
    if lower in abbreviations:
        if lower.endswith("s") and lower[:-1] in abbreviations:
            return abbreviations[lower[:-1]]  # plural abbreviation, for example LEOs -> LEO, CMEs -> CME
        return abbreviations[lower]
    return singularise(lower, resources["vocabulary"], resources["singular_settings"])


def normalise_tokens(tokens, resources):
    return [normalise_token(token, resources) for token in tokens]


def normalised_copy(text, resources, break_at=None):
    """The normalised copy of a text that mention finding searches.

    Returns a list of (normalised_token, original_token, start_char, end_char, segment):
    each normalised token keeps the character positions of the original token it
    came from, so a match in the copy maps straight back to the original text.
    break_at: see segmented_tokens.
    """
    return [(normalise_token(token, resources), token, start, end, segment)
            for token, start, end, segment in segmented_tokens(text, break_at)]


def match_key(tokens):
    """Key used to compare phrases: the normalised tokens written without spaces.

    'on-orbit servicing', 'on orbit servicing' and 'onorbit servicing' all give
    'onorbitservicing'.
    """
    return "".join(tokens)


def canonical_phrase(phrase, resources):
    """Apply rules 1 to 3 to a phrase: hyphens and punctuation between words become
    single spaces (tokenize splits there), words are never joined. Returns '' if nothing is left."""
    tokens = [token for token, _, _ in tokenize(phrase)]
    return " ".join(normalise_tokens(tokens, resources))


def expand_abbreviation(phrase, resources):
    """Rule 4: replace a phrase that is only an abbreviation by its dominant full form."""
    full_forms = resources["abbreviation_full_forms"]
    return full_forms.get(phrase, phrase)


def clean_phrase(phrase, resources):
    """All clean-up rules for one phrase."""
    return expand_abbreviation(canonical_phrase(phrase, resources), resources)


# ---------------------------------------------------------------------------
# Schwartz and Hearst (2003) abbreviation definitions
# ---------------------------------------------------------------------------

PARENTHESIS = re.compile(r"\(([^()]+)\)")
LONG_FORM_WORD_BREAKS = (" ", "/", "(", ")", "[", "]")
SHORT_FORM_MAX_CHARS = 10   # the limit of Schwartz and Hearst (2003)


def is_valid_short_form(candidate):
    """A short form is one token of 2 to SHORT_FORM_MAX_CHARS characters that starts
    with a letter or digit and contains at least one capital letter (so 'asymmetry'
    in brackets is not an abbreviation)."""
    if not 2 <= len(candidate) <= SHORT_FORM_MAX_CHARS or len(candidate.split()) != 1:
        return False
    if not any(char.isupper() for char in candidate):
        return False
    return candidate[0].isalnum()


def best_long_form(short_form, long_form_candidate):
    """Schwartz and Hearst matching: walk both strings from the end.

    Every character of the short form must appear in the long form, in order,
    and the first character must start a word. Returns the long form or None.
    """
    short = short_form.lower()
    long = long_form_candidate.lower()
    short_index = len(short) - 1
    long_index = len(long) - 1

    while short_index >= 0:
        char = short[short_index]
        if not char.isalnum():
            short_index -= 1
            continue
        while long_index >= 0 and (
            long[long_index] != char
            or (short_index == 0 and long_index > 0 and long[long_index - 1].isalnum())
        ):
            long_index -= 1
        if long_index < 0:
            return None
        long_index -= 1
        short_index -= 1

    # the long form starts at the beginning of that word; '/', brackets and spaces all
    # end a word, so '(SOFIA)/High-resolution ...' gives 'High-resolution ...'
    start = max(long.rfind(separator, 0, long_index + 1) for separator in LONG_FORM_WORD_BREAKS) + 1
    result = long_form_candidate[start:].strip()
    if len(result) <= len(short_form) or short_form.lower() in result.lower().split():
        return None
    return result


def find_abbreviations(text):
    """Return a list of (short_form, long_form) pairs defined in the text.

    Handles 'long form (SF)' and 'SF (long form)'.
    """
    pairs = []
    for match in PARENTHESIS.finditer(text):
        inside = match.group(1).strip()
        before = text[:match.start()].rstrip()
        # cut the text before the parenthesis at the last sentence or clause break
        before = re.split(r"[.;:!?]\s", before)[-1]
        words_before = before.split()

        if is_valid_short_form(inside):
            short_form = inside
            window = min(len(short_form) + 5, len(short_form) * 2)
            candidate = " ".join(words_before[-window:])
            long_form = best_long_form(short_form, candidate)
        elif words_before and is_valid_short_form(words_before[-1]) and len(inside.split()) > 1:
            short_form = words_before[-1]
            long_form = best_long_form(short_form, inside)
        else:
            continue

        if long_form:
            pairs.append((short_form, long_form))
    return pairs


def build_abbreviation_full_forms(definitions, resources, min_share, min_papers):
    """Decide which short forms are replaced by a full form across the corpus.

    definitions: iterable of (doc_id, short_form, long_form), one per document and pair.
    A short form is replaced only when
    - every word of the cleaned short form is one the corpus mostly writes as an
      abbreviation (resources['abbreviation_forms']), so 'TiME' -> 'time' never counts,
    - one cleaned full form accounts for at least min_share of its definitions, so
      ambiguous abbreviations are left alone, and
    - at least min_papers different papers define it with that full form.
    Returns {cleaned short form: cleaned full form}.
    """
    abbreviation_words = set(resources["abbreviation_forms"].values())
    counts = defaultdict(Counter)       # short form -> matching key of the full form -> count
    papers = defaultdict(set)           # (short form, matching key) -> documents defining it so
    spellings = defaultdict(Counter)    # matching key -> cleaned full forms with that key
    for doc_id, short_form, long_form in definitions:
        short_clean = canonical_phrase(short_form, resources)
        long_clean = canonical_phrase(long_form, resources)
        if not (short_clean and long_clean and short_clean != long_clean):
            continue
        if not all(word in abbreviation_words for word in short_clean.split()):
            continue
        key = match_key(long_clean.split())
        counts[short_clean][key] += 1
        papers[(short_clean, key)].add(doc_id)
        spellings[key][long_clean] += 1

    full_forms = {}
    for short_clean, counter in counts.items():
        key, count = counter.most_common(1)[0]
        if count / sum(counter.values()) >= min_share and len(papers[(short_clean, key)]) >= min_papers:
            # the most common spelling; ties go to the alphabetically first so the result is fixed
            full_forms[short_clean] = min(spellings[key].items(), key=lambda item: (-item[1], item[0]))[0]
    return full_forms


# ---------------------------------------------------------------------------
# Phrase filter
# ---------------------------------------------------------------------------

def has_symbol(raw_phrase, settings):
    return any(char in settings["symbols"] or unicodedata.category(char) in settings["symbol_categories"]
               for char in raw_phrase)


def keep_phrase(raw_phrase, phrase, settings):
    """The phrase filter (cleanup.phrase_filter), described in scripts/08_cleanup.py. Used for
    every method's candidates and for the checklist of stage 05."""
    words = phrase.split()
    if not words or has_symbol(raw_phrase, settings):
        return False
    if not (any(char.isalpha() for char in words[0]) and any(char.isalpha() for char in words[-1])):
        return False
    return any(sum(char.isalpha() for char in word) >= settings["min_letters_in_one_word"] for word in words)


# ---------------------------------------------------------------------------
# Loading the shared resources
# ---------------------------------------------------------------------------

def build_resources(form_counts, definitions, cleanup_config):
    """Collect everything the clean-up rules need into one dict."""
    form_counts = list(form_counts)
    resources = {
        "abbreviation_forms": build_abbreviation_forms(form_counts, cleanup_config["abbreviation_case_min_share"]),
        "vocabulary": build_vocabulary(form_counts),
        "singular_settings": {
            "min_word_length": cleanup_config["singular_min_word_length"],
            "keep_endings": tuple(cleanup_config["singular_keep_endings"]),
            "exceptions": set(cleanup_config["singular_exceptions"]),
            "min_share": cleanup_config["singular_min_share"],
        },
        "abbreviation_full_forms": {},
    }
    resources["abbreviation_full_forms"] = build_abbreviation_full_forms(
        definitions, resources, cleanup_config["abbreviation_full_form_min_share"],
        cleanup_config["abbreviation_min_defining_papers"])
    return resources


def load_resources(config):
    """Build the resources from the stage 03 outputs (word form counts and abbreviation definitions)."""
    token_forms = read_parquet(data_file(config, "interim", "token_forms"))
    definitions = (read_parquet(data_file(config, "interim", "abbreviations"))
                   .drop_duplicates(["doc_id", "short_form", "long_form"]))
    return build_resources(zip(token_forms["form"], token_forms["count"]),
                           zip(definitions["doc_id"], definitions["short_form"], definitions["long_form"]),
                           config["cleanup"])
