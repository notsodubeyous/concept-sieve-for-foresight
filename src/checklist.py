"""The checklist for the evaluation: phrases that are rare in the early window and
common in the late one. Built by plain counting, without any extraction method.

Step 1 collects noun phrases from the late papers (noun_phrases: adjectives and nouns
ending in a noun, with no stopword and no punctuation inside); a single word must also
be rare in everyday English. Words are
normalised with the same rules as every method's candidates (src/normalise.py), and
abstracts are counted with the same mention finding as stage 09 (src/matching.py), so
a phrase and a method's candidate are the same thing when their match keys are equal.
"""

import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict

import numpy as np
import pyarrow as pa

from src.io import ParquetChunkWriter
from src.matching import build_phrase_index, find_mentions
from src.normalise import match_key, normalised_copy, tokenize
from src.recase import tagging_text

HASH_SLOTS = 2 ** 26
TAG_FORMAT = 1   # raise when the way tags are stored or aligned changes, so old files are rebuilt
TAG_SCHEMA = pa.schema([("doc_id", pa.string()), ("tags", pa.string())])


def word_tags(text, doc):
    """One spaCy tag for each of our words in text (src/normalise.py tokenize).

    spaCy and our tokenizer split words differently (spaCy splits 'on-orbit' into 'On',
    '-', 'orbit'; we give 'on', 'orbit'), so they are matched by character position: each
    of our words takes the tag of the spaCy token that holds the word's last character.
    doc must be spaCy's result for a text of the same length (tagging_text keeps it).
    """
    starts = [token.idx for token in doc]
    tags = []
    for _, start, end in tokenize(text):
        position = bisect_right(starts, end - 1) - 1
        token = doc[position] if position >= 0 else None
        inside = token is not None and token.idx <= end - 1 < token.idx + len(token.text)
        tags.append(token.tag_ if inside else "")
    return tags


def tagged_texts(works):
    """The exact texts given to spaCy: the recased title followed by the rest of the text,
    as in stage 03, so character positions are those of text."""
    return [tagging_text(text, title) for text, title in zip(works["text"], works["title_recased"])]


def tagging_fingerprint(read_works):
    """Fingerprint of the papers' ids and the exact texts that are tagged (recased titles
    included). read_works() gives DataFrames with doc_id, text and title_recased."""
    digest = hashlib.sha1()
    documents = 0
    for works in read_works():
        for doc_id, text in zip(works["doc_id"], tagged_texts(works)):
            digest.update(f"{doc_id}\0{text}\n".encode("utf-8"))
            documents += 1
    return digest.hexdigest(), documents


def load_or_build_tags(read_works, cache_path, nlp, model_name, batch_size, force, logger):
    """Tag every paper once and save one tag per word (doc_id, tags as one space-separated
    string) in cache_path, with a .json record. The file is reused when the record matches:
    the same papers and tagged texts, the same spaCy model and version, and the same
    spaCy version. Otherwise, or with force, the papers are tagged again in batches."""
    import spacy

    record_path = cache_path.with_suffix(".json")
    fingerprint, documents = tagging_fingerprint(read_works)
    record = {"tagged_texts": fingerprint, "documents": documents, "spacy_model": model_name,
              "model_version": nlp.meta.get("version"), "spacy_version": spacy.__version__, "format": TAG_FORMAT}
    if not force and cache_path.exists() and record_path.exists() and json.loads(record_path.read_text()) == record:
        logger.info("Reusing word tags (same papers, texts and spaCy model): %s", cache_path)
        return False
    logger.info("Tagging %d papers with %s %s", documents, model_name, record["model_version"])
    done = 0
    with ParquetChunkWriter(cache_path, TAG_SCHEMA) as writer:
        for works in read_works():
            texts = works["text"].tolist()
            docs = nlp.pipe(tagged_texts(works), batch_size=batch_size)
            writer.write([{"doc_id": doc_id, "tags": " ".join(word_tags(text, doc))}
                          for doc_id, text, doc in zip(works["doc_id"], texts, docs)])
            done += len(works)
            logger.info("Tagged %d of %d papers", done, documents)
    record_path.write_text(json.dumps(record, indent=2))
    return True


def noun_phrases(text, abstract_start, tags, resources, stopwords, settings):
    """The distinct noun phrases of one document as {match key: phrase}.

    A noun phrase is min_words to max_words adjacent words, each with a tag in
    settings['noun_phrase_tags'] (adjectives and nouns) and the last with a tag in
    settings['last_word_tags'] (nouns), adapted from Justeson and Katz (1995) without
    their pattern for prepositions. Every part of a longer run that fits the rule is
    collected. No phrase holds a stopword, crosses punctuation or crosses from title to
    abstract. Words are normalised as for every method's candidates. A defined short
    form also counts as its full form.
    tags: one tag per word, from word_tags.
    """
    copy = normalised_copy(text, resources, break_at=abstract_start)
    if len(tags) != len(copy):
        raise ValueError(f"{len(tags)} tags for {len(copy)} words: the saved tags do not fit this text")
    allowed, last_allowed = set(settings["noun_phrase_tags"]), set(settings["last_word_tags"])
    min_words, max_words = settings["min_words"], settings["max_words"]
    full_forms = resources["abbreviation_full_forms"]
    phrases = {}
    for first in range(len(copy)):
        words = []
        for last in range(first, min(first + max_words, len(copy))):
            word, original, _, _, segment = copy[last]
            if segment != copy[first][4] or original.lower() in stopwords or tags[last] not in allowed:
                break
            words.append(word)
            if len(words) >= min_words and tags[last] in last_allowed:
                phrases.setdefault(match_key(words), " ".join(words))
        full_form = full_forms.get(copy[first][0])   # an abbreviation counts as its full form
        if full_form and min_words <= len(full_form.split()) <= max_words:
            phrases.setdefault(match_key(full_form.split()), full_form)
    return phrases


def frequent_phrases(read_documents, min_documents, phrases_of):
    """Phrases found in at least min_documents documents.

    read_documents() must give a new iterator of documents each time, each a tuple of the
    arguments of phrases_of, such as (text, abstract_start, tags): the documents are read
    twice. The first pass counts hash slots in a fixed amount of
    memory (a slot's count is never below the count of a phrase in it), the second
    counts only phrases whose slot is large enough, so the result is exact.
    Returns {match key: most common written form}.
    """
    slots = np.zeros(HASH_SLOTS, dtype=np.uint32)
    for document in read_documents():
        hashes = {hash(key) % HASH_SLOTS for key in phrases_of(*document)}
        slots[list(hashes)] += 1
    possible = slots >= min_documents
    del slots

    counts, forms = Counter(), defaultdict(Counter)
    for document in read_documents():
        for key, phrase in phrases_of(*document).items():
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


def documents_and_contexts(phrases, documents, resources, n_words):
    """Like documents_with(keep_ids=True), and also the words around each phrase's first
    mention in every document.

    documents: iterable of (text, abstract_start). Returns ({phrase: set of document
    positions}, {phrase: Counter of (n_words words before, n_words words after)}). The
    words are the normalised words of the text (lower case, as used for matching); near
    the start or end of a text there are fewer.
    """
    index, max_tokens = build_phrase_index(phrases)
    found, contexts = defaultdict(set), defaultdict(Counter)
    for position, (text, abstract_start) in enumerate(documents):
        first = {}
        for phrase, start_char, end_char, _ in find_mentions(text, index, max_tokens, resources, abstract_start):
            if phrase not in first or start_char < first[phrase][0]:
                first[phrase] = (start_char, end_char)
        if not first:
            continue
        copy = normalised_copy(text, resources, break_at=abstract_start)
        words = [token[0] for token in copy]
        starts = [token[2] for token in copy]
        for phrase, (start_char, end_char) in first.items():
            found[phrase].add(position)
            before, after = bisect_left(starts, start_char), bisect_left(starts, end_char)
            contexts[phrase][(" ".join(words[max(before - n_words, 0):before]),
                              " ".join(words[after:after + n_words]))] += 1
    return found, contexts


def boilerplate_share(contexts):
    """The largest share of documents whose first mention has exactly the same words
    around it, and those words. contexts: Counter of (before, after)."""
    total = sum(contexts.values())
    if not total:
        return 0.0, ("", "")
    words, count = contexts.most_common(1)[0]
    return count / total, words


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
