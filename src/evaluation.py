"""Scoring a method's candidate list against the checklist of stage 05."""

import numpy as np

from src.normalise import clean_phrase, match_key


def phrase_key(phrase):
    return match_key(phrase.split())


def chance_in_list(candidates, size):
    """{match key: chance that the phrase is among the first `size` candidates}.

    The chance is 1 above the cut and 0 below it. Candidates that share the score at the
    cut are equally good, so the places left are divided between them: with 3 places left
    for 10 tied phrases each gets 0.3. This gives the average result over all ways of
    breaking the tie. size None = the whole list.
    """
    keys = [phrase_key(phrase) for phrase in candidates["phrase"]]
    scores = candidates["score"].to_numpy(dtype=float)
    if size is None or size >= len(keys):
        return dict.fromkeys(keys, 1.0)
    if size <= 0:
        return {}
    cut_score = np.sort(scores)[::-1][size - 1]
    above, tied = int((scores > cut_score).sum()), int((scores == cut_score).sum())
    share = (size - above) / tied
    return {key: 1.0 if score > cut_score else share for key, score in zip(keys, scores) if score >= cut_score}


def bootstrap_interval(values, samples, seed):
    """95% interval of the mean, drawing checklist phrases again with replacement."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(samples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def score_list(candidates, size, checklist_keys, samples, seed):
    """Result of one method at one list size. Returns (row, chance per checklist phrase)."""
    chances = chance_in_list(candidates, size)
    listed = len(candidates) if size is None else min(size, len(candidates))
    found = np.array([chances.get(key, 0.0) for key in checklist_keys], dtype=float)
    low, high = bootstrap_interval(found, samples, seed)
    total = len(checklist_keys)
    row = {"phrases_in_list": listed, "found": found.sum(), "share_found": found.mean() if total else float("nan"),
           "low_95": low, "high_95": high,
           "highest_possible": min(listed, total) / total if total else float("nan"),
           "share_of_list": found.sum() / listed if listed else float("nan")}
    return row, found


# ---------------------------------------------------------------------------
# Loose match: reported next to the exact match, which stays the main result
# ---------------------------------------------------------------------------

LOOSE_SOURCES = ("exact", "inside", "topic")


def loose_chances(checklist_phrases, candidates, size, topic_words=None):
    """For each checklist phrase, the chance that it is found by (a) exact match, (b) its
    words appearing together and in order inside a longer listed phrase, and (c) all its
    words appearing among the words of one topic (topic_words: list of word sets, B2 and
    B3 only; None for other methods).

    Words are compared whole ('ion' never matches 'ionosphere'); checklist phrases and
    candidates are already normalised. size cuts the list as in chance_in_list. A tied
    phrase at the cut takes the largest chance among the listed phrases that contain it,
    which makes the loose value a cautious estimate; this matters only for lists that are
    cut. Returns three arrays (exact, inside, topic) of chances.
    """
    chances = chance_in_list(candidates, size)
    inside = {}
    for phrase in candidates["phrase"]:
        chance = chances.get(phrase_key(phrase), 0.0)
        if not chance:
            continue
        words = tuple(phrase.split())
        for length in range(1, len(words)):
            for start in range(len(words) - length + 1):
                part = words[start:start + length]
                inside[part] = max(inside.get(part, 0.0), chance)
    exact, within, topic = [], [], []
    for phrase in checklist_phrases:
        words = tuple(phrase.split())
        exact.append(chances.get(phrase_key(phrase), 0.0))
        within.append(inside.get(words, 0.0))
        topic.append(1.0 if topic_words is not None and any(set(words) <= topic_set for topic_set in topic_words)
                     else 0.0)
    return np.array(exact), np.array(within), np.array(topic)


def loose_found(exact, inside, topic):
    """Per phrase: the loose value (the largest of the three chances) and how much of it
    comes from each source, counted once in the order exact, inside, topic."""
    exact_or_inside = np.maximum(exact, inside)
    loose = np.maximum(exact_or_inside, topic)
    return loose, {"exact": exact, "inside": exact_or_inside - exact, "topic": loose - exact_or_inside}


def loose_label(exact, inside, topic):
    """The first source that finds a phrase in a whole list: 'exact', 'inside', 'topic' or ''."""
    for name, value in zip(LOOSE_SOURCES, (exact, inside, topic)):
        if value > 0:
            return name
    return ""


def topic_word_sets(topic_words, resources):
    """One set of normalised words per topic, from a method's saved topic words (topic,
    phrase), normalised as in stage 08. Topic -1 has no topic words."""
    sets = {}
    for topic, phrase in zip(topic_words["topic"], topic_words["phrase"]):
        sets.setdefault(topic, set()).update(clean_phrase(phrase, resources).split())
    return list(sets.values())
