"""Scoring a method's candidate list against the checklist of stage 05."""

import numpy as np

from src.normalise import match_key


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
