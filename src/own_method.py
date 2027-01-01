"""E1: small groups of papers that BERTopic (B2) left as outliers.

B3 regroups B2's outlier papers with UMAP and HDBSCAN. E1 uses the same papers and the
same cached SciTBERT embeddings, but links papers that are near each other in the
original embedding space (no UMAP, no HDBSCAN):

- each embedding is scaled to length 1, so a dot product is a cosine similarity;
- two papers are linked when each is among the other's k nearest neighbours and, if
  asked, their similarity is at least a percentile of the similarity between randomly
  chosen pairs of different papers;
- papers connected through links form one group (any size from 2); papers without
  links get -1;
- groups are named exactly as B3 names its topics (same text, vectoriser, c-TF-IDF and
  number of phrases), by giving BERTopic the groups as fixed labels;
- the ranked list takes the groups' topic words round by round: the first word of every
  group, then the second, and so on (within a round by c-TF-IDF weight);
- each group's centre (the average of its length-1 embeddings) is compared with the
  centres of B2's topics, computed in the same way; this distance is reported in
  groups.csv for information only and does not change the order.

scripts/06_extract_own.py reads the inputs and writes the outputs.
"""

import re
import unicodedata

import numpy as np
import pandas as pd

from src.topic_words import OUTLIER_TOPIC, make_vectorizer, set_seeds, topic_words_of

NO_GROUP = -1
SIZE_BINS = (("2", 2, 2), ("3", 3, 3), ("4", 4, 4), ("5-9", 5, 9), ("10+", 10, None))


# ---------------------------------------------------------------------------
# Copies of the same paper
# ---------------------------------------------------------------------------

def comparable_text(text):
    """Lowercase, punctuation removed (every Unicode punctuation character), spaces joined."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


def find_copies(papers):
    """Copies among papers (columns doc_id, title, abstract), in the given order.

    Two papers are copies only if both the title and the abstract match after
    comparable_text, and neither is empty. The first paper of a set is kept.
    Returns (copy_of, to_check):
        copy_of   {doc_id of a removed copy: doc_id of the kept paper}
        to_check  DataFrame of papers whose title matches another paper's title while
                  at least one of them has no abstract (not merged; listed for checking)
    """
    titles = [comparable_text(title) for title in papers["title"]]
    abstracts = [comparable_text(abstract) for abstract in papers["abstract"]]
    kept_by_text, copy_of = {}, {}
    for doc_id, title, abstract in zip(papers["doc_id"], titles, abstracts):
        if not title or not abstract:
            continue
        key = (title, abstract)
        if key in kept_by_text:
            copy_of[doc_id] = kept_by_text[key]
        else:
            kept_by_text[key] = doc_id

    table = pd.DataFrame({"doc_id": papers["doc_id"].to_numpy(), "title": papers["title"].to_numpy(),
                          "title_compared": titles, "has_abstract": [bool(abstract) for abstract in abstracts]})
    table = table[table["title_compared"] != ""]
    shared = table[table.duplicated("title_compared", keep=False)]
    flagged = shared.groupby("title_compared")["has_abstract"].transform(lambda values: not values.all())
    to_check = shared[flagged.astype(bool)].sort_values(["title_compared", "doc_id"]).reset_index(drop=True)
    return copy_of, to_check


# ---------------------------------------------------------------------------
# Links between papers
# ---------------------------------------------------------------------------

def unit_length(embeddings):
    """Each row scaled to length 1 (rows of zeros stay zero)."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    lengths = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.where(lengths == 0, 1, lengths)


def nearest_neighbours(unit, k, block_size=1024):
    """The k nearest papers of every paper by cosine similarity, not counting the paper
    itself, most similar first. Works in blocks of rows, so the full similarity matrix is
    never held in memory. Returns (indices, similarities), both of shape (papers, k)."""
    n = len(unit)
    k = min(k, n - 1)
    indices = np.zeros((n, k), dtype=np.int64)
    similarities = np.zeros((n, k), dtype=np.float32)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        block = unit[start:stop] @ unit.T
        block[np.arange(stop - start), np.arange(start, stop)] = -np.inf     # never the paper itself
        top = np.argpartition(-block, k - 1, axis=1)[:, :k]
        top_values = np.take_along_axis(block, top, axis=1)
        order = np.argsort(-top_values, axis=1, kind="stable")
        indices[start:stop] = np.take_along_axis(top, order, axis=1)
        similarities[start:stop] = np.take_along_axis(top_values, order, axis=1)
    return indices, similarities


def random_pair_threshold(unit, percentile, n_pairs, seed, block_size=100_000):
    """The given percentile of the cosine similarity between pairs of different papers.

    If there are no more than n_pairs possible pairs, all of them are used; otherwise
    n_pairs pairs are drawn with the seed, and a paper is never paired with itself.
    Returns (threshold, number of pairs used)."""
    n = len(unit)
    possible = n * (n - 1) // 2
    if possible == 0:
        return float("nan"), 0
    if possible <= n_pairs:
        first, second = np.triu_indices(n, k=1)
    else:
        rng = np.random.default_rng(seed)
        first = rng.integers(0, n, n_pairs)
        second = (first + rng.integers(1, n, n_pairs)) % n                    # never the same paper
    values = np.concatenate([np.einsum("ij,ij->i", unit[first[i:i + block_size]], unit[second[i:i + block_size]])
                             for i in range(0, len(first), block_size)])
    return float(np.percentile(values, percentile)), len(values)


def mutual_links(indices, similarities, k, min_similarity=None):
    """Pairs (i, j), i < j, where each paper is among the other's k nearest and, when
    min_similarity is given, their similarity is at least min_similarity."""
    n = len(indices)
    first = np.repeat(np.arange(n), k)
    second = indices[:, :k].ravel()
    values = similarities[:, :k].ravel()
    codes = np.minimum(first, second) * n + np.maximum(first, second)
    pair_codes, counts = np.unique(codes, return_counts=True)
    mutual = pair_codes[counts == 2]                       # listed from both sides
    if min_similarity is not None:
        value_of = dict(zip(codes, values))
        mutual = np.array([code for code in mutual if value_of[code] >= min_similarity], dtype=np.int64)
    return np.column_stack([mutual // n, mutual % n]) if len(mutual) else np.zeros((0, 2), dtype=np.int64)


def link_groups(n, links):
    """Papers connected through links, directly or through other papers, form one group.
    Returns one group number per paper (0, 1, ...; larger groups first) and -1 for
    papers without links."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    labels = np.full(n, NO_GROUP, dtype=np.int64)
    if len(links) == 0:
        return labels
    graph = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(n, n))
    _, components = connected_components(graph, directed=False)
    linked = np.zeros(n, dtype=bool)
    linked[links.ravel()] = True
    sizes = pd.Series(components[linked]).value_counts()
    order = sorted(sizes.index, key=lambda component: (-sizes[component], component))
    number_of = {component: number for number, component in enumerate(order)}
    labels[linked] = [number_of[component] for component in components[linked]]
    return labels


def group_size_row(labels):
    """Counts for one grouping: groups by size, total, largest group, its share of the
    papers and the share of papers without a group."""
    n = len(labels)
    sizes = pd.Series(labels[labels != NO_GROUP]).value_counts()
    row = {}
    for name, low, high in SIZE_BINS:
        in_bin = sizes >= low if high is None else (sizes >= low) & (sizes <= high)
        row[f"groups_{name}"] = int(in_bin.sum())
    largest = int(sizes.max()) if len(sizes) else 0
    row.update({"groups": int(len(sizes)), "largest_group": largest,
                "largest_share": largest / n if n else float("nan"),
                "share_without_group": float((labels == NO_GROUP).mean()) if n else float("nan")})
    return row


# ---------------------------------------------------------------------------
# Names, the ranked list and distances
# ---------------------------------------------------------------------------

def name_groups(token_streams, labels, unit, settings, seed):
    """Name the groups exactly as B3 names its topics: one BERTopic model with the same
    vectoriser, c-TF-IDF and top_n_words, given the groups as fixed labels (BERTopic's
    manual mode: no UMAP and no HDBSCAN). Papers without a group are BERTopic's outlier
    class -1, as in B3. BERTopic numbers the groups again by size.

    Returns (group per paper as BERTopic numbers them, topic words: topic, rank, phrase, weight)."""
    from bertopic import BERTopic
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

    set_seeds(seed)
    topic_model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster(),
                           vectorizer_model=make_vectorizer(settings), top_n_words=settings["top_n_words"],
                           calculate_probabilities=False)
    topics, _ = topic_model.fit_transform(token_streams, unit, y=np.asarray(labels))
    topics = np.array([int(topic) for topic in topics])
    return topics, topic_words_of(topic_model, topics, token_streams, settings)


def centres(unit, labels):
    """{group: average of the length-1 embeddings of its papers}, without -1."""
    return {int(group): unit[labels == group].mean(axis=0) for group in np.unique(labels) if group != OUTLIER_TOPIC}


def distance_to_nearest(group_centres, other_centres):
    """For each group: the cosine distance from its centre to the nearest of other_centres,
    and that centre's key. Returns a DataFrame with columns group, distance, nearest_topic."""
    keys = list(other_centres)
    others = unit_length(np.vstack([other_centres[key] for key in keys]))
    rows = []
    for group, centre in group_centres.items():
        similarity = others @ unit_length(centre[None, :])[0]
        best = int(np.argmax(similarity))
        rows.append({"group": group, "distance": float(1 - similarity[best]), "nearest_topic": keys[best]})
    return pd.DataFrame(rows, columns=["group", "distance", "nearest_topic"])


def ranked_list(topic_words):
    """The ranked phrase list, taken round by round: the first topic word (highest c-TF-IDF)
    of every group, then the second of every group, and so on. Within a round, phrases are
    sorted by c-TF-IDF weight, highest first. A phrase that appears more than once keeps its
    first position. Returns phrase, score; the score falls with each position, so later
    stages, which sort by score, keep this order."""
    if topic_words.empty:
        return pd.DataFrame({"phrase": pd.Series(dtype=str), "score": pd.Series(dtype=float)})
    ordered = (topic_words.sort_values(["rank", "weight", "topic"], ascending=[True, False, True])
                          .drop_duplicates("phrase"))
    return pd.DataFrame({"phrase": ordered["phrase"].to_numpy(),
                         "score": np.arange(len(ordered), 0, -1, dtype=float)})


def random_groups(sizes, n, seed):
    """Groups of the given sizes, filled with papers drawn at random (each paper at most
    once); the other papers get -1."""
    labels = np.full(n, NO_GROUP, dtype=np.int64)
    drawn = np.random.default_rng(seed).permutation(n)
    start = 0
    for group, size in enumerate(sizes):
        labels[drawn[start:start + size]] = group
        start += size
    return labels
