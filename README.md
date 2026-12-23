# concept-sieve

Candidate extraction from the titles and abstracts of scientific papers on space.

Hypothesis: topic modelling absorbs rare concepts that later grow. The project compares
standard BERTopic (B2), BERTopic on B2's outlier papers (B3) and an own method (E1) on how
many rare early concepts that later became common each one lists, and checks where B2
puts the concepts it misses (stage 13). It only produces candidate phrases and their
mentions; it does not detect emergence or measure novelty, growth or coherence.

## Design: two windows

| Window | Years | Used for |
|--------|-------|----------|
| early | 2010-2015 | read by every method |
| late | 2020-2025 | only counted, to see which phrases became common |

1. Stage 05 counts phrases in both windows and keeps those that were rare early (1 to 5
   abstracts) and common late (more than 30). This is the checklist. No method takes part.
2. Every method extracts candidates from the early window only.
3. Stage 12 measures how many checklist phrases each method had already listed.
4. Stage 13 labels each checklist phrase by where B2 put its early papers (see below).

2016-2019 is not used. The windows are set under `windows` in config.yaml, and every file
name starts with its window (`works_early_full.parquet`). Files from before this design
have no window in their name and are not read any more.

Methods

| Code | Method | Script |
|------|--------|--------|
| B2 | standard BERTopic topic words: one model on all papers | 07_bertopic.py |
| B3 | a new BERTopic model on the papers B2 left as outliers (topic -1) | 07_bertopic.py |
| E1 | small groups of B2's outlier papers, linked in the original embedding space and named as B3 names its topics | 06_extract_own.py (runs after 07) |

Stage 05 now builds the checklist. KeyBERT, the earlier BERTopic-plus-noun-phrases method
and RAKE (B1) were dropped. Their code is kept in `archive/`, which pytest does not read
(`pytest.ini`), and their old outputs are in `data/archive_old_methods/` (RAKE's in
`rake_B1/`). The other scripts keep their numbers, so there is no stage 04. The archived
KeyBERT code (`05_extract_keybert.py`) needs a local SciBERT copy in
`models/scibert_scivocab_uncased`, which was deleted; `archive/convert_scibert.py` would
have to download and convert it again before that code could run.

### B2 and B3

- B2 fits one BERTopic model on all papers. Its candidates are the topic words of
  each topic (see "Topic words" below), without the outlier topic -1. It uses BERTopic's default minimum topic
  size (`bertopic.b2.hdbscan.min_cluster_size: 10`, `min_samples: null`), but
  SciTBERT-2015-CI (`gebhart/scitbert-2015-ci`) is not BERTopic's default language model.
  It was trained only on text dated up to 2015 (Gebhart and Funk, 2026), so it has not
  seen the late window. Dates are publication years for papers and crawl years for web text.
- B3 is adapted from Gîrbacia, Bădără, Pelican and Popovici (2026), who grouped their
  outliers again as a check. B3 sees only the papers B2 left in topic -1: their rows
  are taken from the cached embeddings and a new, separate model (new UMAP, HDBSCAN
  and topic words) is fitted on them. Its candidates are the topic words of each new
  topic, again without topic -1. B3 is its own list and is never merged with B2. With
  fewer than `bertopic.b3.min_papers` (20) outlier papers, B3 is an empty list and the
  log shows a warning.
- B3's HDBSCAN settings come from published studies: `min_cluster_size: 5` as in Zve,
  Bourgne and Ganascia (2026), and `min_samples: 1` as in Boutaleb, Picault and
  Grosjean (2024). No single study uses this exact combination, so B3 is described
  as adapted from these studies.
- Both B2 and B3 use the same language model and share every other setting (UMAP, word counter,
  number of topic words, seed). Topic words come from our own word-run counter
  (1 to 4 word n-grams from runs with no word from `stopwords.txt` and no punctuation inside,
  `src/text.py` `word_run_ngrams`), which differs from BERTopic's default word
  counter: every topic word then appears word for word in the text, so mention
  finding can locate it.
- The embeddings are cached in `data/interim/embeddings_<run>.npy` with a record
  (`embeddings_<run>.json`) of the document ids in order, the model,
  `bertopic.embedding_input` and `bertopic.max_seq_length`. The cache is reused only when
  all four match.
  `--force` reruns the topic models but keeps valid embeddings; `--force-embeddings`
  also recomputes them.


### Topic words (B2, B3, E1 and E1_random)

All four use the same code (`src/topic_words.py` topic_words_of). For each topic or group:

1. Take the top `bertopic.top_n_words` (30) n-grams by c-TF-IDF.
2. Drop an n-gram when a longer n-gram of the same 30 contains it and accounts for at least
   `bertopic.contained_min_share` (80%) of its occurrences in all papers given to that model
   ("debris" is dropped when "space debris" holds 80% of its occurrences). Occurrences are
   counted with the same word counter and the same text clean-up that BERTopic uses.
3. Keep the first `bertopic.keep_words` (10) that remain, still in c-TF-IDF order.

## Folder structure

| Folder | Contents |
|--------|----------|
| `scripts/` | the pipeline stages, numbered in run order (01 to 13, no 04) |
| `src/` | shared code used by the scripts (settings, input and output, text handling, checklist, matching, evaluation) |
| `tests/` | pytest tests for the current code |
| `notebooks/` | `explore_methods.ipynb`, which reads saved outputs and changes nothing |
| `archive/` | dropped code (RAKE, KeyBERT, the SciBERT converter, an old copy of the notebook); not run, not tested |
| `data/` | `raw/` downloads, `interim/` prepared data and method output, `processed/` cleaned lists and counts, `archive_old_methods/` (not in git) |
| `outputs/tables/` | result tables from stages 05 and 10 to 13 |
| `logs/` | one log per script run (not in git) |

Settings are in `config.yaml`, the corpus in `topics.txt` and `keywords.txt`, the shared
stopword list in `stopwords.txt`, and the OpenAlex email and key in `.env` (not in git).

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env        # then fill in OPENALEX_MAILTO and OPENALEX_API_KEY
```

Add OpenAlex topic ids to `topics.txt` (one per line). `keywords.txt` can hold search
phrases, but every line in it is commented out (see below). All other settings are in `config.yaml`. Settings marked `OPEN`
there are placeholders that still need a decision.

## Paper selection (stage 01)

- Works are selected by topics only: every line of `keywords.txt` is commented out.
  Choosing keywords with today's knowledge could favour concepts that later became
  established. OpenAlex assigns topics retrospectively, so some present-day influence
  remains.
- No keywords were used: stage 01 ran only the topic query for both windows.
- 24 OpenAlex topics were downloaded for the early window (2010-2015) and filtered to 18
  in stage 02 (`excluded_topics` in `config.yaml`). The late window (2020-2025) was
  downloaded with the 18 topics directly. Both windows therefore use the same 18 topics.
  The six removed topics study distant stars, galaxies and black holes, which fall outside
  the space sector and the Solar System. Stage 02 drops every work whose primary topic is
  in `excluded_topics`, also works found by keyword, keeps works with no primary topic, and
  logs the counts. The raw downloads are unchanged.
- Warning: `topics.txt` now lists 18 topics, while the early download was made with 24.
  Running stage 01 again for the early window may therefore download it again.
- Topics (`topics.txt`) match a work's primary topic (`openalex.topic_match: primary`).
- Keywords (`keywords.txt`), when any are given, are searched as exact phrases in titles and abstracts
  (`title_and_abstract.search.exact`).
- With `keyword_mode: union`, stage 01 runs two queries that do not overlap: the
  topic query, and a keyword query that leaves out works whose primary topic is
  in `topics.txt`, so it returns only papers the topics miss.
- Every query keeps only the work types in `openalex.work_types`, English works
  with an abstract, and leaves out the sources in `openalex.exclude_sources`
  (the NASA STI Repository, whose old reports carry wrong years).
- Trial run: `sample_size` is split between the two queries in proportion to their
  sizes. With `topic_match: any` the queries can overlap and the sample is not
  proportional; the log says so.
- Full run: each query is downloaded year by year into `data/raw/parts/`, and each
  part is saved with its filter as soon as it is complete. If OpenAlex reports that
  the daily budget is used up, the script stops with a message (the budget refills
  at midnight UTC); run it again later and finished parts are skipped. A part whose
  filter has changed is downloaded again; `--force` downloads all parts again.
- Requests are paced at one per second (`pause_seconds: 1.0`), because filters with
  more than 10 topic ids are limited to 1 request per second.

Stage 02 records where each paper came from: `found_by` is `topic` (primary topic
in `topics.txt`), `keyword` (no topic match) or `both` (topic match and a keyword in
the title or abstract), and `matched_keywords` lists the keywords found (whole words,
case ignored, hyphens and spaces treated as equal).

## Running

Run the stages in order. `project.sample_size` in config.yaml runs everything on a
small random subset first; set it to `null` for the full corpus. Sample and full
runs write to different file names.

```
python scripts/01_collect.py --window early
python scripts/01_collect.py --window late
python scripts/02_prepare.py --window early
python scripts/02_prepare.py --window late
python scripts/03_nlp.py                      # early window; the late one does not need it
python scripts/05_checklist.py                # before any method
python scripts/07_bertopic.py                 # B2 and B3
python scripts/06_extract_own.py              # E1 and its random lists; needs stage 07
python scripts/08_cleanup.py
python scripts/09_mentions.py
python scripts/10_frequency.py
python scripts/11_compare.py
python scripts/12_evaluate.py
python scripts/13_absorption.py               # after stage 08; does not need 09 to 12
```

- Build the checklist on the full corpus (`sample_size: null`). In a small sample hardly any
  phrase reaches 31 late abstracts, and "rare" does not mean the same.
- Every script skips its work if its output already exists; add `--force` to redo it.
- Stages 08 to 12 accept `--methods`, for example `--methods E1`, so a method can be
  added later without rerunning the others. `E1_random` stands for E1's 20 random lists;
  only stages 08 and 12 read them, and stages 09 to 11 leave them out.
- Missing lists: with the default methods, only E1 and E1_random (`methods.optional`) may
  be missing; they are skipped with a log message. A missing B2 or B3 list stops the stage with an error
  that names the file and the script to run. An empty B3 list is allowed and gives a
  warning. With `--methods`, only the selected methods are checked, and each must exist.
- Each script logs its settings, row counts and running time to `logs/` and the console.
- Stage 07 embeds on the device in `bertopic.device` (`cpu`, or `mps` on an Apple
  silicon Mac) with `bertopic.batch_size` papers at a time.

Tests: `pytest` (only `tests/` is read; `archive/` is not)

## Stages and outputs

| Stage | Output |
|-------|--------|
| 01 collect | `data/raw/works_raw_<run>.jsonl.gz` raw OpenAlex records (full runs also keep `data/raw/parts/`) |
| 02 prepare | `data/interim/works_<run>.parquet` (English works only, `text.language_filter`; counts per excluded document type are logged, `document_types`) id, title, year, period, abstract, text (title + ". " + abstract when `text.use_title` is true, with LaTeX, URLs, email addresses and "%%%%" section separators replaced by spaces and dashes turned into hyphens; same length as text_original), text_original, abstract_start (offset of the abstract in text), title_recased (ALL CAPS and Title Case titles recased for spaCy only, see `src/recase.py`), topics, referenced works, found_by, matched_keywords |
| 03 nlp | sentences, word-form counts, abbreviation definitions in `data/interim/` |
| 05 checklist | `data/interim/checklist_tags_<late run>.parquet` (+ .json; doc_id, one spaCy tag per word); `data/processed/checklist_<run>.parquet` (phrase, early_abstracts, late_abstracts, growth); `outputs/tables/checklist_<run>/` checklist.csv, dropped.csv (with reasons), sizes.csv (checklist size for other cut-offs) |
| 06-07 extract | `data/interim/candidates_raw_<method>_<run>.parquet` (phrase, score) |
| 06 E1 | `candidates_raw_E1_random_<01 to 20>_<run>.parquet`; `data/interim/e1_doc_groups_<run>.parquet` (doc_id, group, copy_of); `outputs/tables/e1_<run>/` groups.csv (group, size, distance, nearest_b2_topic, phrases, doc_ids, titles; distance for information only), k_sweep.csv (group sizes for k 2, 3, 5 and 10, with and without the minimum similarity), possible_copies.csv |
| 07 BERTopic (B2, B3) | `data/interim/bertopic_doc_topics_<B2 or B3>_<run>.parquet` (doc_id, topic), `bertopic_topic_words_<B2 or B3>_<run>.parquet` (topic, rank, phrase, weight), `embeddings_<run>.npy` and `.json` |
| 08 clean-up | `data/processed/candidates_clean_<method>_<run>.parquet` (phrase, score, n_variants) |
| 09 mentions | `data/processed/mentions_<method>_<run>.parquet` (phrase, doc_id, sentence_index, period, section (title or abstract), start_char, end_char, matched_text, method) |
| 10 frequency | `data/processed/frequency_<method>_<run>.parquet`, `outputs/tables/frequency_bands_<run>.csv` |
| 11 compare | `outputs/tables/compare_<run>/` Jaccard tables and unique phrases per list size |
| 12 evaluate | `outputs/tables/evaluate_<run>/` results, results_by_early_count, loose (loose match), phrases (which method lists which checklist phrase, exactly and loosely), results_random_lists (each random list), results_late_min51 (only checklist phrases in more than 50 late abstracts) |
| 13 absorption | `outputs/tables/absorption_<run>/` phrases.csv (one row per checklist phrase: label, early paper ids, their B2 topics and topic sizes, in_B3, B2_loose), labels.csv, outliers.csv |

`<run>` is the window plus the sample or `full`, for example `early_full`.

## Evaluation (stages 05 and 12)

- A checklist phrase is a noun phrase of 1 to 4 adjacent words: adjectives and nouns
  ending in a noun (spaCy tags JJ, JJR, JJS, NN, NNS, NNP, NNPS; the last word NN, NNS, NNP
  or NNPS; `checklist.noun_phrase_tags`, `checklist.last_word_tags`), adapted from Justeson
  and Katz (1995) without their pattern for prepositions. Every part of a longer run that
  fits is collected ("active debris removal" also gives "debris removal", "active debris",
  "debris" and "removal"). No phrase holds a word from `stopwords.txt`, crosses punctuation or
  crosses from title to abstract. BERTopic's word counter and the checklist use this
  same stopword list.
- Only step 1 (collecting phrases from the late papers) uses the tags. Counting in both
  windows works as before. Each late paper is tagged once with `nlp.spacy_model`, with the
  recased title as in stage 03, loading only `checklist.tagger_components`. spaCy and our
  tokenizer split words differently (spaCy splits "on-orbit" into "On", "-", "orbit"), so
  each of our words takes the tag of the spaCy token that holds its last character. The
  tags are saved in `data/interim/checklist_tags_<late run>.parquet` with a record of the
  tagged texts (recased titles included), the spaCy model and its version; they are
  reused while all of these match. `--force` reruns the checklist with valid saved tags;
  `--force-tags` also tags again.
- `stopwords.txt` is the scikit-learn and spaCy English lists combined, minus content words
  and short words that block real terms (system, thin, de, re, co, un, ca and others; the
  file header lists them all). Number words stay in the list.
- A single word is kept only if it is rare in everyday English: its Zipf frequency in the
  wordfreq package, looked up in lower case in its normalised form ("exoplanet", "jwst"),
  must be below `checklist.single_word_max_zipf` (3.0). This applies to the checklist only,
  never to a method's list.
- Dropped: common single words (reason "common English word"), phrases that fail the shared
  phrase filter, and pieces of longer checklist phrases (a single word can be such a piece).
  After these filters, the boilerplate rule: for each phrase, the 2 words before and the 2
  words after its first mention in each late abstract are taken
  (`checklist.boilerplate_context_words`), and the phrase is dropped when
  `checklist.boilerplate_min_share` (30%) or more of its late abstracts have exactly the
  same words around it (reason "boilerplate", with those words). The words are compared in
  their normalised form. Every dropped phrase and its reason is in dropped.csv. Settle these settings before looking
  at any method's result.
- There are no handwritten word lists of general academic wording. The grammar rule already
  excludes unfinished phrases ("results show", "satellite based"), and general wording is
  expected to appear in more than 5 early abstracts, so the early limit removes it.
- The main result is `share_found`: the share of the checklist that a method lists by exact
  match (equal match keys). The checklist needs more than 30 late abstracts
  (`checklist.late_min_abstracts: 31`); stage 12 also writes the results for only the
  phrases in more than 50 late abstracts (`evaluate.common_late_min_abstracts: 51`) to
  `results_late_min51_<methods>.csv`.
- B2 and B3 are used whole, because BERTopic ranks words within a topic and not across
  topics. E1 and each random list are cut to the size of B2 and to the size of B3, and are
  also reported at `evaluate.extra_list_sizes`. A list shorter than B2's or B3's size is
  used whole, with a warning; `phrases_in_list` shows its actual size next to
  `target_size`. The 20 random lists appear as one row per size (method `E1_random`):
  their mean, the standard deviation (columns ending in `_sd`) and the number of lists. Rows named 'whole list' have different sizes and must not be
  compared with each other.
- When a cut falls inside a group of phrases with the same score, the average over all ways
  of breaking the tie is reported.
- Loose match, reported next to the exact match (`loose_<methods>.csv`). A checklist phrase
  counts if (a) it matches exactly, (b) its words appear together and in order inside a
  longer listed phrase ("light pollution" inside "satellite light pollution"), or (c), for
  B2 and B3 only (`evaluate.loose_match_topic_methods`), all its words appear among the words
  of one topic's top words. Whole normalised words are compared, so "ion" does not match
  "ionosphere"; topic words are normalised as in stage 08. Each phrase is counted once, in
  the order a, b, c, and the table shows how many come from each (`from_exact`,
  `from_inside`, `from_topic`), because E1 cannot use (c). Match (c) is generous: the words
  may come from different phrases of the same topic, so it is an upper estimate. Results are
  split into single words and phrases of two or more words (`evaluate.word_groups`). For a cut list, a phrase
  tied at the cut takes the largest of its chances from a, b and c, which makes the loose
  value a cautious estimate; this affects only lists that are cut, so never B2 or B3.

## Absorption check (stage 13)

Run after stage 08. For each checklist phrase, stage 13 finds the early papers that contain
it, with the same counting code as stage 05 (the count must equal `early_abstracts`, or the
stage stops with an error), and the B2 topic of each paper. Each phrase gets exactly one
label:

| Label | Definition |
|-------|------------|
| kept | the phrase is in B2's list (exact match, as in stage 12) |
| absorbed | not kept, and all its early papers are in B2 topics |
| set aside | not kept, and all its early papers are B2 outliers (topic -1) |
| mixed | not kept, with papers in both |

For every phrase that is not kept it records whether B3 lists it, and for every phrase
whether B2 has it by loose match. `labels.csv` gives the number and share of phrases per
label; `outliers.csv` gives the share of all early papers that are B2 outliers, as a point
of comparison. Only saved topic assignments, topic words and cleaned lists are read:
BERTopic is not run again. No method reads this stage's output or the checklist.
- Limits: the checklist covers only phrases that became common, some of them are ordinary
  expressions and not concepts, and the result says nothing about how many poor phrases a
  method lists. Tagging errors can add or lose phrases. Phrases with a participle, such as
  "distributed aperture", may be missed. Some general noun phrases may remain. Concepts that are also everyday words (such as "congestion") are missed.
  Issues without a fixed phrase cannot be found. Phrases with a number word, such as
  "three body problem" and "first light", are missed because number words are stopwords.

## Known properties of the methods

- Ties in every ranking (each method's candidate list, the clean-up and the
  comparison) are broken in a random order drawn with `project.seed`, not
  alphabetically (`src/text.py`, `rank_phrases`).
- Clean-up (stage 08) replaces a short form by its full form across the corpus only
  when the corpus mostly writes that word as an abbreviation, the definitions agree
  (`abbreviation_full_form_min_share`) and at least
  `abbreviation_min_defining_papers` (2) different papers use that full form. Inside
  a paper that defines a short form, only occurrences with two or more capital
  letters count as mentions of the full form.
- A plural becomes singular only if the singular occurs at least
  `singular_min_share` (5%) as often as the plural, so "mars" does not become "mar".

## Settings to report

These settings change what a method can find and should be stated with any result:

- The shared `stopwords.txt` for B2, B3 and the checklist.
- `windows`, and everything under `checklist` and `evaluate`.
- `bertopic.embedding_model` (SciTBERT-2015-CI), `bertopic.top_n_words` (30),
  `bertopic.contained_min_share` (0.8), `bertopic.keep_words` (10) and the word
  counter (`bertopic.vectorizer`) for B2 and B3.
- `bertopic.b2.hdbscan` (min_cluster_size 10, min_samples null) for B2.
- `bertopic.b3.hdbscan` (min_cluster_size 5, min_samples 1) and `bertopic.b3.min_papers`
  (20) for B3.
- `own_method` for E1: `k` (3; the k = 5 run is kept in `data/archive_k5_run/`), `similarity_percentile` (95), `random_pairs`, the seeds and
  `random_seeds` (20 random lists).

## E1 (stage 06)

E1 looks for small groups of papers among the ones B2 left as outliers. B3 regroups the
same papers with UMAP and HDBSCAN; E1 links papers that are near each other in the
original embedding space. It needs B2's results, so stage 06 runs after stage 07.

1. Papers: the early-window papers B2 put in topic -1, the same set B3 receives. A missing
   B2 file stops the stage with an error.
2. Embeddings: their cached SciTBERT embeddings, matched by paper id and scaled to length 1.
3. Copies: two papers are copies only if both title and abstract match after lowercasing
   and removing punctuation. One is kept; the log shows how many were removed. Papers with
   the same title and a missing abstract are not merged and are listed in
   `possible_copies.csv`. In `e1_doc_groups`, a removed copy gets the group of the kept
   paper, but it does not count in group sizes, centres or phrases.
4. Links: two papers are linked when each is among the other's `own_method.k` (3) nearest
   papers by cosine similarity and their similarity is at least the 95th percentile of
   the similarity between random pairs of different outlier papers (100,000 pairs, or
   all pairs when there are fewer; fixed seed; the value is in the log).
5. Groups: papers connected through links, directly or through other papers, form one
   group of 2 or more papers; other papers get -1. A warning is logged when the largest
   group holds more than 10% of the outlier papers; it is not split.
6. Names: as B3 names its topics (same text, vectoriser, c-TF-IDF weighting and topic-word
   rule, see "Topic words"), by giving BERTopic the groups as fixed labels (no UMAP, no HDBSCAN). The
   shared code is in `src/topic_words.py`.
7. Ranked list, round by round: the first topic word (highest c-TF-IDF) of every group,
   then the second of every group, and so on. Within a round, phrases are sorted by
   c-TF-IDF weight. A phrase that appears more than once keeps its first position.
8. Distance, for information only: `groups.csv` shows the cosine distance from each
   group's centre to the nearest B2 topic centre (a centre is the average of the length-1
   embeddings of its papers; B2's topic -1 is left out). It does not change the order.
9. Random comparison (`E1_random`): the same number of groups with the same sizes, papers
   drawn at random from the outlier papers (each at most once), named and ordered as
   above, once for each of 20 seeds. Stage 12 scores each list and reports their mean and
   standard deviation.

With fewer than `bertopic.b3.min_papers` (20) outlier papers, E1 and the random lists are
empty and the log shows a warning, as for B3.

```
python scripts/06_extract_own.py
python scripts/08_cleanup.py                     # E1 and the random lists (default methods)
python scripts/09_mentions.py --methods E1
python scripts/10_frequency.py --methods E1
python scripts/11_compare.py
python scripts/12_evaluate.py
```

E1 may use only the early window, and no model trained on text after 2015. E1 must not
select phrases with the checklist's noun phrase rule (adjectives and nouns ending in a
noun, Justeson and Katz, 1995), because the checklist would then favour it.

## References

- Boutaleb, A., Picault, J. and Grosjean, G. (2024). BERTrend: Neural Topic
  Modeling for Emerging Trends Detection. Proceedings of the Workshop on the
  Future of Event Detection. doi:10.18653/v1/2024.futured-1.1
- Gebhart, T. and Funk, R. J. (2026). SciTBERT: A family of chronologically consistent
  language models for scientific and technological language processing. arXiv:2610.12207
- Gîrbacia, F., Bădără, G.-I., Pelican, E. and Popovici, D.-M. (2026).
  BERTopic Modeling of Thematic Structure and Evolution in Intangible Cultural
  Heritage Research (2016-2025). Applied Sciences, 16(18), 9132.
- Justeson, J. S. and Katz, S. M. (1995). Technical terminology: some linguistic
  properties and an algorithm for identification in text. Natural Language Engineering,
  1(1), 9-27.
- Zve, E., Bourgne, G. and Ganascia, J.-G. (2026). Predicting Emerging Topics
  from Outliers: A Prospective Study of Weak Signals in Embedding Space.
  arXiv:2609.29183
