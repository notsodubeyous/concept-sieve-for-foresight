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
   abstracts) and common late (more than 50). This is the checklist. No method takes part.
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
| E1 | own method, not designed yet (placeholder) | 06_extract_own.py |

Stage 05 now builds the checklist. KeyBERT, the earlier BERTopic-plus-noun-phrases method
and RAKE (B1) were dropped. Their scripts are kept in `archive/` (`05_extract_keybert.py`,
`04_extract_rake.py` and its test), which pytest does not read (`pytest.ini`), and their old
outputs are in `data/archive_old_methods/` (RAKE's in `rake_B1/`). The other scripts keep
their numbers, so there is no stage 04.

### B2 and B3

- B2 fits one BERTopic model on all papers. Its candidates are the top 10 words of
  each topic, without the outlier topic -1. It uses BERTopic's default minimum topic
  size (`bertopic.b2.hdbscan.min_cluster_size: 10`, `min_samples: null`), but
  SciTBERT-2015-CI (`gebhart/scitbert-2015-ci`) is not BERTopic's default language model.
  It was trained only on text dated up to 2015 (Gebhart and Funk, 2026), so it has not
  seen the late window. Dates are publication years for papers and crawl years for web text.
- B3 is adapted from Gîrbacia, Bădără, Pelican and Popovici (2026), who grouped their
  outliers again as a check. B3 sees only the papers B2 left in topic -1: their rows
  are taken from the cached embeddings and a new, separate model (new UMAP, HDBSCAN
  and topic words) is fitted on them. Its candidates are the top 10 words of each new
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
python scripts/06_extract_own.py              # E1, once it exists
python scripts/08_cleanup.py
python scripts/09_mentions.py
python scripts/10_frequency.py
python scripts/11_compare.py
python scripts/12_evaluate.py
python scripts/13_absorption.py               # after stage 08; does not need 09 to 12
```

- Build the checklist on the full corpus (`sample_size: null`). In a small sample hardly any
  phrase reaches 50 late abstracts, and "rare" does not mean the same.
- Every script skips its work if its output already exists; add `--force` to redo it.
- Stages 08 to 12 accept `--methods`, for example `--methods E1`, so a method can be
  added later without rerunning the others.
- Missing lists: with the default methods, only E1 (`methods.optional`) may be missing; it
  is skipped with a log message. A missing B2 or B3 list stops the stage with an error
  that names the file and the script to run. An empty B3 list is allowed and gives a
  warning. With `--methods`, only the selected methods are checked, and each must exist.
- Each script logs its settings, row counts and running time to `logs/` and the console.

Tests: `pytest` (only `tests/` is read; `archive/` is not)

## Stages and outputs

| Stage | Output |
|-------|--------|
| 01 collect | `data/raw/works_raw_<run>.jsonl.gz` raw OpenAlex records (full runs also keep `data/raw/parts/`) |
| 02 prepare | `data/interim/works_<run>.parquet` (English works only, `text.language_filter`; counts per excluded document type are logged, `document_types`) id, title, year, period, abstract, text (title + ". " + abstract when `text.use_title` is true, with LaTeX, URLs, email addresses and "%%%%" section separators replaced by spaces and dashes turned into hyphens; same length as text_original), text_original, abstract_start (offset of the abstract in text), title_recased (ALL CAPS and Title Case titles recased for spaCy only, see `src/recase.py`), topics, referenced works, found_by, matched_keywords |
| 03 nlp | sentences, word-form counts, abbreviation definitions in `data/interim/` |
| 05 checklist | `data/interim/checklist_tags_<late run>.parquet` (+ .json; doc_id, one spaCy tag per word); `data/processed/checklist_<run>.parquet` (phrase, early_abstracts, late_abstracts, growth); `outputs/tables/checklist_<run>/` checklist.csv, dropped.csv (with reasons), sizes.csv (checklist size for other cut-offs) |
| 06-07 extract | `data/interim/candidates_raw_<method>_<run>.parquet` (phrase, score) |
| 07 BERTopic (B2, B3) | `data/interim/bertopic_doc_topics_<B2 or B3>_<run>.parquet` (doc_id, topic), `bertopic_topic_words_<B2 or B3>_<run>.parquet` (topic, rank, phrase, weight), `embeddings_<run>.npy` and `.json` |
| 08 clean-up | `data/processed/candidates_clean_<method>_<run>.parquet` (phrase, score, n_variants) |
| 09 mentions | `data/processed/mentions_<method>_<run>.parquet` (phrase, doc_id, sentence_index, period, section (title or abstract), start_char, end_char, matched_text, method) |
| 10 frequency | `data/processed/frequency_<method>_<run>.parquet`, `outputs/tables/frequency_bands_<run>.csv` |
| 11 compare | `outputs/tables/compare_<run>/` Jaccard tables and unique phrases per list size |
| 12 evaluate | `outputs/tables/evaluate_<run>/` results, results_by_early_count, loose (loose match), phrases (which method lists which checklist phrase, exactly and loosely) |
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
  Every dropped phrase and its reason is in dropped.csv. Settle these settings before looking
  at any method's result.
- There are no handwritten word lists of general academic wording. The grammar rule already
  excludes unfinished phrases ("results show", "satellite based"), and general wording is
  expected to appear in more than 5 early abstracts, so the early limit removes it.
- The main result is `share_found`: the share of the checklist that a method lists by exact
  match (equal match keys).
- B2 and B3 are used whole, because BERTopic ranks words within a topic and not across
  topics. E1 is cut to the size of B2 and to the size of B3, and is also reported at
  `evaluate.extra_list_sizes`. Rows named 'whole list' have different sizes and must not be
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
- `bertopic.embedding_model` (SciTBERT-2015-CI), `bertopic.top_n_words` (10) and the word
  counter (`bertopic.vectorizer`) for B2 and B3.
- `bertopic.b2.hdbscan` (min_cluster_size 10, min_samples null) for B2.
- `bertopic.b3.hdbscan` (min_cluster_size 5, min_samples 1) and `bertopic.b3.min_papers`
  (20) for B3.

## Adding E1 later

1. Write `extract_candidates` in `src/own_method.py` (the interface is described there).
2. `python scripts/06_extract_own.py`
3. `python scripts/08_cleanup.py --methods E1`, then 09 and 10 with `--methods E1`.
4. `python scripts/11_compare.py` and `python scripts/12_evaluate.py` (E1 is in
   `methods.default` and is included once its list exists).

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
