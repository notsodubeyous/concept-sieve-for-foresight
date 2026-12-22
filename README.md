# concept-sieve

Candidate extraction from the titles and abstracts of scientific papers on space. The project asks whether
candidate extraction methods retain rare concepts in the scientific literature on
space better than topic modelling. It only produces candidate phrases and their
mentions; it does not detect emergence or measure novelty, growth or coherence.

Methods

| Code | Method | Script |
|------|--------|--------|
| E1 | RAKE (Rapid Automatic Keyword Extraction) plus its own grammar patterns | 04_extract_rake.py |
| E2 | KeyBERT with SciBERT | 05_extract_keybert.py |
| E3 | own method, not designed yet (placeholder) | 06_extract_own.py |
| B1 | BERTopic topic words | 07_bertopic.py |
| B2 | B1 plus noun phrases from BERTopic's outlier documents | 07_bertopic.py |

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env        # then fill in OPENALEX_MAILTO and OPENALEX_API_KEY
python tools/convert_scibert.py   # once: local safetensors copy of SciBERT for E2 (models/)
```

Add OpenAlex topic ids to `topics.txt` and search phrases to `keywords.txt`
(one per line). All other settings are in `config.yaml`. Settings marked `OPEN`
there are placeholders that still need a decision.

## Paper selection (stage 01)

- Topics (`topics.txt`) match a work's primary topic (`openalex.topic_match: primary`).
- Keywords (`keywords.txt`) are searched as exact phrases in titles and abstracts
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
python scripts/01_collect.py
python scripts/02_prepare.py
python scripts/03_nlp.py
python scripts/04_extract_rake.py
python scripts/05_extract_keybert.py
python scripts/07_bertopic.py
python scripts/08_cleanup.py
python scripts/09_mentions.py
python scripts/10_frequency.py
python scripts/11_compare.py
```

- Every script skips its work if its output already exists; add `--force` to redo it.
- Stages 08 to 12 accept `--methods`, for example `--methods E3`, so a method can be
  added later without rerunning the others.
- Each script logs its settings, row counts and running time to `logs/` and the console.

Tests: `pytest tests`

## Stages and outputs

| Stage | Output |
|-------|--------|
| 01 collect | `data/raw/works_raw_<run>.jsonl.gz` raw OpenAlex records (full runs also keep `data/raw/parts/`) |
| 02 prepare | `data/interim/works_<run>.parquet` id, title, year, period, abstract, text (title + ". " + abstract when `text.use_title` is true, with LaTeX, URLs and email addresses replaced by spaces and dashes turned into hyphens; same length as text_original), text_original, abstract_start (offset of the abstract in text), title_recased (ALL CAPS and Title Case titles recased for spaCy only, see `src/recase.py`), topics, referenced works, found_by, matched_keywords |
| 03 nlp | sentences, noun phrases, word-form counts, abbreviation definitions in `data/interim/` |
| 04-07 extract | `data/interim/candidates_raw_<method>_<run>.parquet` (phrase, score) |
| 08 clean-up | `data/processed/candidates_clean_<method>_<run>.parquet` (phrase, score, n_variants) |
| 09 mentions | `data/processed/mentions_<method>_<run>.parquet` (phrase, doc_id, sentence_index, period, section (title or abstract), start_char, end_char, matched_text, method) |
| 10 frequency | `data/processed/frequency_<method>_<run>.parquet`, `outputs/tables/frequency_bands_<run>.csv` |
| 11 compare | `outputs/tables/compare_<run>/` Jaccard tables and unique phrases per list size |
| 12 evaluate | not designed yet (placeholder) |

## Known properties of the methods

- E1 (RAKE) favours long phrases. A phrase's score is the sum of its word scores
  (degree divided by frequency within the document), so a four-word phrase that
  occurs once usually beats a shorter one, and many phrases share the top score
  (with `rake.max_words` 4 the maximum is 16). This is how RAKE is defined and is
  left unchanged. Word scores are computed from all word runs of a document,
  including runs longer than `rake.max_words`, which only limits which runs
  become candidates.
- Ties in every ranking (each method's candidate list, the clean-up and the
  comparison) are broken in a random order drawn with `project.seed`, not
  alphabetically (`src/text.py`, `rank_phrases`).
- E1 keeps hyphenated words whole during extraction ('low-ionization' is one
  word for RAKE and for the grammar patterns), so a hyphen never cuts a phrase.
  Word runs and pattern matches longer than `rake.max_words` are dropped, not cut.
  Hyphens become spaces only in stage 08, as for every other method.

## Settings to report

These settings change what a method can find and should be stated with any result:

- `keybert.top_n` (default 10): the number of phrases KeyBERT keeps per document.
  E2 can never produce more than `top_n` phrases from one abstract, so this setting
  caps the size of E2's list (at most `top_n` times the number of documents) and
  decides how many of an abstract's rarer phrases can enter it.

## Extra checks (not part of the pipeline)

`tools/compare_spacy_models.py` runs stage 03's noun-phrase extraction with two
spaCy models (default `en_core_web_sm` and `en_core_web_lg`) on 300 random works
of the current run (after stage 02) and logs how many noun phrases differ, with
20 examples. Install the second model first: `python -m spacy download en_core_web_lg`.

## Adding E3 later

1. Write `extract_candidates` in `src/own_method.py` (the interface is described there).
2. `python scripts/06_extract_own.py`
3. `python scripts/08_cleanup.py --methods E3`, then 09 and 10 with `--methods E3`.
4. `python scripts/11_compare.py --methods E1 E2 E3 B1 B2`
5. Add E3 to `methods.default` in config.yaml.
