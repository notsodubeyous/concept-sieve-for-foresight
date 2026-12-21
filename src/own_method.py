"""E3: own candidate extraction method. NOT DECIDED YET.

This module only fixes the interface that scripts/06_extract_own.py expects.
Experiments for the method belong in notebooks/ first.

Interface
---------
extract_candidates(works, sentences, noun_phrases, config) -> pandas.DataFrame

Inputs (all produced by stages 02 and 03):
    works         DataFrame with columns doc_id, year, period, text
    sentences     DataFrame with columns doc_id, sentence_index, start_char, end_char
    noun_phrases  DataFrame with columns doc_id, sentence_index, phrase, start_char, end_char
    config        the dict loaded from config.yaml (settings for E3 go under 'own_method')

Output:
    DataFrame with exactly two columns:
        phrase  str    candidate phrase as found in the text (clean-up happens in stage 08)
        score   float  higher = more likely a concept
    One row per phrase.
"""


def extract_candidates(works, sentences, noun_phrases, config):
    raise NotImplementedError("E3 (own method) has not been designed yet.")
