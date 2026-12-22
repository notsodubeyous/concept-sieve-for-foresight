"""Tests for the phrase filter of stage 08. Run with: pytest tests"""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("cleanup", REPO / "scripts" / "08_cleanup.py")
cleanup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cleanup)
SETTINGS = load_config()["cleanup"]["phrase_filter"]


def keep(raw, clean=None):
    return cleanup.keep_phrase(raw, clean if clean is not None else raw, SETTINGS)


def test_keeps_ordinary_phrases():
    assert keep("space debris") and keep("3D printing") and keep("5G networks") and keep("LEO")
    assert keep("low-Earth orbit", "low Earth orbit")


def test_drops_math_and_unit_symbols():
    assert not keep("373 ± 59 mg", "373 59 mg")
    assert not keep("8 × 104 k", "8 104 k")
    assert not keep("z =", "z")
    assert not keep("240 r ⊙. conclusions", "240 r conclusion")
    assert not keep("300 – 420 km", "300 420 km")


def test_must_start_and_end_with_a_word():
    assert not keep("20 halo CMEs recorded", "20 halo CME recorded")
    assert not keep("stars chapter 5", "star chapter 5")


def test_needs_a_word_of_three_letters():
    assert not keep("π ab") and not keep("t f representation", "t f") and not keep("µm")


def test_spacing_variants_become_one_candidate():
    import pandas as pd
    from src.normalise import build_resources
    config = load_config()
    res = build_resources([("satellite", 5), ("micro", 2), ("microsatellite", 3), ("low", 2), ("ionization", 2)],
                          [], config["cleanup"])
    raw = pd.DataFrame({"phrase": ["microsatellite", "micro satellite", "micro-satellites", "low-ionization"],
                        "score": [1.0, 3.0, 2.0, 1.0]})
    clean, variants, _ = cleanup.clean_candidates(raw, res, config["cleanup"], seed=42)
    # one candidate, shown as its highest-scoring variant ('micro satellite', score 3.0); never joined
    assert sorted(clean["phrase"]) == ["low ionization", "micro satellite"]
    assert clean.set_index("phrase").loc["micro satellite", "n_variants"] == 3
    assert set(variants["phrase"]) == {"micro satellite", "low ionization"}
