"""Stage 12: evaluation. PLACEHOLDER.

The evaluation design is not decided yet. Settings will go under 'evaluate'
in config.yaml. This stage will read the outputs of stages 08-11
(cleaned candidates, mentions, frequencies, comparison tables) and write
its results to outputs/tables and outputs/figures.

Usage (once implemented):
    python scripts/12_evaluate.py [--methods B1 B2 ...] [--force] [--config path/to/config.yaml]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_CONFIG_PATH


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", help="Methods to evaluate (default: methods.default in config).")
    parser.add_argument("--force", action="store_true", help="Run even if the outputs already exist.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    parse_args()
    raise NotImplementedError("The evaluation (stage 12) has not been designed yet.")


if __name__ == "__main__":
    main()
