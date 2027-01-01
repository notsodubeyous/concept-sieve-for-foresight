"""One-off: convert SciBERT to the safetensors format (not part of the pipeline).

allenai/scibert_scivocab_uncased ships only pytorch_model.bin in the old pickle
format. torch 2.6 and later load such files with weights_only=True by default,
which fails for this file, so E2 cannot load the model from the Hub.

This script
1. tries to load the model from safetensors files (use_safetensors=True);
2. if there are none, loads pytorch_model.bin with torch.load(weights_only=False).
   This is done only here, and only because the file comes from the official
   allenai repository; the pipeline itself never sets weights_only=False;
3. saves model and tokenizer with save_pretrained(safe_serialization=True) to the
   local folder in config keybert.model, which stage 05 then loads;
4. checks that the saved copy loads and gives the same output as the loaded model.

Settings (config.yaml):
    keybert.model_source   Hub name of the original model (allenai/scibert_scivocab_uncased)
    keybert.model          local folder to write (models/scibert_scivocab_uncased)

Usage (needs internet access to huggingface.co, run once):
    python tools/convert_scibert.py [--force] [--config path/to/config.yaml]
"""

import argparse
import inspect
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.config import DEFAULT_CONFIG_PATH, load_config, repo_path
from src.logging_setup import setup_logging

STAGE = "convert_scibert"
MAX_DIFFERENCE = 1e-5  # largest allowed output difference between the loaded and the saved model
CHECK_SENTENCE = "Active debris removal reduces the collision risk in low Earth orbit."


def legacy_weights_path(source):
    """Path of pytorch_model.bin: from a local folder, or downloaded from the Hub."""
    if os.path.isdir(source):
        return os.path.join(source, "pytorch_model.bin")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(source, "pytorch_model.bin")


def load_from_legacy_file(source, logger):
    """Build the model from its config and load the old pickle weights into it."""
    state_dict = torch.load(legacy_weights_path(source), map_location="cpu", weights_only=False)
    model = AutoModel.from_config(AutoConfig.from_pretrained(source))
    prefix = f"{model.base_model_prefix}."   # 'bert.' in a pre-training checkpoint
    renamed = {}
    for key, value in state_dict.items():
        if key.startswith(prefix):
            key = key[len(prefix):]
        key = key.replace("LayerNorm.gamma", "LayerNorm.weight").replace("LayerNorm.beta", "LayerNorm.bias")
        renamed[key] = value
    result = model.load_state_dict(renamed, strict=False)
    unused = [key for key in result.unexpected_keys if not key.startswith("cls.")]  # cls.* = pre-training heads
    logger.info("Weights loaded: %d tensors; missing %d %s; unused (not pre-training heads) %d %s",
                len(renamed), len(result.missing_keys), result.missing_keys, len(unused), unused)
    if result.missing_keys:
        raise RuntimeError(f"Weights missing from {source}: {result.missing_keys}")
    return model


def load_model(source, logger):
    try:
        model = AutoModel.from_pretrained(source, use_safetensors=True)
        logger.info("Loaded %s from safetensors files", source)
        return model
    except (OSError, ValueError) as error:
        logger.info("No safetensors files for %s (%s); loading pytorch_model.bin with weights_only=False",
                    source, str(error).splitlines()[0])
        return load_from_legacy_file(source, logger)


def save(obj, folder):
    """save_pretrained with safe_serialization=True where this transformers version accepts it
    (newer versions always write safetensors and no longer take the argument)."""
    if "safe_serialization" in inspect.signature(obj.save_pretrained).parameters:
        obj.save_pretrained(folder, safe_serialization=True)
    else:
        obj.save_pretrained(folder)


def embed(model, tokenizer):
    model.eval()
    with torch.no_grad():
        return model(**tokenizer(CHECK_SENTENCE, return_tensors="pt")).last_hidden_state


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="Convert even if the local folder already exists.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(STAGE, repo_path(config["paths"]["logs"]))
    start_time = time.time()
    source = config["keybert"]["model_source"]
    target = repo_path(config["keybert"]["model"])
    logger.info("Converting %s -> %s", source, target)
    if (target / "model.safetensors").exists() and not args.force:
        logger.info("Output exists, skipping (use --force to rerun): %s", target)
        return

    model = load_model(source, logger)
    tokenizer = AutoTokenizer.from_pretrained(source)
    target.mkdir(parents=True, exist_ok=True)
    save(model, target)
    save(tokenizer, target)

    reloaded = AutoModel.from_pretrained(target, use_safetensors=True)
    difference = (embed(model, tokenizer) - embed(reloaded, AutoTokenizer.from_pretrained(target))).abs().max().item()
    logger.info("Check: saved copy reloads from safetensors; largest output difference %.2e", difference)
    if difference > MAX_DIFFERENCE:
        raise RuntimeError(f"The saved model gives different output (largest difference {difference})")
    logger.info("Files written: %s", sorted(path.name for path in target.iterdir()))
    logger.info("Finished %s in %.1f seconds", STAGE, time.time() - start_time)


if __name__ == "__main__":
    main()
