"""Loading config.yaml, the .env file and the plain-text list files."""

from pathlib import Path

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


def load_config(config_path=DEFAULT_CONFIG_PATH, window="early"):
    """Read config.yaml and the .env file it points to. Returns the config as a dict.

    window: 'early' (the papers every method reads) or 'late' (papers that are only
    counted, for the checklist of stage 05). It sets config['window'] and
    config['years'], so every later step works on that window and its file names.
    """
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if window not in config["windows"]:
        raise ValueError(f"Unknown window {window!r}. Known windows: {list(config['windows'])}")
    config["window"] = window
    config["years"] = dict(config["windows"][window])

    env_path = repo_path(config["paths"]["env_file"])
    if env_path.exists():
        load_dotenv(env_path)
    return config


def repo_path(relative_path):
    """Turn a path from config.yaml into an absolute path inside the repository."""
    return REPO_ROOT / relative_path


def read_list_file(path):
    """Read a file with one entry per line. Text after '#' and empty lines are ignored."""
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            entry = line.split("#", 1)[0].strip()
            if entry:
                entries.append(entry)
    return entries


def is_sample_run(config):
    return config["project"]["sample_size"] is not None


def run_label(config):
    """Short label used in output file names, so windows, sample runs and full runs never
    overwrite each other: 'early_sample5000_seed42', 'late_full'."""
    if is_sample_run(config):
        return f"{config['window']}_sample{config['project']['sample_size']}_seed{config['project']['seed']}"
    return f"{config['window']}_full"


def data_file(config, folder, name, extension="parquet"):
    """Path of a data file, for example data_file(config, 'interim', 'works') ->
    data/interim/works_early_sample2000_seed42.parquet."""
    return repo_path(config["paths"][folder]) / f"{name}_{run_label(config)}.{extension}"


def candidates_file(config, method, stage="raw"):
    """Path of a method's candidate list. stage is 'raw' (stages 04-07) or 'clean' (stage 08)."""
    folder = "interim" if stage == "raw" else "processed"
    return data_file(config, folder, f"candidates_{stage}_{method}")


def selected_methods(methods_argument, config):
    """Methods given with --methods, or the default methods listed in config.yaml."""
    known = config["methods"]["all"]
    if not methods_argument:
        return list(config["methods"]["default"])
    for method in methods_argument:
        if method not in known:
            raise ValueError(f"Unknown method {method!r}. Known methods: {known}")
    return list(methods_argument)


def model_location(name):
    """A model folder inside the repository (for example models/scibert_scivocab_uncased)
    when it exists, otherwise the name as given (a Hugging Face Hub name)."""
    local = repo_path(name)
    return str(local) if local.is_dir() else name
