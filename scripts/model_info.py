"""What each hub's model-metadata files say about its models, for the model lists."""

import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def read_model_info(hub_path: str | Path, models: list[str]) -> dict[str, dict]:
    """Short public facts per model; empty fields and unreadable files are left out."""
    info = {}
    for path in sorted((Path(hub_path) / "model-metadata").glob("*.y*ml")):
        if path.stem not in models:
            continue
        try:
            metadata = yaml.safe_load(path.read_text(encoding="utf-8"))
            facts = {
                "name": metadata.get("model_name"),
                "team": metadata.get("team_name"),
                "methods": metadata.get("methods"),
                "data": metadata.get("data_inputs") or metadata.get("data_sources"),
                "website": metadata.get("website_url") or metadata.get("methods_url"),
                "code": metadata.get("repo_url"),
                # Eligible for the hub's ensemble, for every target unless some are listed
                "designated": metadata.get("designated_model"),
                "designated_targets": metadata.get("designated_targets"),
                "ensemble": metadata.get("ensemble_of_models"),
                "hub_ensemble": metadata.get("ensemble_of_hub_models"),
            }
        except (yaml.YAMLError, AttributeError, UnicodeDecodeError) as error:
            logger.warning("Skipping unreadable %s: %s", path.name, error)
            continue
        info[path.stem] = {
            key: " ".join(value.split()) if isinstance(value, str) else value
            for key, value in facts.items()
            if value is not None and value != "" and value != []
        }
    return info
