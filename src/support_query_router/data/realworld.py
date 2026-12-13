"""Class-label names from a Hugging Face dataset card, shared by the pipeline stages."""

from __future__ import annotations

from typing import Any

import yaml  # type: ignore[import-untyped]

DATASET_MAP = "dataset_map"


class LabelMapError(ValueError):
    """A label map is malformed or does not match the dataset's labels."""


def parse_class_label_names(
    readme_text: str, config_name: str, feature: str = "intent"
) -> list[str]:
    """Class names of `feature` in label order, from the card's YAML front matter.

    A card with one `dataset_info` and no `config_name` (Banking77) is the "default" config.
    """
    parts = readme_text.split("---", 2)
    if len(parts) < 3 or parts[0].strip():
        raise LabelMapError("dataset card has no YAML front matter")
    card: Any = yaml.safe_load(parts[1])
    infos = card.get("dataset_info") if isinstance(card, dict) else None
    if isinstance(infos, dict):
        infos = [infos]
    for info in infos or []:
        if info.get("config_name", "default") != config_name:
            continue
        for feat in info.get("features", []):
            if feat.get("name") != feature:
                continue
            names = feat.get("dtype", {}).get("class_label", {}).get("names", {})
            ordered = {int(k): str(v) for k, v in names.items()}
            if sorted(ordered) != list(range(len(ordered))) or not ordered:
                raise LabelMapError(f"class labels of {feature!r} are not 0..n-1")
            return [ordered[i] for i in range(len(ordered))]
    raise LabelMapError(f"no class_label feature {feature!r} for config {config_name!r}")
