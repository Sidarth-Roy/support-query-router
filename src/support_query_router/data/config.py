"""Typed access to params.yaml (SPEC section 5) and the data directory layout.

Shared building blocks (Source, DedupeParams, SplitSpec, ...) are reused by the legacy
airline pipeline in `support_query_router.data.airline_v1`.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any, Protocol

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

HF_BASE_URL = "https://huggingface.co/datasets"

RAW_DIR = Path("data/raw")
INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")
REPORTS_DIR = Path("reports/data")
TAXONOMY_PATH = Path("configs/taxonomy.yaml")
LABEL_MAPS_DIR = Path("configs/label_maps")
PARAMS_PATH = Path("params.yaml")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Source(_Strict):
    """One file pinned to a Hugging Face dataset commit and a SHA-256 (SPEC R5.2)."""

    repo: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    file: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    licence: str

    @property
    def url(self) -> str:
        return f"{HF_BASE_URL}/{self.repo}/resolve/{self.revision}/{self.file}"

    def local_name(self, key: str) -> str:
        """File name under data/raw: the source key plus the original suffix."""
        return key + PurePosixPath(self.file).suffix


class TextParams(_Strict):
    max_chars: int = Field(gt=0)


class DedupeParams(_Strict):
    lsh_threshold: float = Field(gt=0.0, le=1.0)
    num_perm: int = Field(ge=16)
    shingle_size: int = Field(ge=1)


class SplitSpec(_Strict):
    n_folds: int = Field(ge=2)
    fractions: dict[str, float]

    @model_validator(mode="after")
    def _folds_cover_fractions(self) -> SplitSpec:
        self.fold_counts()
        return self

    def fold_counts(self) -> dict[str, int]:
        """Number of folds per split; the fractions must land on whole folds."""
        counts: dict[str, int] = {}
        for name, fraction in self.fractions.items():
            exact = fraction * self.n_folds
            folds = round(exact)
            if folds < 1 or abs(exact - folds) > 1e-9:
                raise ValueError(
                    f"split fraction {name}={fraction} is not a whole number of "
                    f"{self.n_folds} folds"
                )
            counts[name] = folds
        if sum(counts.values()) != self.n_folds:
            raise ValueError(f"split fractions must sum to 1, got {self.fractions}")
        return counts


B77_SPLITS = ("b77_train", "b77_val", "realworld_dev")


class SplitParams(_Strict):
    b77: SplitSpec

    @field_validator("b77")
    @classmethod
    def _b77_split_names(cls, value: SplitSpec) -> SplitSpec:
        if tuple(value.fractions) != B77_SPLITS:
            raise ValueError(f"split.b77.fractions must name {list(B77_SPLITS)} in that order")
        return value


class DevHeldoutParams(_Strict):
    """Held-out CLINC intents for oos_dev (SPEC R5.13, ADR 0017)."""

    seed: int
    per_domain: int = Field(ge=1)
    share_tolerance: float = Field(gt=0.0, le=0.01)  # SPEC R5.13: within +-1 point


class OosParams(_Strict):
    """How the CLINC150 out-of-scope sets are built (SPEC 5.3, ADR 0015, ADR 0017)."""

    clinc_config: str
    oos_label: str
    per_intent_cap: int = Field(ge=1)
    dev_heldout: DevHeldoutParams


class EvalSetParams(_Strict):
    min_topic_test_rows: int = Field(ge=1)
    realworld_test_min_rows: int = Field(ge=0)
    realworld_dev_min_rows: int = Field(ge=0)


REQUIRED_SOURCES = frozenset(
    {
        "b77_readme",
        "b77_train",
        "b77_test",
        "clinc_readme",
        "clinc_train",
        "clinc_validation",
        "clinc_test",
    }
)


class Params(_Strict):
    """params.yaml of the default (Banking77, SPEC v1.1) pipeline."""

    seed: int
    sources: dict[str, Source]
    text: TextParams
    dedupe: DedupeParams
    split: SplitParams
    oos: OosParams
    eval_sets: EvalSetParams

    @field_validator("sources")
    @classmethod
    def _required_sources(cls, value: dict[str, Source]) -> dict[str, Source]:
        missing = sorted(REQUIRED_SOURCES - value.keys())
        if missing:
            raise ValueError(f"params.yaml sources is missing {missing}")
        return value


def read_yaml(path: Path) -> Any:
    """Parse a YAML file with the safe loader."""
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_params(path: Path = PARAMS_PATH) -> Params:
    return Params.model_validate(read_yaml(path))


class HasSources(Protocol):
    @property
    def sources(self) -> dict[str, Source]: ...


def raw_path(params: HasSources, key: str, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / params.sources[key].local_name(key)
