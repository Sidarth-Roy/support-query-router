"""params.yaml and paths of the legacy v1.0 airline pipeline (ADR 0014).

The airline pipeline (Bitext travel + CLINC150 travel + airline tweets) is kept outside the
default DVC pipeline so that `reports/eval/logreg-v1.md` stays reproducible. It lives in
`pipelines/airline_v1/` and writes under `data/airline_v1/` and `reports/data/airline_v1/`,
so its outputs never overlap the default pipeline's.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator

from support_query_router.data.config import (
    DedupeParams,
    Source,
    SplitSpec,
    TextParams,
    _Strict,
)
from support_query_router.data.config import read_yaml as read_yaml

PIPELINE_DIR = Path("pipelines/airline_v1")
PARAMS_PATH = PIPELINE_DIR / "params.yaml"
TAXONOMY_PATH = PIPELINE_DIR / "taxonomy.yaml"
LABEL_MAPS_DIR = PIPELINE_DIR / "label_maps"
DATA_DIR = Path("data/airline_v1")
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = Path("reports/data/airline_v1")
EXPECTED_INTENTS = 33


class SplitParams(_Strict):
    bitext: SplitSpec
    tweets: SplitSpec


class EvalSetParams(_Strict):
    clinc_config: str
    tweet_min_words: int = Field(ge=1)
    min_topic_test_rows: int = Field(ge=1)
    realworld_test_min_rows: int = Field(ge=0)
    realworld_dev_min_rows: int = Field(ge=0)


class Params(_Strict):
    seed: int
    sources: dict[str, Source]
    text: TextParams
    dedupe: DedupeParams
    split: SplitParams
    eval_sets: EvalSetParams

    @field_validator("sources")
    @classmethod
    def _required_sources(cls, value: dict[str, Source]) -> dict[str, Source]:
        required = {"bitext", "clinc_readme", "clinc_validation", "clinc_test", "tweets"}
        missing = sorted(required - value.keys())
        if missing:
            raise ValueError(f"params.yaml sources is missing {missing}")
        return value


def load_params(path: Path = PARAMS_PATH) -> Params:
    return Params.model_validate(read_yaml(path))


def raw_path(params: Params, key: str, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / params.sources[key].local_name(key)
