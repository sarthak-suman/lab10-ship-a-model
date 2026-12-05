import math
import os
from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    seed: int = 42
    model_type: str = "logistic"
    logistic_c: float = 1.0
    forest_depth: int = 6
    threshold: float = 0.5
    runs_dir: str = "runs"
    versions_dir: str = "registry"

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer from 0 to 4294967295")
        if self.model_type not in ("logistic", "forest"):
            raise ValueError("model_type must be logistic or forest")
        if type(self.logistic_c) not in (int, float) or not (
            self.logistic_c > 0 and math.isfinite(self.logistic_c)
        ):
            raise ValueError("logistic_c must be positive and finite")
        if type(self.forest_depth) is not int or self.forest_depth < 1:
            raise ValueError("forest_depth must be a positive integer")
        if type(self.threshold) not in (int, float) or not 0 < self.threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        for name in ("runs_dir", "versions_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty path")


def load_config(path=None, overrides=None):
    names = {field.name for field in fields(Config)}
    values = {}
    sources = []
    if path:
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError("The YAML configuration must contain a mapping")
        sources.append(loaded)
    environment = {}
    for key, value in os.environ.items():
        if key.startswith("STATIONWATCH_"):
            name = key.removeprefix("STATIONWATCH_").lower()
            environment[name] = (
                yaml.safe_load(value)
                if name in {"seed", "logistic_c", "forest_depth", "threshold"}
                else value
            )
    sources.extend((environment, overrides or {}))
    for source in sources:
        for name, value in source.items():
            if name not in names:
                raise ValueError(f"Unknown setting {name!r}")
            values[name] = value
        Config(**values)
    return Config(**values)
