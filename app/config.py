"""Local configuration loading and validation.

The service is bound to a single training task whose parameters live in a
JSON file (path given by ``AGG_CONFIG_PATH``). Nothing about the task is
hard-coded: card count, initial weights, shard size and learning rate all
come from this file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class ConfigError(ValueError):
    """Raised when the task configuration is missing or invalid."""


@dataclass(frozen=True)
class TaskConfig:
    num_cards: int
    shard_size: int
    learning_rate: float
    initial_weights: np.ndarray  # 1-D float64, contiguous

    @property
    def num_shards(self) -> int:
        return self.initial_weights.shape[0] // self.shard_size

    @property
    def weight_size(self) -> int:
        return self.initial_weights.shape[0]

    @property
    def expected_shards(self) -> int:
        """Total (card, shard) pairs required to finish one step."""
        return self.num_cards * self.num_shards


def _load_initial_weights(raw: object, base_dir: Path) -> np.ndarray:
    if not isinstance(raw, dict):
        raise ConfigError(
            "initial_weights must be an object with either 'values' or "
            "{'shape', 'fill'}"
        )

    if "values" in raw:
        values = raw["values"]
        if not isinstance(values, list) or not values:
            raise ConfigError("initial_weights.values must be a non-empty list")
        try:
            weights = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"initial_weights.values must be numeric: {exc}")
        if weights.ndim != 1:
            raise ConfigError("initial_weights.values must be a 1-D list")
    elif "shape" in raw:
        shape = raw["shape"]
        if not isinstance(shape, int) or shape <= 0:
            raise ConfigError("initial_weights.shape must be a positive integer")
        fill = float(raw.get("fill", 0.0))
        weights = np.full(shape, fill, dtype=np.float64)
    elif "file" in raw:
        weight_file = Path(raw["file"])
        if not weight_file.is_absolute():
            weight_file = base_dir / weight_file
        if not weight_file.is_file():
            raise ConfigError(f"initial_weights.file not found: {weight_file}")
        weights = np.load(weight_file)
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        if weights.ndim != 1:
            raise ConfigError("initial_weights.file must contain a 1-D array")
    else:
        raise ConfigError(
            "initial_weights must define 'values', {'shape','fill'} or 'file'"
        )

    if not np.all(np.isfinite(weights)):
        raise ConfigError("initial_weights must all be finite numbers")
    return weights


def load_config(path: str | os.PathLike[str] | None = None) -> TaskConfig:
    """Read and validate the task configuration file."""
    config_path = Path(path or os.environ.get("AGG_CONFIG_PATH", "config/task.json"))
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")

    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config file is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a JSON object")

    num_cards = raw.get("num_cards")
    if not isinstance(num_cards, int) or num_cards <= 0:
        raise ConfigError("num_cards must be a positive integer")

    shard_size = raw.get("shard_size")
    if not isinstance(shard_size, int) or shard_size <= 0:
        raise ConfigError("shard_size must be a positive integer")

    learning_rate = raw.get("learning_rate")
    if not isinstance(learning_rate, (int, float)) or isinstance(
        learning_rate, bool
    ):
        raise ConfigError("learning_rate must be a number")
    learning_rate = float(learning_rate)
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ConfigError("learning_rate must be a finite positive number")

    weights = _load_initial_weights(raw.get("initial_weights"), config_path.parent)

    if weights.shape[0] % shard_size != 0:
        raise ConfigError(
            f"weight size {weights.shape[0]} is not divisible by "
            f"shard_size {shard_size}"
        )

    return TaskConfig(
        num_cards=num_cards,
        shard_size=shard_size,
        learning_rate=learning_rate,
        initial_weights=weights,
    )
