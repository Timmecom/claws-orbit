from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from clawser.clawser.config import DERIVED_CONFIG_PATH


@dataclass(frozen=True)
class MetricSpec:
    name: str
    category: str
    description: str
    fn: Callable[[Any], Any]
    default_enabled: bool = True
    viz_type: Literal["scalar", "per_player_bar", "per_player_pie", "sparkline", "table", "stacked_area"] = "scalar"
    unit: str = ""
    format: str = ".2f"
    higher_is_better: bool | None = None


REGISTRY: dict[str, MetricSpec] = {}


def derived_metric(
    *,
    name: str,
    category: str,
    description: str,
    default_enabled: bool = True,
    viz_type: str = "scalar",
    unit: str = "",
    format: str = ".2f",
    higher_is_better: bool | None = None,
):
    def deco(fn):
        REGISTRY[name] = MetricSpec(name, category, description, fn, default_enabled, viz_type, unit, format, higher_is_better)
        return fn
    return deco


def _read_config(path: Path = DERIVED_CONFIG_PATH) -> dict[str, bool]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return {str(k): bool(v) for k, v in json.load(fh).items()}


def _write_config(config: dict[str, bool], path: Path = DERIVED_CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2, sort_keys=True)


def is_enabled(spec: MetricSpec, config: dict[str, bool] | None = None) -> bool:
    cfg = _read_config() if config is None else config
    return cfg.get(spec.name, spec.default_enabled)


def list_metrics() -> list[dict[str, Any]]:
    cfg = _read_config()
    return [
        {
            "name": spec.name,
            "category": spec.category,
            "description": spec.description,
            "default_enabled": spec.default_enabled,
            "enabled": is_enabled(spec, cfg),
            "viz_type": spec.viz_type,
            "unit": spec.unit,
            "format": spec.format,
            "higher_is_better": spec.higher_is_better,
        }
        for spec in sorted(REGISTRY.values(), key=lambda s: (s.category, s.name))
    ]


def set_metric_enabled(name: str, enabled: bool) -> dict[str, Any]:
    if name not in REGISTRY:
        raise KeyError(name)
    cfg = _read_config()
    cfg[name] = bool(enabled)
    _write_config(cfg)
    return next(item for item in list_metrics() if item["name"] == name)


def compute_metrics(replay) -> dict[str, Any]:
    cfg = _read_config()
    output: dict[str, Any] = {}
    for spec in sorted(REGISTRY.values(), key=lambda s: (s.category, s.name)):
        if not is_enabled(spec, cfg):
            continue
        try:
            output[spec.name] = {
                "category": spec.category,
                "description": spec.description,
                "meta": {
                    "viz_type": spec.viz_type,
                    "unit": spec.unit,
                    "format": spec.format,
                    "higher_is_better": spec.higher_is_better,
                },
                "value": spec.fn(replay),
            }
        except Exception as exc:
            output[spec.name] = {
                "category": spec.category,
                "description": spec.description,
                "error": str(exc),
            }
    return output
