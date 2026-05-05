from __future__ import annotations

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .registry import SECTIONS
from clawser.clawser.board.info import board_info
from clawser.clawser.config import PACKAGE_ROOT
from clawser.clawser.derived import compute_metrics
from clawser.clawser.model.inference import evaluate_checkpoint
from clawser.clawser.trends.events import key_events
from clawser.clawser.trends.series import build_series

TEMPLATE_ROOT = PACKAGE_ROOT / "summarizer" / "templates"


def _env() -> Environment:
    return Environment(loader=FileSystemLoader(TEMPLATE_ROOT), autoescape=select_autoescape(default=False), trim_blocks=True, lstrip_blocks=True)


def build_summary(replay, sections: list[str] | None = None, checkpoint: str | None = None, player: int = 0, step: int | None = None) -> str:
    selected = sections or list(SECTIONS.keys())
    model_step = replay.num_steps // 2 if step is None else step
    context = {
        "replay": replay,
        "board": board_info(replay),
        "trends": build_series(replay),
        "events": key_events(replay)[:40],
        "derived": compute_metrics(replay),
        "model": evaluate_checkpoint(replay, model_step, checkpoint, player),
        "model_step": model_step,
    }
    env = _env()
    rendered: list[str] = []
    for name in selected:
        spec = SECTIONS.get(name)
        if not spec:
            continue
        rendered.append(env.get_template(spec.template).render(**context).strip())
    return "\n\n".join(part for part in rendered if part)

