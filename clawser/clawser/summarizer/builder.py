from __future__ import annotations

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .registry import SECTIONS
from clawser.clawser.board.info import board_info
from clawser.clawser.board.similar_seeds import search_similar
from clawser.clawser.config import PACKAGE_ROOT
from clawser.clawser.derived import compute_metrics
from clawser.clawser.model.inference import evaluate_checkpoint
from clawser.clawser.trends.events import key_events
from clawser.clawser.trends.series import build_series

TEMPLATE_ROOT = PACKAGE_ROOT / "summarizer" / "templates"


def _env() -> Environment:
    return Environment(loader=FileSystemLoader(TEMPLATE_ROOT), autoescape=select_autoescape(default=False), trim_blocks=True, lstrip_blocks=True)


def sample_steps_for_model(replay, n: int = 3) -> list[int]:
    if replay.num_steps <= 1:
        return [0]
    return sorted({min(replay.num_steps - 1, max(0, int(replay.num_steps * frac))) for frac in (0.1, 0.5, 0.9)})[:n]


def build_summary_payload(replay, sections: list[str] | None = None, checkpoint: str | None = None, player: int = 0, step: int | None = None) -> dict:
    selected = sections or list(SECTIONS.keys())
    model_step = replay.num_steps // 2 if step is None else step
    model_samples = [
        {"step": sample, "payload": evaluate_checkpoint(replay, sample, checkpoint, player)}
        for sample in sample_steps_for_model(replay)
    ]
    context = {
        "replay": replay,
        "team_names": replay.team_names,
        "board": board_info(replay),
        "trends": build_series(replay),
        "events": key_events(replay)[:40],
        "derived": compute_metrics(replay),
        "model": evaluate_checkpoint(replay, model_step, checkpoint, player),
        "model_samples": model_samples,
        "model_step": model_step,
        "similar_results": search_similar(replay, 3),
    }
    env = _env()
    rendered: list[str] = []
    for name in selected:
        spec = SECTIONS.get(name)
        if not spec:
            continue
        rendered.append(env.get_template(spec.template).render(**context).strip())
    markdown = "\n\n".join(part for part in rendered if part)
    sidecar = {
        "replay": replay.summary(),
        "team_names": replay.team_names,
        "board": context["board"],
        "events": context["events"],
        "derived": context["derived"],
        "model_step": model_step,
        "model": context["model"],
        "model_samples": model_samples,
        "similar_results": context["similar_results"],
        "selected_sections": selected,
    }
    return {"markdown": markdown, "json_sidecar": sidecar}


def build_summary(replay, sections: list[str] | None = None, checkpoint: str | None = None, player: int = 0, step: int | None = None) -> str:
    return build_summary_payload(replay, sections, checkpoint, player, step)["markdown"]
