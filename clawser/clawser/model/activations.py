from __future__ import annotations

from .decode import top_activations


def activation_report(obs: list[float]) -> dict:
    noisy = [item for item in top_activations(obs, 60) if abs(item["value"]) > 0.98]
    return {"top": top_activations(obs), "near_clip_count": len(noisy), "near_clip": noisy[:20]}

