from __future__ import annotations

from .decode import top_activations


def activation_report(obs: list[float]) -> dict:
    noisy = [item for item in top_activations(obs, 60) if abs(item["value"]) > 0.98]
    return {"top": top_activations(obs), "near_clip_count": len(noisy), "near_clip": noisy[:20]}


def feature_saturation(obs: list[float]) -> dict:
    from .decode import MAX_PLANETS, PLANET_FEATS, obs_grid

    grid = obs_grid(obs)
    result = {"planet_features": {}, "global_features": {}}
    for feat in range(PLANET_FEATS):
        values = [row[feat] for row in grid["my_planets"] + grid["enemy_planets"] if row]
        count = sum(1 for value in values if abs(float(value)) > 0.95)
        result["planet_features"][feat] = {"saturated": count, "total": len(values), "share": count / len(values) if values else 0.0}
    for idx, value in enumerate(grid["globals"]):
        result["global_features"][idx] = {"saturated": int(abs(float(value)) > 0.95), "total": 1, "share": 1.0 if abs(float(value)) > 0.95 else 0.0}
    return result
