from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .activations import activation_report, feature_saturation
from .checkpoint import resolve_checkpoint
from .decode import GLOBAL_FEATURES, PLANET_FEATURES, decode_centroid, obs_grid, slot_to_planet_id
from .obs_rebuild import rebuild_obs
from clawser.clawser.replay.schema import Replay


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def evaluate_checkpoint(replay: Replay, step_index: int, checkpoint: str | None = None, player: int = 0) -> dict[str, Any]:
    rebuilt = rebuild_obs(replay, step_index, player)
    obs = rebuilt.get("obs")
    if not obs:
        return {"obs_rebuild": rebuilt, "inference_available": False, "reason": rebuilt.get("reason")}
    report = activation_report(obs)
    grids = obs_grid(obs)
    centroid = decode_centroid(grids["globals"])
    slot_map = slot_to_planet_id(replay, step_index, player)
    step = replay.step_at(step_index)
    actual_action = [dict(item.as_dict(), player=p.player) for p in step.players for item in p.action]
    base_payload = {
        "step": step.index,
        "obs": grids,
        "obs_meta": {
            "planet_features": [PLANET_FEATURES[i] for i in range(len(PLANET_FEATURES))],
            "global_features": [GLOBAL_FEATURES[i] for i in range(len(GLOBAL_FEATURES))],
            "active_my_slots": [idx for idx, row in enumerate(grids["my_planets"]) if row and row[0] > 0],
            "slot_to_planet_id": {str(k): v for k, v in slot_map.items()},
        },
        "activations": report,
        "feature_saturation": feature_saturation(obs),
        "centroid": centroid,
        "actual_action": actual_action,
    }
    if not checkpoint:
        return {**base_payload, "obs_rebuild": rebuilt, "inference_available": False, "reason": "No checkpoint selected."}
    try:
        import torch
        from sb4 import PPO
        from python_version.orbit_env import (
            ACTION_LOGITS_PER_PLANET,
            LAUNCH_CHOICES,
            MAX_PLANETS,
            TARGET_INDEX_DIM,
            OrbitWarsTransformerPolicy,
            apply_action_masks_torch,
        )
    except Exception as exc:
        return {"obs_rebuild": rebuilt, "activations": report, "centroid": centroid, "inference_available": False, "reason": f"ML dependencies unavailable: {exc}"}
    try:
        ckpt = resolve_checkpoint(checkpoint)
        model = PPO.load(
            str(ckpt),
            device="cpu",
            custom_objects={
                "n_steps": 1,
                "n_envs": 1,
                "learning_rate": 0.0,
                "policy_class": OrbitWarsTransformerPolicy,
                "lr_schedule": lambda _: 0.0,
            },
        )
        model.policy.eval()
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(1, -1))
        with torch.inference_mode():
            features = model.policy.extract_features(obs_t)
            latent_pi, _ = model.policy.mlp_extractor(features)
            logits = model.policy.action_net(latent_pi)
            masked = apply_action_masks_torch(logits, obs_t).detach().cpu().numpy().reshape(MAX_PLANETS, ACTION_LOGITS_PER_PLANET)
        launch_probs = _softmax(masked[:, :LAUNCH_CHOICES])[:, 1]
        target_probs = _softmax(masked[:, LAUNCH_CHOICES:LAUNCH_CHOICES + TARGET_INDEX_DIM])
        ship_probs = _softmax(masked[:, LAUNCH_CHOICES + TARGET_INDEX_DIM:])
        best_source = int(np.argmax(launch_probs))
        best_target = int(np.argmax(target_probs[best_source]))
        per_slot = []
        for slot in range(MAX_PLANETS):
            targets = [
                {"slot": int(i), "planet_id": slot_map.get(int(i)), "prob": float(p)}
                for i, p in enumerate(target_probs[slot])
                if float(p) > 0
            ]
            targets = sorted(targets, key=lambda item: item["prob"], reverse=True)[:10]
            per_slot.append({
                "slot": slot,
                "planet_id": slot_map.get(slot),
                "launch_p": float(launch_probs[slot]),
                "target_top10": targets,
                "bucket_p": [float(v) for v in ship_probs[slot]],
            })
        divergence = 1.0 - float(launch_probs[best_source]) if actual_action else 0.0
        return {
            **base_payload,
            "obs_rebuild": rebuilt,
            "inference_available": True,
            "checkpoint": str(Path(ckpt)),
            "action_distribution": {
                "per_slot": per_slot,
                "best_action": {
                    "slot": best_source,
                    "planet_id": slot_map.get(best_source),
                    "target_slot": best_target,
                    "target_planet_id": slot_map.get(best_target),
                    "launch_probability": float(launch_probs[best_source]),
                    "ship_bucket": int(np.argmax(ship_probs[best_source])),
                },
            },
            "divergence_score": divergence,
        }
    except Exception as exc:
        return {**base_payload, "obs_rebuild": rebuilt, "inference_available": False, "reason": f"inference failed: {exc}"}
