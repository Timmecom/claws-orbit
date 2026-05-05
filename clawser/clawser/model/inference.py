from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .activations import activation_report
from .checkpoint import resolve_checkpoint
from .decode import GLOBAL_OFFSET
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
    centroid = None
    if len(obs) >= GLOBAL_OFFSET + 8:
        centroid = {"x_norm": obs[GLOBAL_OFFSET + 5], "y_norm": obs[GLOBAL_OFFSET + 6], "radius_norm": obs[GLOBAL_OFFSET + 7]}
    if not checkpoint:
        return {"obs_rebuild": rebuilt, "activations": report, "centroid": centroid, "inference_available": False, "reason": "No checkpoint selected."}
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
        return {
            "obs_rebuild": rebuilt,
            "activations": report,
            "centroid": centroid,
            "inference_available": True,
            "checkpoint": str(Path(ckpt)),
            "best_action": {
                "source_slot": best_source,
                "target_slot": best_target,
                "launch_probability": float(launch_probs[best_source]),
                "ship_bucket": int(np.argmax(ship_probs[best_source])),
            },
            "launch_probabilities": launch_probs.tolist(),
            "target_probabilities_for_best_source": target_probs[best_source].tolist(),
            "ship_bucket_probabilities_for_best_source": ship_probs[best_source].tolist(),
        }
    except Exception as exc:
        return {"obs_rebuild": rebuilt, "activations": report, "centroid": centroid, "inference_available": False, "reason": f"inference failed: {exc}"}
