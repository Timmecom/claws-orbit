from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

THIS_DIR = Path(__file__).resolve().parent
PYTHON_DIR = THIS_DIR.parent / "python_version"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from orbit_env_v3 import (  # noqa: E402
    EntityTransformerExtractorV3,
    OrbitWarsTransformerPolicyV3,
    OrbitWarsTransformerPolicyV3_1,
    OrbitWarsTransformerPolicyV3_2,
    OrbitWarsTransformerPolicyV4_0,
    V3_ACTION_DIM,
    V3_MAX_NORMAL_PLANETS,
    V3_OBS_DIM,
    V3_PLANET_FEATS,
    V3_TARGET_INDEX_DIM,
    V4_0_EDGE_FEATS,
    _PerPlanetActionNetV3_1,
    _PerPlanetActionNetV4_0,
    _source_target_edge_features_v4_0,
    _TARGET_MASK_OFFSET,
    V3_1_ACTION_DIM,
    V3_1_ACTION_LOGITS_PER_PLANET,
)


def _obs_space() -> spaces.Box:
    return spaces.Box(low=-1.0, high=1.0, shape=(V3_OBS_DIM,), dtype=np.float32)


def test_v3_extractor_keeps_actor_width_and_adds_pooled_critic_width() -> None:
    d_model = 16
    extractor = EntityTransformerExtractorV3(_obs_space(), d_model=d_model, nhead=4, num_layers=1)

    features = extractor(torch.zeros(3, V3_OBS_DIM))
    actor_dim = 2 * V3_MAX_NORMAL_PLANETS * d_model
    critic_dim = 5 * d_model

    assert extractor.features_dim == actor_dim + critic_dim
    assert tuple(features.shape) == (3, actor_dim + critic_dim)


def test_reachability_summary_is_opt_in_and_keeps_feature_width() -> None:
    d_model = 16
    plain = EntityTransformerExtractorV3(_obs_space(), d_model=d_model, nhead=4, num_layers=1)
    with_summary = EntityTransformerExtractorV3(
        _obs_space(),
        d_model=d_model,
        nhead=4,
        num_layers=1,
        use_reachability_summary=True,
    )

    obs = torch.zeros(2, V3_OBS_DIM)
    obs[:, 0] = 1.0
    obs[:, V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS] = 1.0
    obs[:, _TARGET_MASK_OFFSET + V3_TARGET_INDEX_DIM] = 1.0

    assert not hasattr(plain, "reachability_proj")
    assert hasattr(with_summary, "reachability_proj")
    assert plain(obs).shape == with_summary(obs).shape


def test_relation_target_keys_are_opt_in_and_keep_v31_action_width() -> None:
    d_model = 16
    plain = _PerPlanetActionNetV3_1(d_model)
    relation = _PerPlanetActionNetV3_1(d_model, use_relation_target_keys=True)
    latent = torch.zeros(3, 2 * V3_MAX_NORMAL_PLANETS * d_model)

    assert hasattr(plain, "k_proj")
    assert not hasattr(plain, "own_k_proj")
    assert hasattr(relation, "own_k_proj")
    assert hasattr(relation, "enemy_k_proj")
    assert relation(latent).shape == (
        3,
        V3_MAX_NORMAL_PLANETS * V3_1_ACTION_LOGITS_PER_PLANET,
    )


def test_v40_edge_features_are_source_target_shaped() -> None:
    obs = torch.zeros(2, V3_OBS_DIM)
    obs[:, 0] = 1.0
    obs[:, 7] = -0.5
    obs[:, 8] = 0.0
    enemy_base = V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS
    obs[:, enemy_base] = 1.0
    obs[:, enemy_base + 7] = 0.5
    obs[:, enemy_base + 8] = 0.0
    obs[:, _TARGET_MASK_OFFSET + V3_MAX_NORMAL_PLANETS] = 1.0

    edges = _source_target_edge_features_v4_0(obs)

    assert tuple(edges.shape) == (
        2,
        V3_MAX_NORMAL_PLANETS,
        V3_TARGET_INDEX_DIM,
        V4_0_EDGE_FEATS,
    )
    assert torch.all(edges[:, 0, V3_TARGET_INDEX_DIM // 2, 0] == 1.0)


def test_v40_action_head_adds_edge_path_without_changing_action_width() -> None:
    d_model = 16
    head = _PerPlanetActionNetV4_0(d_model)
    latent = torch.zeros(3, 2 * V3_MAX_NORMAL_PLANETS * d_model)
    edges = torch.zeros(3, V3_MAX_NORMAL_PLANETS, V3_TARGET_INDEX_DIM, V4_0_EDGE_FEATS)

    assert head(latent, edge_features=edges).shape == (
        3,
        V3_MAX_NORMAL_PLANETS * V3_1_ACTION_LOGITS_PER_PLANET,
    )
    assert hasattr(head, "edge_net")
    assert hasattr(head, "edge_logit_scale")


def test_v3_policy_critic_width_expands_without_changing_actor_width() -> None:
    d_model = 16
    action_space = spaces.Box(low=0.0, high=1.0, shape=(V3_ACTION_DIM,), dtype=np.float32)
    policy = OrbitWarsTransformerPolicyV3(
        _obs_space(),
        action_space,
        lr_schedule=lambda _: 1e-4,
        d_model=d_model,
        nhead=4,
        num_layers=1,
    )

    assert policy.mlp_extractor.latent_dim_pi == 2 * V3_MAX_NORMAL_PLANETS * d_model
    assert policy.mlp_extractor.latent_dim_vf == 5 * d_model
    assert policy.value_net[0].in_features == 5 * d_model


def test_v31_policy_critic_width_expands_without_changing_actor_width() -> None:
    d_model = 16
    action_space = spaces.Box(low=0.0, high=1.0, shape=(V3_1_ACTION_DIM,), dtype=np.float32)
    policy = OrbitWarsTransformerPolicyV3_1(
        _obs_space(),
        action_space,
        lr_schedule=lambda _: 1e-4,
        d_model=d_model,
        nhead=4,
        num_layers=1,
    )

    assert policy.mlp_extractor.latent_dim_pi == 2 * V3_MAX_NORMAL_PLANETS * d_model
    assert policy.mlp_extractor.latent_dim_vf == 5 * d_model
    assert policy.value_net[0].in_features == 5 * d_model


def test_v32_adds_win_value_head_without_changing_actor_or_ppo_critic_width() -> None:
    d_model = 16
    action_space = spaces.Box(low=0.0, high=1.0, shape=(V3_1_ACTION_DIM,), dtype=np.float32)
    policy = OrbitWarsTransformerPolicyV3_2(
        _obs_space(),
        action_space,
        lr_schedule=lambda _: 1e-4,
        d_model=d_model,
        nhead=4,
        num_layers=1,
    )

    assert policy.mlp_extractor.latent_dim_pi == 2 * V3_MAX_NORMAL_PLANETS * d_model
    assert policy.mlp_extractor.latent_dim_vf == 5 * d_model
    assert policy.value_net[0].in_features == 5 * d_model
    assert policy.win_value_net[0].in_features == 5 * d_model

    obs = torch.zeros(3, V3_OBS_DIM)
    win_logits = policy.predict_win_logits(obs)
    win_proba = policy.predict_win_proba(obs)
    assert tuple(win_logits.shape) == (3, 1)
    assert tuple(win_proba.shape) == (3, 1)
    assert torch.all((win_proba >= 0.0) & (win_proba <= 1.0))


def test_v40_loads_v31_state_dict_with_only_edge_head_missing() -> None:
    d_model = 16
    action_space = spaces.Box(low=0.0, high=1.0, shape=(V3_1_ACTION_DIM,), dtype=np.float32)
    v31 = OrbitWarsTransformerPolicyV3_1(
        _obs_space(),
        action_space,
        lr_schedule=lambda _: 1e-4,
        d_model=d_model,
        nhead=4,
        num_layers=1,
    )
    v40 = OrbitWarsTransformerPolicyV4_0(
        _obs_space(),
        action_space,
        lr_schedule=lambda _: 1e-4,
        d_model=d_model,
        nhead=4,
        num_layers=1,
    )

    result = v40.load_state_dict(v31.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert set(result.missing_keys) == {
        "action_net.edge_logit_scale",
        "action_net.edge_net.0.weight",
        "action_net.edge_net.0.bias",
        "action_net.edge_net.2.weight",
        "action_net.edge_net.2.bias",
    }

    obs = torch.zeros(2, V3_OBS_DIM)
    obs[:, 0] = 1.0
    obs[:, V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS] = 1.0
    obs[:, _TARGET_MASK_OFFSET + V3_MAX_NORMAL_PLANETS] = 1.0
    with torch.no_grad():
        v31_actions, v31_values, _ = v31(obs, deterministic=True)
        v40_actions, v40_values, _ = v40(obs, deterministic=True)

    assert torch.equal(v40_actions, v31_actions)
    assert torch.allclose(v40_values, v31_values)


def test_v32_loads_v31_state_dict_with_only_win_value_head_missing() -> None:
    d_model = 16
    action_space = spaces.Box(low=0.0, high=1.0, shape=(V3_1_ACTION_DIM,), dtype=np.float32)
    v31 = OrbitWarsTransformerPolicyV3_1(
        _obs_space(),
        action_space,
        lr_schedule=lambda _: 1e-4,
        d_model=d_model,
        nhead=4,
        num_layers=1,
    )
    v32 = OrbitWarsTransformerPolicyV3_2(
        _obs_space(),
        action_space,
        lr_schedule=lambda _: 1e-4,
        d_model=d_model,
        nhead=4,
        num_layers=1,
    )

    result = v32.load_state_dict(v31.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert set(result.missing_keys) == {
        "win_value_net.0.weight",
        "win_value_net.0.bias",
        "win_value_net.2.weight",
        "win_value_net.2.bias",
    }

    obs = torch.zeros(2, V3_OBS_DIM)
    with torch.no_grad():
        v31_actions, v31_values, _ = v31(obs, deterministic=True)
        v32_actions, v32_values, _ = v32(obs, deterministic=True)

    assert torch.equal(v32_actions, v31_actions)
    assert torch.allclose(v32_values, v31_values)


def test_pooled_critic_ignores_inactive_planet_feature_changes() -> None:
    d_model = 16
    extractor = EntityTransformerExtractorV3(_obs_space(), d_model=d_model, nhead=4, num_layers=1)
    extractor.eval()
    mlp = type("_MlpShim", (), {})()
    mlp.latent_dim_pi = 2 * V3_MAX_NORMAL_PLANETS * d_model

    obs = torch.zeros(1, V3_OBS_DIM)
    changed = obs.clone()
    changed[:, 10:40] = 1.0

    with torch.no_grad():
        base_features = extractor(obs)
        changed_features = extractor(changed)

    base_critic = base_features[:, mlp.latent_dim_pi:]
    changed_critic = changed_features[:, mlp.latent_dim_pi:]
    assert torch.allclose(base_critic, changed_critic, atol=1e-5)
