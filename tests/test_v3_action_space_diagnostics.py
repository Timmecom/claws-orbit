"""
Diagnostic tests for V3 action space and modeling issues.

These tests verify the specific issues documented in ISSUES.md without
running a full training loop. They use a small V3 env and a fresh policy
to measure gradients, entropy, log_probs, and action compilation in isolation.

Run with: pytest tests/test_v3_action_space_diagnostics.py -v -s
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

THIS_DIR = Path(__file__).resolve().parent
PYTHON_DIR = THIS_DIR.parent / "python_version"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from orbit_env_v3 import (
    OrbitWarsActionDistributionV3,
    OrbitWarsTransformerPolicyV3,
    RustOrbitWarsVecEnvV3,
    V3_ACTION_CHANNELS,
    V3_ACTION_DIM,
    V3_ACTION_LOGITS_PER_PLANET,
    V3_LAUNCH_CHOICES,
    V3_MAX_NORMAL_PLANETS,
    V3_OBS_DIM,
    V3_PLANET_FEATS,
    V3_SHIP_BUCKETS,
    V3_TARGET_INDEX_DIM,
    V3_1_ACTION_LOGITS_PER_PLANET,
    V3_1_LAUNCH_CHOICES,
    V3_GLOBAL_FEATS,
    apply_action_masks_torch_v3,
    apply_action_masks_torch_v3_1,
)

try:
    from orbit_env import (
        OrbitWarsActionDistribution as OrbitWarsActionDistributionV2,
    )
    import orbit_wars_rs
    V2_MAX_PLANETS = int(orbit_wars_rs.MAX_PLANETS)
    V2_LAUNCH_CHOICES = 2
    V2_TARGET_INDEX_DIM = 2 * V2_MAX_PLANETS
    V2_SHIP_BUCKETS = 4
    V2_ACTION_LOGITS_PER_PLANET = V2_LAUNCH_CHOICES + V2_TARGET_INDEX_DIM + V2_SHIP_BUCKETS
    HAS_V2 = True
except ImportError:
    HAS_V2 = False


DEVICE = "cpu"
NUM_ENVS = 4
BATCH = 8


def _b_norm(v: float) -> float:
    return 2.0 * v - 1.0


def _put_v3_planet(
    block: torch.Tensor,
    slot: int,
    x: float,
    y: float,
    radius: float = 3.0,
    ships: float = 100.0,
):
    block[slot, 0] = 1.0
    block[slot, 7] = (x - 50.0) / 50.0
    block[slot, 8] = (y - 50.0) / 50.0
    block[slot, 11] = _b_norm(radius / 5.0)
    block[slot, 14] = _b_norm(np.log1p(ships) / np.log(20000.0))


def _target_mask_offset() -> int:
    return (
        2 * V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS
        + 4 * int(orbit_wars_rs.V3_PLAYER_FEATS)
        + 4 * int(orbit_wars_rs.V3_QUADRANT_FEATS)
        + int(orbit_wars_rs.V3_BOARDSPEC_FEATS)
        + int(orbit_wars_rs.V3_MAX_EXPANSION_CANDIDATES) * int(orbit_wars_rs.V3_EXPANSION_FEATS)
        + V3_GLOBAL_FEATS
    )


def _set_v31_target_mask(obs: torch.Tensor, src_slot: int, target_slot: int, valid: bool) -> None:
    offset = _target_mask_offset() + src_slot * V3_TARGET_INDEX_DIM + target_slot
    obs[0, offset] = 1.0 if valid else -1.0


def _make_env(num_envs=NUM_ENVS, num_players=2):
    return RustOrbitWarsVecEnvV3(
        num_envs=num_envs,
        num_players=num_players,
        opponent_fn="rust_random",
        seed=42,
        auto_reset=True,
    )


def _make_policy():
    from gymnasium import spaces

    obs_space = spaces.Box(low=-1.0, high=1.0, shape=(V3_OBS_DIM,), dtype=np.float32)
    act_space = spaces.MultiDiscrete(
        [V3_LAUNCH_CHOICES, V3_TARGET_INDEX_DIM, V3_SHIP_BUCKETS] * V3_MAX_NORMAL_PLANETS
    )
    policy = OrbitWarsTransformerPolicyV3(
        obs_space, act_space, lr_schedule=lambda _: 3e-4,
        d_model=32, nhead=2, num_layers=1,
    )
    policy.eval()
    return policy


def _collect_obs_actions(env, policy, n_steps=8):
    """Collect a small batch of observations and corresponding actions."""
    obs_list = []
    act_list = []
    obs = env.reset()
    for _ in range(n_steps):
        obs_t = torch.from_numpy(obs).float()
        with torch.no_grad():
            actions, values, log_probs = policy(obs_t)
        obs_list.append(obs_t)
        act_list.append(actions)
        act_np = actions.cpu().numpy()
        obs, rewards, dones, infos = env.step(act_np)
    return torch.cat(obs_list, dim=0), torch.cat(act_list, dim=0)


# ============================================================
# S1: log_prob preserves target/pct gradients on noop planets
# ============================================================

class TestS1LogprobGradientFlow:
    """Verify that V3's unconditional log_prob trains target/pct on noop planets."""

    def test_gradient_comparison_noop_vs_launch(self):
        """Compare gradient magnitude on target/pct heads for noop vs launch actions."""
        policy = _make_policy()
        policy.train()
        env = _make_env()
        obs_t, _ = _collect_obs_actions(env, policy, n_steps=4)
        env.close()

        obs_batch = obs_t[:BATCH]
        features = policy.extract_features(obs_batch)
        latent_pi, _ = policy.mlp_extractor(features)
        dist = policy._get_action_dist_from_latent(latent_pi, obs=obs_batch)

        # Case 1: all noop
        all_noop = torch.zeros(BATCH, V3_ACTION_DIM)
        policy.zero_grad()
        lp_noop = dist.log_prob(all_noop)
        lp_noop.sum().backward(retain_graph=True)
        target_grad_noop = policy.action_net.q_proj.weight.grad.clone().abs().mean().item()
        ship_grad_noop = policy.action_net.ship_pct_net[0].weight.grad.clone().abs().mean().item()

        # Case 2: all launch (mode=2, target=0, bucket=0)
        all_launch = torch.zeros(BATCH, V3_ACTION_DIM)
        all_launch_shaped = all_launch.reshape(BATCH, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
        all_launch_shaped[:, :, 0] = 2.0  # source-mode launch
        all_launch = all_launch_shaped.reshape(BATCH, V3_ACTION_DIM)

        policy.zero_grad()
        lp_launch = dist.log_prob(all_launch)
        lp_launch.sum().backward()
        target_grad_launch = policy.action_net.q_proj.weight.grad.clone().abs().mean().item()
        ship_grad_launch = policy.action_net.ship_pct_net[0].weight.grad.clone().abs().mean().item()

        print(f"\n  [S1] Target network grad — noop: {target_grad_noop:.6f}, launch: {target_grad_launch:.6f}")
        print(f"  [S1] Ship network grad   — noop: {ship_grad_noop:.6f}, launch: {ship_grad_launch:.6f}")

        assert target_grad_noop > 1e-5, (
            f"Expected non-zero target grad for noop, got {target_grad_noop:.2e}."
        )
        assert ship_grad_noop > 1e-5, (
            f"Expected non-zero ship grad for noop, got {ship_grad_noop:.2e}."
        )
        assert target_grad_noop == pytest.approx(target_grad_launch, rel=1e-4, abs=1e-6)
        assert ship_grad_noop == pytest.approx(ship_grad_launch, rel=1e-4, abs=1e-6)
        print("  [S1] CONFIRMED: noop planets still train target/pct networks.")

    def test_fraction_of_noop_planets_in_rollout(self):
        """Measure what fraction of planet-steps are noop in typical V3 play."""
        policy = _make_policy()
        policy.eval()
        env = _make_env(num_envs=16)
        obs = env.reset()
        total_planets = 0
        total_noop = 0
        for _ in range(32):
            obs_t = torch.from_numpy(obs).float()
            with torch.no_grad():
                actions, _, _ = policy(obs_t)
            acts = actions.reshape(-1, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
            noop_mask = acts[:, :, 0] <= 0
            total_noop += noop_mask.sum().item()
            total_planets += noop_mask.numel()
            obs, _, _, _ = env.step(actions.numpy())
        env.close()

        noop_frac = total_noop / total_planets
        print(f"\n  [S1] Noop fraction in rollout: {noop_frac:.3f} ({total_noop}/{total_planets})")
        print("       Target/pct still receive log_prob gradient on noop planet-steps.")


# ============================================================
# S2: Entropy collapse with noop dominance
# ============================================================

class TestS2EntropyCollapse:
    """Verify that V3 entropy stays unconditional as P(launch) decreases."""

    def test_entropy_vs_launch_probability(self):
        """Compute V3 entropy under different noop rates and compare to V2 baseline."""
        batch = 4
        n_planets = V3_MAX_NORMAL_PLANETS

        results = []
        for p_launch in [0.67, 0.33, 0.10, 0.01]:
            p_noop = 1.0 - p_launch
            p_each_launch = p_launch / 2.0  # split between mode 1 and 2

            launch_logits = torch.log(torch.tensor([p_noop, p_each_launch, p_each_launch]))
            launch_logits = launch_logits.unsqueeze(0).unsqueeze(0).expand(batch, n_planets, -1)

            target_logits = torch.zeros(batch, n_planets, V3_TARGET_INDEX_DIM)
            pct_logits = torch.zeros(batch, n_planets, V3_SHIP_BUCKETS)

            all_logits = torch.cat([launch_logits, target_logits, pct_logits], dim=-1)
            all_logits_flat = all_logits.reshape(batch, -1)

            dist = OrbitWarsActionDistributionV3()
            dist.proba_distribution(all_logits_flat)
            v3_entropy = dist.entropy().mean().item()

            # V2-style entropy (always include target+pct)
            launch_dist = torch.distributions.Categorical(logits=launch_logits)
            target_dist = torch.distributions.Categorical(logits=target_logits)
            pct_dist = torch.distributions.Categorical(logits=pct_logits)
            v2_style = (launch_dist.entropy() + target_dist.entropy() + pct_dist.entropy()).mean(dim=1).mean().item()

            results.append((p_launch, v3_entropy, v2_style))

        print("\n  [S2] Entropy vs P(launch):")
        print(f"  {'P(launch)':>10} | {'V3 entropy':>12} | {'V2-style':>12} | {'V3/V2 ratio':>12}")
        print(f"  {'-'*10}-+-{'-'*12}-+-{'-'*12}-+-{'-'*12}")
        for p_launch, v3_e, v2_e in results:
            ratio = v3_e / v2_e if v2_e > 0 else 0
            print(f"  {p_launch:>10.2f} | {v3_e:>12.2f} | {v2_e:>12.2f} | {ratio:>12.3f}")

        for _, v3_e, v2_e in results:
            assert v3_e == pytest.approx(v2_e, rel=1e-6, abs=1e-5)
        low_launch = results[-1]  # P(launch) = 0.01
        high_launch = results[0]  # P(launch) = 0.67
        retained_ratio = low_launch[1] / high_launch[1]
        print(f"\n  [S2] Entropy retained ratio (P=0.01 vs P=0.67): {retained_ratio:.4f}")
        assert retained_ratio > 0.8
        print("  [S2] CONFIRMED: V3 entropy does not collapse as noop probability grows.")


# ============================================================
# S3: Log_prob magnitude variance
# ============================================================

class TestS3LogprobVariance:
    """Verify that V3 log_prob magnitude varies wildly with launch count."""

    def test_logprob_range_vs_launch_count(self):
        """Measure log_prob for all-noop vs all-launch actions."""
        policy = _make_policy()
        policy.eval()
        env = _make_env()
        obs = env.reset()
        env.close()

        obs_t = torch.from_numpy(obs[:1]).float()
        with torch.no_grad():
            features = policy.extract_features(obs_t)
            latent_pi, _ = policy.mlp_extractor(features)
            dist = policy._get_action_dist_from_latent(latent_pi, obs=obs_t)

            base_actions = dist.mode()

            # All noop (mode=0, keep valid target/bucket from mode)
            noop_actions = base_actions.clone()
            noop_shaped = noop_actions.reshape(1, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
            noop_shaped[:, :, 0] = 0.0
            noop_actions = noop_shaped.reshape(1, V3_ACTION_DIM)
            lp_noop = dist.log_prob(noop_actions).item()

            # All launch (mode=2, keep valid target/bucket from mode)
            launch_actions = base_actions.clone()
            launch_shaped = launch_actions.reshape(1, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
            launch_shaped[:, :, 0] = 2.0
            launch_actions = launch_shaped.reshape(1, V3_ACTION_DIM)
            lp_launch = dist.log_prob(launch_actions).item()

        print(f"\n  [S3] log_prob(all_noop):   {lp_noop:.2f}")
        print(f"  [S3] log_prob(all_launch): {lp_launch:.2f}")
        print(f"  [S3] Magnitude ratio:      {abs(lp_launch / lp_noop) if abs(lp_noop) > 0.01 else 'inf':.1f}x")

        # V3 unconditional log_prob: magnitude should NOT vary wildly
        magnitude_ratio = abs(lp_launch) / max(abs(lp_noop), 0.01)
        assert magnitude_ratio < 5.0, (
            f"Expected <5x log_prob magnitude difference (unconditional), got {magnitude_ratio:.1f}x. "
            f"Noop: {lp_noop:.2f}, Launch: {lp_launch:.2f}"
        )
        print(f"  [S3] CONFIRMED: V3 unconditional log_prob is stable ({magnitude_ratio:.1f}x).")
        print("       PPO importance sampling ratios are not destabilized by launch count.")

    def test_ratio_explosion_simulation(self):
        """Simulate how policy changes create extreme ratios with variable log_probs."""
        policy = _make_policy()
        policy.eval()
        env = _make_env()
        obs = env.reset()
        env.close()

        obs_t = torch.from_numpy(obs[:4]).float()

        # Collect old log_probs
        with torch.no_grad():
            actions, _, old_log_probs = policy(obs_t)

        # Simulate a small policy shift by adding noise to params
        with torch.no_grad():
            for p in policy.parameters():
                p.add_(torch.randn_like(p) * 0.01)

        # Recompute log_probs under shifted policy
        with torch.no_grad():
            features = policy.extract_features(obs_t)
            latent_pi, _ = policy.mlp_extractor(features)
            dist = policy._get_action_dist_from_latent(latent_pi, obs=obs_t)
            new_log_probs = dist.log_prob(actions)

        log_ratios = new_log_probs - old_log_probs
        ratios = torch.clamp(log_ratios, -60, 60).exp()

        print(f"\n  [S3] After 1% param perturbation:")
        print(f"       log_ratio range: [{log_ratios.min().item():.2f}, {log_ratios.max().item():.2f}]")
        print(f"       ratio range:     [{ratios.min().item():.4f}, {ratios.max().item():.4f}]")
        print(f"       ratio std:       {ratios.std().item():.4f}")


# ============================================================
# A1: Silent mode-1 affordability skip
# ============================================================

class TestA1SilentSkip:
    """Test that target-mode launches silently fail when cost > ships."""

    def test_mode1_affordability_failure_is_invisible(self):
        """Force mode-1 actions and verify some are silently dropped."""
        env = _make_env(num_envs=32)
        obs = env.reset()

        # Create actions: all planets use mode 1, target=first enemy (slot 44), bucket=4 (200% cost)
        actions = np.zeros((32, V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
        actions[:, :, 0] = 1.0  # target-mode
        actions[:, :, 1] = V3_MAX_NORMAL_PLANETS  # first enemy slot
        actions[:, :, 2] = 4.0  # highest bucket (200% of cost)
        actions_flat = actions.reshape(32, V3_ACTION_DIM)

        obs_next, rewards, dones, infos = env.step(actions_flat)

        # Check how many actions actually fired vs how many were attempted
        launches_per_step = []
        noop_rate = []
        for info in infos:
            if "launches_per_step" in info:
                launches_per_step.append(info["launches_per_step"])
            if "no_op_rate" in info:
                noop_rate.append(info["no_op_rate"])

        env.close()

        # With mode 1 + bucket 4 (200% cost), many planets won't have enough ships
        # These should be flagged as invalid but currently are silently dropped
        print(f"\n  [A1] Mode-1 with high bucket: attempted 44 launches per env")
        if launches_per_step:
            mean_launches = np.mean(launches_per_step)
            print(f"       Actual launches/step: {mean_launches:.2f}")
            print(f"       Silent drops: ~{44 - mean_launches:.0f} per env (no invalid penalty)")
        print("  [A1] These dropped launches receive no feedback signal.")


# ============================================================
# A2/A3: Shaping scale and invalid penalty magnitude
# ============================================================

class TestA2A3RewardSignal:
    """Verify that shaping dominates terminal reward and invalid penalty is negligible."""

    def test_reward_scale_comparison(self):
        """Compare V3 vs V2 reward signal magnitudes."""
        import orbit_wars_rs

        v3_shaping = float(orbit_wars_rs.V3_SHAPING_SCALE) if hasattr(orbit_wars_rs, 'V3_SHAPING_SCALE') else 0.2
        v3_invalid = float(orbit_wars_rs.V3_INVALID_PENALTY) if hasattr(orbit_wars_rs, 'V3_INVALID_PENALTY') else 0.0001

        print(f"\n  [A2] V3 shaping scale:   {v3_shaping}")
        print(f"       Terminal win/loss:  ±1.0")
        print(f"       Shaping/terminal:   {v3_shaping / 1.0:.1f}x per unit potential change")
        print(f"       A single capture (ΔΦ≈5) → shaping reward ≈ {5 * v3_shaping:.2f}")
        print(f"       This is {5 * v3_shaping / 1.0 * 100:.0f}% of the terminal reward!")

        print(f"\n  [A3] V3 invalid penalty: {v3_invalid}")
        print(f"       44 invalid actions → penalty = {44 * v3_invalid:.6f}")
        print(f"       vs shaping signal ~{v3_shaping:.3f} per step")
        print(f"       Invalid penalty / shaping = {44 * v3_invalid / v3_shaping:.4f}")
        print("       Invalid actions are ~free — no learning signal to avoid them.")


# ============================================================
# Combined: Proposed fix verification
# ============================================================

class TestProposedFix:
    """Verify that the V2-style unconditional log_prob/entropy fixes the issues."""

    @staticmethod
    def _v2_style_log_prob(dist: OrbitWarsActionDistributionV3, actions: torch.Tensor):
        """V2-style: always include all three distributions, with active-planet normalization."""
        acts = actions.reshape(actions.shape[0], V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS).long()
        per_planet = (
            dist.launch_dist.log_prob(acts[:, :, 0])
            + dist.target_dist.log_prob(acts[:, :, 1])
            + dist.pct_dist.log_prob(acts[:, :, 2])
        )
        return (per_planet * dist._active_planet_mask).sum(dim=1) / dist._n_active_planets

    @staticmethod
    def _v2_style_entropy(dist: OrbitWarsActionDistributionV3):
        """V2-style: always include all three entropies, with active-planet normalization."""
        per_planet = (
            dist.launch_dist.entropy()
            + dist.target_dist.entropy()
            + dist.pct_dist.entropy()
        )
        return (per_planet * dist._active_planet_mask).sum(dim=1) / dist._n_active_planets

    def test_fix_restores_gradient_on_noop(self):
        """Show that V2-style log_prob gives gradients even for noop actions."""
        policy = _make_policy()
        policy.train()
        env = _make_env()
        obs_t, _ = _collect_obs_actions(env, policy, n_steps=2)
        env.close()

        obs_batch = obs_t[:BATCH]
        features = policy.extract_features(obs_batch)
        latent_pi, _ = policy.mlp_extractor(features)
        dist = policy._get_action_dist_from_latent(latent_pi, obs=obs_batch)

        # All noop with V2-style log_prob
        all_noop = torch.zeros(BATCH, V3_ACTION_DIM)
        policy.zero_grad()
        lp = self._v2_style_log_prob(dist, all_noop)
        lp.sum().backward()

        target_grad = policy.action_net.q_proj.weight.grad.clone().abs().mean().item()
        ship_grad = policy.action_net.ship_pct_net[0].weight.grad.clone().abs().mean().item()

        print(f"\n  [FIX] V2-style noop gradient — target: {target_grad:.6f}, ship: {ship_grad:.6f}")
        assert target_grad > 1e-5, (
            f"V2-style should produce non-zero target grad even for noop: {target_grad:.2e}"
        )
        print("  [FIX] CONFIRMED: V2-style log_prob restores gradient flow for noop planets.")

    def test_fix_stabilizes_logprob_magnitude(self):
        """Show that V2-style log_prob has consistent magnitude regardless of launch count."""
        policy = _make_policy()
        policy.eval()
        env = _make_env()
        obs = env.reset()
        env.close()

        obs_t = torch.from_numpy(obs[:1]).float()
        with torch.no_grad():
            features = policy.extract_features(obs_t)
            latent_pi, _ = policy.mlp_extractor(features)
            dist = policy._get_action_dist_from_latent(latent_pi, obs=obs_t)

            base_actions = dist.mode()

            noop_actions = base_actions.clone()
            noop_shaped = noop_actions.reshape(1, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
            noop_shaped[:, :, 0] = 0.0
            noop_actions = noop_shaped.reshape(1, V3_ACTION_DIM)

            launch_actions = base_actions.clone()
            launch_shaped = launch_actions.reshape(1, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
            launch_shaped[:, :, 0] = 2.0
            launch_actions = launch_shaped.reshape(1, V3_ACTION_DIM)

            v3_noop = dist.log_prob(noop_actions).item()
            v3_launch = dist.log_prob(launch_actions).item()
            v2_noop = self._v2_style_log_prob(dist, noop_actions).item()
            v2_launch = self._v2_style_log_prob(dist, launch_actions).item()

        v3_ratio = abs(v3_launch) / max(abs(v3_noop), 0.01)
        v2_ratio = abs(v2_launch) / max(abs(v2_noop), 0.01)

        print(f"\n  [FIX] Log_prob magnitude comparison:")
        print(f"         V3 current — noop: {v3_noop:.1f}, launch: {v3_launch:.1f}, ratio: {v3_ratio:.1f}x")
        print(f"         V2-style   — noop: {v2_noop:.1f}, launch: {v2_launch:.1f}, ratio: {v2_ratio:.1f}x")
        assert v3_noop == pytest.approx(v2_noop, rel=1e-6, abs=1e-5)
        assert v3_launch == pytest.approx(v2_launch, rel=1e-6, abs=1e-5)
        assert v3_ratio == pytest.approx(v2_ratio, rel=1e-6, abs=1e-5)
        print("  [FIX] CONFIRMED: current V3 log_prob already matches V2-style unconditional form.")


class TestV31SunCrossingMask:
    def test_v31_masks_sun_crossing_target_logits(self):
        obs = torch.zeros(1, V3_OBS_DIM)
        mine = obs.reshape(1, V3_OBS_DIM)[:, :V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS].reshape(
            1, V3_MAX_NORMAL_PLANETS, V3_PLANET_FEATS
        )
        enemy = obs.reshape(1, V3_OBS_DIM)[
            :, V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS:2 * V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS
        ].reshape(1, V3_MAX_NORMAL_PLANETS, V3_PLANET_FEATS)
        _put_v3_planet(mine[0], 0, 10.0, 50.0)
        _put_v3_planet(enemy[0], 0, 90.0, 50.0)
        _set_v31_target_mask(obs, 0, V3_MAX_NORMAL_PLANETS, False)

        logits = torch.zeros(1, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_LOGITS_PER_PLANET)
        masked = apply_action_masks_torch_v3_1(logits.reshape(1, -1), obs).reshape(
            1, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_LOGITS_PER_PLANET
        )

        target_offset = V3_1_LAUNCH_CHOICES + V3_MAX_NORMAL_PLANETS
        assert masked[0, 0, target_offset].item() < -1e8
        assert masked[0, 0, 1].item() < -1e8

    def test_v31_keeps_non_crossing_target_logits(self):
        obs = torch.zeros(1, V3_OBS_DIM)
        mine = obs.reshape(1, V3_OBS_DIM)[:, :V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS].reshape(
            1, V3_MAX_NORMAL_PLANETS, V3_PLANET_FEATS
        )
        enemy = obs.reshape(1, V3_OBS_DIM)[
            :, V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS:2 * V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS
        ].reshape(1, V3_MAX_NORMAL_PLANETS, V3_PLANET_FEATS)
        _put_v3_planet(mine[0], 0, 10.0, 10.0)
        _put_v3_planet(enemy[0], 0, 90.0, 10.0)
        _set_v31_target_mask(obs, 0, V3_MAX_NORMAL_PLANETS, True)

        logits = torch.zeros(1, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_LOGITS_PER_PLANET)
        masked = apply_action_masks_torch_v3_1(logits.reshape(1, -1), obs).reshape(
            1, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_LOGITS_PER_PLANET
        )

        target_offset = V3_1_LAUNCH_CHOICES + V3_MAX_NORMAL_PLANETS
        assert masked[0, 0, target_offset].item() == pytest.approx(0.0)
        assert masked[0, 0, 1].item() == pytest.approx(0.0)

    def test_v31_uses_rust_written_exact_target_mask(self):
        env = orbit_wars_rs.VectorizedOrbitWarsV3(num_envs=1, num_agents=2, seed=1, auto_reset=False)
        env.debug_set_state(
            0,
            planets=[
                (0, 0, 10.0, 50.0, 3.0, 100.0, 0.0, 10.0, 50.0, False),
                (1, -1, 90.0, 50.0, 3.0, 5.0, 0.0, 90.0, 50.0, False),
            ],
            fleets=[],
            comets=[],
            angular_velocity=0.0,
            step_count=0,
            next_fleet_id=0,
            next_planet_id=2,
        )
        obs = torch.from_numpy(np.asarray(env.debug_observation(0, 0), dtype=np.float32)).reshape(1, -1)
        logits = torch.zeros(1, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_LOGITS_PER_PLANET)
        masked = apply_action_masks_torch_v3_1(logits.reshape(1, -1), obs).reshape(
            1, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_LOGITS_PER_PLANET
        )
        target_offset = V3_1_LAUNCH_CHOICES + V3_MAX_NORMAL_PLANETS
        assert masked[0, 0, target_offset].item() < -1e8
        assert masked[0, 0, 1].item() < -1e8


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
