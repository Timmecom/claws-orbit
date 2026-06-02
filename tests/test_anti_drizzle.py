"""Tests for the anti-drizzle reward features.

Option 1: `set_anti_drizzle_lambda` adds a direct reward penalty for holding
tiny fleets. Option 2: `set_consolidation_coef` folds a fragmentation term into
the shaping potential Φ. Both default to 0.0 (a bit-exact no-op).

The penalties only change the *reward*, never the env dynamics, so two
identically-seeded envs stepped with identical actions stay in lockstep on
planets/fleets and differ only on the reward channel.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / "python_version"
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))

import orbit_wars_rs as rs

N = int(rs.V3_MAX_NORMAL_PLANETS)
NUM_ENVS = 4
NUM_AGENTS = 4
STEPS = 30


def make_env(seed=0, lam=0.0, coef=0.0):
    e = rs.VectorizedOrbitWarsV3(
        num_envs=NUM_ENVS, num_agents=NUM_AGENTS, seed=seed, auto_reset=False
    )
    e.reset_learner(0)
    if lam:
        e.set_anti_drizzle_lambda(lam)
    if coef:
        e.set_consolidation_coef(coef)
    return e


# All seats are driven by a Rust rule agent (which emits legal launches), so
# real fleets form and the learner seat actually accrues drizzle weight. The
# nn_actions are ignored for rule-controlled seats, so we pass zeros.
RULE_AGENTS = {i: "bleed_03b" for i in range(NUM_AGENTS)}
# Asymmetric seats for the Option 2 (PBRS) test: because the consolidation term
# is folded into the zero-sum-centered potential Φ, it only moves the reward to
# the extent the learner's fragmentation differs from the seat mean. With four
# identical agents that difference is ~0 (and the reward stays near 0); with
# distinct agents the learner deviates and the term is clearly visible — which
# mirrors real training, where the learner drizzles more than its opponents.
ASYM_AGENTS = {0: "bleed_03b", 1: "greedy_expand", 2: "pressure", 3: "bleed_basic"}
ZERO_ACTIONS = np.zeros((NUM_ENVS, NUM_AGENTS, N, 3), dtype=np.float32)


def run(env, actions=ZERO_ACTIONS, steps=STEPS, agents=RULE_AGENTS):
    """Step `env` `steps` times; return (per-step reward array, per-step fleet snapshots)."""
    rewards = []
    fleets = []
    total_fleets = 0
    for _ in range(steps):
        res = env.step_compile(actions, 0, rust_rule_agents=agents)
        rewards.append(np.asarray(res["reward"], dtype=np.float64).copy())
        snap = [env.debug_get_fleets(i) for i in range(NUM_ENVS)]
        total_fleets += sum(len(f) for f in snap)
        fleets.append(snap)
    return np.array(rewards), fleets, total_fleets


def fleets_equal(fa, fb):
    for a_envs, b_envs in zip(fa, fb):
        for a, b in zip(a_envs, b_envs):
            if a != b:
                return False
    return True


def test_setters_and_clamps():
    e = make_env()
    assert e.anti_drizzle_lambda == 0.0
    assert e.consolidation_coef == 0.0
    e.set_anti_drizzle_lambda(0.05)
    e.set_consolidation_coef(0.2)
    assert e.anti_drizzle_lambda == pytest.approx(0.05, abs=1e-6)
    assert e.consolidation_coef == pytest.approx(0.2)
    e.set_anti_drizzle_lambda(-1.0)  # clamped to >= 0
    e.set_consolidation_coef(-3.0)
    assert e.anti_drizzle_lambda == 0.0
    assert e.consolidation_coef == 0.0


def test_defaults_are_noop():
    base_r, base_f, nf = run(make_env(seed=7))
    same_r, same_f, _ = run(make_env(seed=7, lam=0.0, coef=0.0))
    assert nf > 0  # the rule agents actually launched fleets
    assert np.allclose(base_r, same_r)
    assert fleets_equal(base_f, same_f)


def test_anti_drizzle_lambda_penalizes_without_changing_dynamics():
    base_r, base_f, nf = run(make_env(seed=3))
    pen_r, pen_f, _ = run(make_env(seed=3, lam=0.1))

    assert nf > 0
    # Dynamics unchanged: identical fleets at every step.
    assert fleets_equal(base_f, pen_f)
    # The penalty only ever subtracts (never raises) reward.
    assert np.all(pen_r <= base_r + 1e-6)
    # Tiny fleets are present, so the total is strictly lower.
    assert pen_r.sum() < base_r.sum() - 1e-4
    # A larger lambda penalizes at least as much.
    big_r, _, _ = run(make_env(seed=3, lam=0.5))
    assert big_r.sum() <= pen_r.sum() + 1e-6


def test_consolidation_coef_changes_potential_not_dynamics():
    base_r, base_f, nf = run(make_env(seed=5), steps=40, agents=ASYM_AGENTS)
    pbrs_r, pbrs_f, _ = run(make_env(seed=5, coef=0.5), steps=40, agents=ASYM_AGENTS)

    assert nf > 0
    assert fleets_equal(base_f, pbrs_f)  # Φ term does not change dynamics
    # The shaping term changes the reward stream once the learner's fragmentation
    # diverges from the seat mean.
    assert not np.allclose(base_r, pbrs_r)
