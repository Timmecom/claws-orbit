from __future__ import annotations

import orbit_wars_rs


def _lcg_step(seed: int) -> int:
    return (seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)


def test_reset_seed_sequence_uses_lcg_after_first_episode() -> None:
    seed = 17
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=1,
        num_agents=2,
        seed=seed,
        auto_reset=False,
    )

    observed = [int(env.debug_episode_seed(0))]
    for _ in range(4):
        env.reset_learner(0)
        observed.append(int(env.debug_episode_seed(0)))

    expected = [seed, seed]
    cur = seed
    for _ in range(3):
        cur = _lcg_step(cur)
        expected.append(cur)

    assert observed == expected


def test_neighboring_env_public_seeds_keep_distinct_reset_sequences() -> None:
    env_a = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=1,
        num_agents=2,
        seed=17,
        auto_reset=False,
    )
    env_b = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=1,
        num_agents=2,
        seed=18,
        auto_reset=False,
    )

    seq_a = [int(env_a.debug_episode_seed(0))]
    seq_b = [int(env_b.debug_episode_seed(0))]
    for _ in range(4):
        env_a.reset_learner(0)
        env_b.reset_learner(0)
        seq_a.append(int(env_a.debug_episode_seed(0)))
        seq_b.append(int(env_b.debug_episode_seed(0)))

    assert seq_a != seq_b
    assert len(set(seq_a).intersection(seq_b)) == 0
