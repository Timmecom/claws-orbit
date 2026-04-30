from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import orbit_wars_rs
from test_agents_v1.arena_core import run_series


if importlib.util.find_spec("kaggle_environments") is None:
    pytest.skip("kaggle_environments not installed", allow_module_level=True)

from kaggle_environments import make


def _write_agent(path: Path, target_first_enemy: bool) -> Path:
    path.write_text(
        "import math\n"
        "def agent(obs):\n"
        "    planets = obs['planets'] if isinstance(obs, dict) else obs.planets\n"
        "    player = int(obs['player'] if isinstance(obs, dict) else obs.player)\n"
        "    mine = [p for p in planets if int(p[1]) == player]\n"
        "    enemy = [p for p in planets if int(p[1]) != player]\n"
        "    if not mine or not enemy:\n"
        "        return []\n"
        f"    src = mine[{0 if target_first_enemy else -1}]\n"
        f"    tgt = enemy[{0 if target_first_enemy else -1}]\n"
        "    angle = math.atan2(float(tgt[3]) - float(src[3]), float(tgt[2]) - float(src[2]))\n"
        "    ships = max(1, int(float(src[5]) * 0.5))\n"
        "    return [[int(src[0]), angle, ships]]\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("players", [2, 4])
def test_native_arena_and_kaggle_interpreter_agree_on_winner_smoke(tmp_path: Path, players: int) -> None:
    agents = [
        str(_write_agent(tmp_path / f"agent_{i}.py", target_first_enemy=(i % 2 == 0)))
        for i in range(players)
    ]
    seed_base = 17
    seed_probe = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=1, num_agents=players, seed=seed_base, auto_reset=False
    )
    episode_seed = int(seed_probe.debug_episode_seed(0))

    native = run_series(
        agent_specs=agents,
        games=1,
        players=players,
        deterministic=True,
        seed_base=seed_base,
        parallel_envs=1,
    )[0]

    env = make(
        "orbit_wars",
        configuration={"seed": episode_seed, "episodeSteps": 500, "shipSpeed": 6, "cometSpeed": 4},
        debug=True,
    )
    env.run(agents)
    final = env.steps[-1]
    kaggle_rewards = [float(state.reward) for state in final]
    kaggle_winners = [idx for idx, reward in enumerate(kaggle_rewards) if reward == max(kaggle_rewards)]

    native_reward_shape = sorted(
        1.0 if seat in native["winner_seats"] else -1.0 for seat in range(players)
    )
    assert native["done"] is True
    assert len(native["winner_seats"]) == len(kaggle_winners)
    assert native_reward_shape == sorted(kaggle_rewards)
