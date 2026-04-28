from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import orbit_wars_rs
from orbit_contract import seat_ordered_planet_indices
from test_agents_v1.arena_core import run_series
from test_agents_v1.kaggle_script_adapter import _build_kaggle_obs, _moves_to_action_row


def _make_env(
    num_agents: int,
    planets: list[tuple],
    *,
    comets: list[tuple] | None = None,
) -> orbit_wars_rs.VectorizedOrbitWars:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=num_agents, seed=1, auto_reset=False)
    env.debug_set_state(
        0,
        planets=planets,
        fleets=[],
        comets=comets or [],
        angular_velocity=0.0,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=len(planets),
    )
    return env


def test_kaggle_obs_preserves_comet_paths() -> None:
    comets = [([1], [[(80.0, 20.0), (76.0, 24.0), (72.0, 28.0)]], 0)]
    env = _make_env(
        2,
        [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, -1, 80.0, 20.0, 1.0, 40.0, 1.0, -99.0, -99.0, True),
            (2, 1, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
        ],
        comets=comets,
    )
    obs = _build_kaggle_obs(env, 0, 0)
    assert obs["comet_planet_ids"] == [1]
    assert obs["comets"][0]["planet_ids"] == [1]
    assert obs["comets"][0]["paths"][0][1] == [76.0, 24.0]


def test_kaggle_adapter_uses_canonical_source_slot_and_preserves_source_id() -> None:
    seat = 1
    source_id = 11
    env = _make_env(
        2,
        [
            (11, seat, 20.0, 20.0, 3.0, 50.0, 1.0, 20.0, 20.0, False),
            (7, seat, 80.0, 80.0, 3.0, 50.0, 1.0, 80.0, 80.0, False),
            (3, -1, 80.0, 20.0, 3.0, 10.0, 1.0, 80.0, 20.0, False),
            (4, 0, 10.0, 10.0, 3.0, 10.0, 1.0, 10.0, 10.0, False),
        ],
    )
    obs = _build_kaggle_obs(env, 0, seat)
    row = _moves_to_action_row([[source_id, 0.0, 20.0]], obs, seat, 0.0)
    planets = list(env.debug_get_planets(0))
    mine, _ = seat_ordered_planet_indices(planets, obs["initial_planets"], seat, 2, orbit_wars_rs.BOARD_SIZE)
    expected_slot = next(idx for idx, planet_idx in enumerate(mine) if int(planets[planet_idx][0]) == source_id)
    launched_slots = np.flatnonzero(row[:, 0] > 0.5)
    assert launched_slots.tolist() == [expected_slot]

    actions = np.zeros((1, 2, orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)
    actions[0, seat] = row
    env.step_compile(actions, learner_idx=0)
    fleets = list(env.debug_get_fleets(0))
    assert len(fleets) == 1
    assert int(fleets[0][5]) == source_id


def test_kaggle_adapter_uses_canonical_target_slot_in_four_player_mode() -> None:
    seat = 1
    target_id = 4
    env = _make_env(
        4,
        [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, seat, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (8, -1, 30.0, 30.0, 3.0, 10.0, 1.0, 30.0, 30.0, False),
            (4, -1, 20.0, 10.0, 3.0, 10.0, 1.0, 20.0, 10.0, False),
        ],
    )
    obs = _build_kaggle_obs(env, 0, seat)
    src = next(planet for planet in obs["planets"] if int(planet[0]) == 1)
    tgt = next(planet for planet in obs["planets"] if int(planet[0]) == target_id)
    angle = math.atan2(float(tgt[3]) - float(src[3]), float(tgt[2]) - float(src[2]))
    row = _moves_to_action_row([[1, angle, 50.0]], obs, seat, 0.0)

    planets = list(env.debug_get_planets(0))
    _, enemy = seat_ordered_planet_indices(planets, obs["initial_planets"], seat, 4, orbit_wars_rs.BOARD_SIZE)
    expected_enemy_slot = next(idx for idx, planet_idx in enumerate(enemy) if int(planets[planet_idx][0]) == target_id)

    launched_slots = np.flatnonzero(row[:, 0] > 0.5)
    assert launched_slots.size == 1
    chosen_target_slot = int(row[launched_slots[0], 1])
    assert chosen_target_slot == orbit_wars_rs.MAX_PLANETS + expected_enemy_slot


def _write_kaggle_agent(tmp_path: Path) -> Path:
    agent_path = tmp_path / "kaggle_agent.py"
    agent_path.write_text(
        "import math\n"
        "def agent(obs):\n"
        "    player = obs['player'] if isinstance(obs, dict) else obs.player\n"
        "    planets = obs['planets'] if isinstance(obs, dict) else obs.planets\n"
        "    mine = [p for p in planets if int(p[1]) == int(player)]\n"
        "    enemy = [p for p in planets if int(p[1]) != int(player)]\n"
        "    if not mine or not enemy:\n"
        "        return []\n"
        "    src = mine[0]\n"
        "    tgt = enemy[0]\n"
        "    angle = math.atan2(float(tgt[3]) - float(src[3]), float(tgt[2]) - float(src[2]))\n"
        "    return [[int(src[0]), angle, float(src[5])]]\n",
        encoding="utf-8",
    )
    return agent_path


def test_kaggle_python_agent_runs_end_to_end_in_native_arena_2p_and_4p(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KAGGLE_ADAPTER_WORKERS", "0")
    agent_path = _write_kaggle_agent(tmp_path)

    results_2p = run_series(
        agent_specs=[str(agent_path), "random"],
        games=1,
        players=2,
        deterministic=True,
    )
    assert len(results_2p) == 1
    assert results_2p[0]["done"] is True
    assert results_2p[0]["winner_labels"]

    results_4p = run_series(
        agent_specs=[str(agent_path), "random"],
        games=1,
        players=4,
        fill="random",
        deterministic=True,
    )
    assert len(results_4p) == 1
    assert results_4p[0]["done"] is True
    assert results_4p[0]["winner_labels"]
