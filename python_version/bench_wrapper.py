"""
bench_wrapper.py -- profile the Rust batched env end-to-end.

Primary modes:
    python bench_wrapper.py raw
    python bench_wrapper.py step_compile
    python bench_wrapper.py vecenv
    python bench_wrapper.py onnx
    python bench_wrapper.py sweep_agents
    python bench_wrapper.py sweep_envs
    python bench_wrapper.py scripted
    python bench_wrapper.py profile raw
"""
from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning, module="torch.onnx")

import numpy as np
import torch
import torch.nn as nn

import orbit_wars_rs
from orbit_env import (
    ACTION_CHANNELS,
    ACTION_DIM,
    ACTION_LOGITS_PER_PLANET,
    MAX_PLANETS,
    OBS_DIM,
    ONNXOpponent,
    RustOrbitWarsVecEnv,
    resolve_opponent,
)

NUM_ENVS = 128
N_STEPS = 512
SEED = 42
SCRIPTED_NAMES = [
    "noop",
    "noop_terrible",
    "starter",
    "center_obsessed",
    "one_more_planet_shuttle",
    "one_ship_enemy",
    "strongest_enemy_suicide",
    "delayed_starter_5pct_step200",
    "one_ship_neutral",
]


class _DummyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_dim = MAX_PLANETS * ACTION_LOGITS_PER_PLANET
        self.net = nn.Linear(OBS_DIM, self.action_dim)

    def forward(self, obs):
        batch = obs.shape[0]
        logits = self.net(obs).reshape(batch, self.action_dim)
        return (logits,)


def _ensure_dummy_onnx(path: str = "dummy_bench.onnx") -> str:
    if not os.path.exists(path):
        print(f"Creating dummy ONNX policy at {path!r} ...")
        model = _DummyPolicy().eval()
        dummy = torch.zeros((1, OBS_DIM), dtype=torch.float32)
        torch.onnx.export(
            model,
            dummy,
            path,
            input_names=["obs"],
            output_names=["logits"],
            dynamic_axes={"obs": {0: "batch_size"}, "logits": {0: "batch_size"}},
            opset_version=18,
            dynamo=False,
        )
    return path


def _fmt_result(
    *,
    label: str,
    num_envs: int,
    n_steps: int,
    num_agents: int,
    dt: float,
    extra: str = "",
) -> str:
    total = num_envs * n_steps
    steps_per_sec = total / dt
    batch_ms = dt * 1000.0 / n_steps
    suffix = f"  {extra}" if extra else ""
    return (
        f"{label},envs={num_envs},steps={n_steps},agents={num_agents},"
        f"steps_per_sec={steps_per_sec:,.0f},batch_ms={batch_ms:.2f}{suffix}"
    )


def _profile(func, *args, n_steps: int = 50, **kwargs) -> None:
    kwargs["n_steps"] = n_steps
    prof = cProfile.Profile()
    prof.enable()
    func(*args, **kwargs)
    prof.disable()
    stream = io.StringIO()
    pstats.Stats(prof, stream=stream).sort_stats("cumulative").print_stats(30)
    print(stream.getvalue())


def bench_raw(num_envs: int = NUM_ENVS, n_steps: int = N_STEPS, num_agents: int = 4) -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=num_envs, num_agents=num_agents, seed=SEED, auto_reset=True
    )
    actions = np.full((num_envs, num_agents, ACTION_DIM), -1.0, dtype=np.float64)
    env.reset()
    for _ in range(10):
        env.step(actions)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        env.step(actions)
    dt = time.perf_counter() - t0
    print(_fmt_result(label="raw", num_envs=num_envs, n_steps=n_steps, num_agents=num_agents, dt=dt))


def bench_step_compile(
    num_envs: int = NUM_ENVS,
    n_steps: int = N_STEPS,
    num_agents: int = 4,
    with_opp_obs: bool = True,
) -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=num_envs, num_agents=num_agents, seed=SEED, auto_reset=True
    )
    nn_buf = np.zeros((num_envs, num_agents, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)
    env.reset_learner(0)
    runner = env.step_compile if with_opp_obs else env.step_compile_train
    for _ in range(10):
        runner(nn_buf, 0)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        runner(nn_buf, 0)
    dt = time.perf_counter() - t0
    label = "step_compile" if with_opp_obs else "step_compile_train"
    print(_fmt_result(label=label, num_envs=num_envs, n_steps=n_steps, num_agents=num_agents, dt=dt))


def bench_onnx(num_envs: int = NUM_ENVS, n_steps: int = N_STEPS, num_agents: int = 4) -> None:
    path = _ensure_dummy_onnx()
    opp = ONNXOpponent(path, deterministic=False)
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=num_envs, num_agents=num_agents, seed=SEED, auto_reset=True
    )
    nn_buf = np.empty((num_envs, num_agents, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)
    r0 = env.reset_learner(0)
    opp_obs = np.asarray(r0["opp_obs"])
    for _ in range(5):
        nn_buf[:, 0].fill(0.0)
        nn_buf[:, 1:] = opp(opp_obs)
        r = env.step_compile(nn_buf, 0)
        opp_obs = np.asarray(r["opp_obs"])
    t0 = time.perf_counter()
    for _ in range(n_steps):
        nn_buf[:, 0].fill(0.0)
        nn_buf[:, 1:] = opp(opp_obs)
        r = env.step_compile(nn_buf, 0)
        opp_obs = np.asarray(r["opp_obs"])
    dt = time.perf_counter() - t0
    print(_fmt_result(label="onnx", num_envs=num_envs, n_steps=n_steps, num_agents=num_agents, dt=dt))


def bench_vecenv(
    num_envs: int = NUM_ENVS,
    n_steps: int = N_STEPS,
    num_agents: int = 4,
    opponent_fn: str | None = "rust_random",
    seed: int = SEED,
) -> None:
    vec = RustOrbitWarsVecEnv(
        num_envs=num_envs,
        num_players=num_agents,
        opponent_fn=opponent_fn,
        seed=seed,
        auto_reset=True,
    )
    vec.reset()
    learner_actions = np.random.uniform(-1.0, 1.0, size=(num_envs, MAX_PLANETS, 3)).astype(np.float32)
    for _ in range(5):
        vec.step_async(learner_actions)
        vec.step_wait()
    t0 = time.perf_counter()
    last = None
    for _ in range(n_steps):
        vec.step_async(learner_actions)
        last = vec.step_wait()
    dt = time.perf_counter() - t0
    label = f"vecenv[{opponent_fn}]"
    extra = ""
    if last is not None:
        _, rew, done, _ = last
        extra = f"dones={int(done.sum())}/{num_envs},reward0={float(rew[0]):.4f}"
    print(_fmt_result(label=label, num_envs=num_envs, n_steps=n_steps, num_agents=num_agents, dt=dt, extra=extra))


def bench_windowed_scripted(
    opponent_name: str,
    num_envs: int = NUM_ENVS,
    num_agents: int = 4,
    total_steps: int = 200,
    window: int = 20,
) -> None:
    vec = RustOrbitWarsVecEnv(
        num_envs=num_envs,
        num_players=num_agents,
        opponent_fn=resolve_opponent(opponent_name),
        seed=SEED,
        auto_reset=True,
    )
    vec.reset()
    learner_actions = np.zeros((num_envs, MAX_PLANETS, 3), dtype=np.float32)
    times: list[float] = []
    for _ in range(total_steps):
        t0 = time.perf_counter()
        vec.step_async(learner_actions)
        vec.step_wait()
        times.append(time.perf_counter() - t0)
    for start in range(0, total_steps, window):
        chunk = times[start : start + window]
        avg = sum(chunk) / len(chunk)
        print(
            f"scripted_window,name={opponent_name},envs={num_envs},agents={num_agents},"
            f"step_range={start + 1}-{start + len(chunk)},steps_per_sec={num_envs / avg:,.0f},batch_ms={avg * 1000:.2f}"
        )


def bench_scripted(num_envs: int = NUM_ENVS, n_steps: int = 100, num_agents: int = 4) -> None:
    learner_actions = np.zeros((num_envs, MAX_PLANETS, 3), dtype=np.float32)
    for name in SCRIPTED_NAMES:
        vec = RustOrbitWarsVecEnv(
            num_envs=num_envs,
            num_players=num_agents,
            opponent_fn=resolve_opponent(name),
            seed=SEED,
            auto_reset=True,
        )
        vec.reset()
        for _ in range(5):
            vec.step_async(learner_actions)
            vec.step_wait()
        t0 = time.perf_counter()
        for _ in range(n_steps):
            vec.step_async(learner_actions)
            vec.step_wait()
        dt = time.perf_counter() - t0
        print(_fmt_result(label=f"scripted[{name}]", num_envs=num_envs, n_steps=n_steps, num_agents=num_agents, dt=dt))


def sweep_agents(num_envs: int = NUM_ENVS, n_steps: int = 200) -> None:
    for num_agents in (2, 4):
        bench_step_compile(num_envs=num_envs, n_steps=n_steps, num_agents=num_agents)
        bench_step_compile(
            num_envs=num_envs,
            n_steps=n_steps,
            num_agents=num_agents,
            with_opp_obs=False,
        )


def sweep_envs(num_agents: int = 4, n_steps: int = 100) -> None:
    for num_envs in (128, 256, 512, 1024, 2048, 4096):
        bench_step_compile(num_envs=num_envs, n_steps=n_steps, num_agents=num_agents)
        bench_step_compile(
            num_envs=num_envs,
            n_steps=n_steps,
            num_agents=num_agents,
            with_opp_obs=False,
        )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Orbit Wars env paths")
    parser.add_argument("mode", nargs="?", default="vecenv")
    parser.add_argument("target", nargs="?", default="")
    parser.add_argument("--num-envs", type=int, default=NUM_ENVS)
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument("--num-agents", type=int, default=4)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--total-steps", type=int, default=200)
    parser.add_argument("--opponent", type=str, default="center_obsessed")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    mode = args.mode
    if mode == "profile":
        target = args.target or "raw"
        fn_map = {
            "raw": bench_raw,
            "step_compile": bench_step_compile,
            "step_compile_train": lambda **kw: bench_step_compile(with_opp_obs=False, **kw),
            "onnx": bench_onnx,
            "vecenv": bench_vecenv,
        }
        fn = fn_map.get(target)
        if fn is None:
            print(f"Unknown profile target {target!r}")
            return 1
        _profile(fn, num_envs=args.num_envs, n_steps=min(args.n_steps, 50), num_agents=args.num_agents)
    elif mode == "raw":
        bench_raw(num_envs=args.num_envs, n_steps=args.n_steps, num_agents=args.num_agents)
    elif mode == "step_compile":
        bench_step_compile(num_envs=args.num_envs, n_steps=args.n_steps, num_agents=args.num_agents)
    elif mode == "step_compile_train":
        bench_step_compile(
            num_envs=args.num_envs,
            n_steps=args.n_steps,
            num_agents=args.num_agents,
            with_opp_obs=False,
        )
    elif mode == "onnx":
        bench_onnx(num_envs=args.num_envs, n_steps=args.n_steps, num_agents=args.num_agents)
    elif mode == "vecenv":
        bench_vecenv(num_envs=args.num_envs, n_steps=args.n_steps, num_agents=args.num_agents)
    elif mode == "vecenv_none":
        bench_vecenv(
            num_envs=args.num_envs,
            n_steps=args.n_steps,
            num_agents=args.num_agents,
            opponent_fn=None,
        )
    elif mode == "sweep_agents":
        sweep_agents(num_envs=args.num_envs, n_steps=args.n_steps)
    elif mode == "sweep_envs":
        sweep_envs(num_agents=args.num_agents, n_steps=args.n_steps)
    elif mode == "scripted":
        bench_scripted(num_envs=args.num_envs, n_steps=args.n_steps, num_agents=args.num_agents)
    elif mode == "scripted_window":
        bench_windowed_scripted(
            opponent_name=args.opponent,
            num_envs=args.num_envs,
            num_agents=args.num_agents,
            total_steps=args.total_steps,
            window=args.window,
        )
    else:
        print(
            "Unknown mode. Use: raw | step_compile | step_compile_train | onnx | vecenv | "
            "vecenv_none | sweep_agents | sweep_envs | scripted | scripted_window | profile"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
