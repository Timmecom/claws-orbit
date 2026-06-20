"""Assemble windows across many replays into train/val arrays.

The split is BY GAME (never by step): windows from the same replay overlap by 9
steps and are highly correlated, so a per-row split would leak the validation
set into training and report a fantasy score.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import VAL_FRACTION, RANDOM_SEED, HORIZON
from .data.replays import load_replay
from .features.windows import replay_windows
from .targets import target_names

ROOT = Path(__file__).resolve().parents[2]
EPISODES_DIR = ROOT / "outlook" / "data" / "episodes"


@dataclass
class Dataset:
    X_train: np.ndarray          # (n, WINDOW, F)
    y_train: np.ndarray          # (n, T)
    X_val: np.ndarray
    y_val: np.ndarray
    feature_names: list[str]
    target_names: list[str]
    n_games: int
    n_games_val: int

    def flat_train(self) -> np.ndarray:
        return self.X_train.reshape(self.X_train.shape[0], -1)

    def flat_val(self) -> np.ndarray:
        return self.X_val.reshape(self.X_val.shape[0], -1)


def build_dataset(mode: str = "4p", limit: int | None = None) -> Dataset:
    """Load episodes for ``mode`` (e.g. '4p'), window them, split by game."""
    files = sorted((EPISODES_DIR / mode).glob("episode-*.json"))
    if limit:
        files = files[:limit]
    if not files:
        raise FileNotFoundError(f"no episodes under {EPISODES_DIR / mode}")

    per_game = []          # (X, y) per game
    feat_names = None
    seats = None
    for f in files:
        replay = load_replay(f)
        X, y, names, game_seats = replay_windows(replay)
        if X is None or len(X) == 0:
            continue
        feat_names = names
        seats = game_seats
        per_game.append((X, y))

    if not per_game:
        raise RuntimeError("no windows produced")

    # by-game split
    rng = np.random.default_rng(RANDOM_SEED)
    n_games = len(per_game)
    idx = rng.permutation(n_games)
    n_val = max(1, int(round(n_games * VAL_FRACTION)))
    val_games = set(idx[:n_val].tolist())

    Xtr, ytr, Xva, yva = [], [], [], []
    for gi, (X, y) in enumerate(per_game):
        if gi in val_games:
            Xva.append(X); yva.append(y)
        else:
            Xtr.append(X); ytr.append(y)

    return Dataset(
        X_train=np.concatenate(Xtr), y_train=np.concatenate(ytr),
        X_val=np.concatenate(Xva), y_val=np.concatenate(yva),
        feature_names=feat_names,
        target_names=target_names(len(seats)),
        n_games=n_games, n_games_val=n_val,
    )
