# run_v1 — 2026-05-01

claws-orbit の最初の本番学習。`train_self_play_aut.py` の curriculum を全 40 gen 完走させ、Kaggle に提出した実験。

claws-orbit's first full training run. Completed all 40 gens of the `train_self_play_aut.py` curriculum and submitted the result to Kaggle.

---

## サマリー / Summary

| 項目 / Item | 値 / Value |
|---|---|
| 開始 / Started | 2026-05-01 00:58 JST |
| 完了 / Finished | 2026-05-01 06:16 JST |
| 所要 / Wall time | 5h17m |
| 計算ノード / Compute node | `isws-dnnserver02` (Ubuntu 20.04, AMD EPYC 7453 56-core, A100 80GB MIG 7g.79gb, 1TB RAM) |
| Python | 3.12.13 / PyTorch 2.7.1+cu118 |
| Rust env | `orbit_wars_rs` 0.1.0 (`maturin develop --release`) |
| カリキュラム / Curriculum | Phase 1 → 2 → 4 → 5 (40 gens) |
| 1 gen = timesteps | 2,000,000 |
| 累積 timesteps / Total timesteps | 80,000,000 |
| num-envs | 4096 |
| num-players | 4 |
| n-steps | 500 |
| batch-size | 8192 |
| learning-rate | 2e-4 |

---

## ディレクトリ構成 / Directory layout

```
run_v1_2026-05-01/
├── README.md                      ← このファイル / this file
├── training.log                   stdout/stderr
├── training.pid                   起動時のPID情報 / startup PID info
├── tb_logs/run_v1/                TensorBoard event files (40 sub-runs)
├── checkpoints/run_v1/            40 gen の最終 ckpt + 各 gen 10 個の中間 ckpt
│                                  (per-gen final + 10 intermediate ckpts)
│                                  ★ git 除外 (54GB) — gitignored
├── training_charts/               時刻付きの学習曲線 PNG (latest.png は symlink)
│                                  timestamped progress charts (latest.png is a symlink)
└── submission/
    └── run_v1_gen32.tar.gz        Kaggle に提出した tar.gz / Kaggle-submitted tarball
                                   (gen 32, stochastic policy)
```

---

## 相手別の最終勝率 / Final win rate by opponent

最終 gen 時点での learner policy の対 heuristic 勝率(単一 gen 結果なのでノイズ ±0.05 程度を想定)。

Win rate of the learner policy at its last appearance against each opponent (single-gen estimate, noise ±0.05).

| Opponent | 学習回数 / Runs | 最終 gen 勝率 / Last win | 平均 / Avg |
|---|---:|---:|---:|
| `noop` | 4 | **0.99** | 0.99 |
| `noop_terrible` | 2 | **0.81** | 0.81 |
| `delayed_starter_5pct_step200` | 2 | **0.81** | 0.81 |
| `center_obsessed` | 7 | **0.75** | 0.71 |
| `one_more_planet_shuttle` | 2 | **0.72** | 0.69 |
| `strongest_enemy_suicide` | 4 | **0.53** | 0.51 |
| `one_ship_neutral` | 3 | **0.45** | 0.49 |
| `one_ship_enemy` | 2 | **0.29** | 0.27 |
| **`starter`** | **14** | **0.18** | 0.16 |

### 達成度 / Achievements

- 弱〜中強度の 5 種類のヒューリスティックを撃破 (勝率 0.7+)
- noop 相手に事実上完封
- カリキュラム再循環時 (gen 12 で再 noop など) でも以前の知識を保持 → 壊滅的忘却なし

- Beat 5 weak-to-mid heuristics with win rates ≥ 0.7
- Effectively shuts out `noop`
- When the curriculum recycles old opponents (e.g. `noop` at gen 12 again), the policy still wins → **no catastrophic forgetting**

### 残った課題 / Remaining gaps

- **`starter` 相手で勝率 0.11–0.24 の壁**(14 gen 投じても突破できず)
- `one_ship_enemy` (0.29) も同種の苦手相手
- 議論まとめ §2.2 で言及されていた「ヒューリスティックの壁」に予想通り当たった

- **`starter` is a wall: stuck at 0.11–0.24 win rate even after 14 gens** of training against it
- `one_ship_enemy` (0.29) is in the same hard-opponent cluster
- Hits the well-known "heuristic wall" called out in `notes/rl_discussion_summary.md` §2.2

---

## starter 勝率履歴 / `starter` win-rate history

カリキュラム中で `starter` 相手の gen を抽出。改善トレンドはなく、ピークは **gen 32**(0.24)。

All gens whose opponent is `starter`. There is no clear improvement trend; the peak is **gen 32 at 0.24**.

| gen | win | gen | win |
|---|---|---|---|
| 10 | 0.15 | 25 | 0.11 |
| 11 | 0.11 | 26 | 0.14 |
| 20 | 0.18 | 28 | 0.13 |
| 21 | 0.19 | 30 | 0.14 |
| 22 | 0.14 | **32** | **0.24** ★最高 / peak |
| 23 | 0.18 | 34 | 0.16 |
|    |     | 36 | 0.22 |
|    |     | 38 | 0.18 |

現カリキュラムでは starter 突破は難しい。

The current curriculum cannot break the `starter` wall.

---

## Kaggle 提出 / Kaggle submission

- ファイル / File: [submission/run_v1_gen32.tar.gz](submission/run_v1_gen32.tar.gz) (614KB)
- gen: 32 (starter 勝率最高 / highest starter win rate)
- policy mode: stochastic (sidecar `recommended_policy_mode` 準拠 / per checkpoint sidecar)
- 提出日時 / Submitted at: 2026-04-30 22:15:29 UTC
- メッセージ / Submission message: `"run_v1 gen32 stochastic — starter 0.24 (best), center_obsessed 0.75, 80M PPO steps over 40-gen curriculum"`
- 状態 / Status: PENDING (matchmaking 待ち / awaiting matchmaking)
- 確認コマンド / Status command: `kaggle competitions submissions orbit-wars`

過去 submission のベースライン / Prior submission baseline:
- `smoke5__20_det.tar.gz` 最終回 (2026-04-30 18:38) の public score = **1098.2**

---

## 再現コマンド / Reproduce

```bash
cd /home/st6324034/orbit/claws-orbit
CUDA_VISIBLE_DEVICES=0 ../.venv/bin/python python_version/train_self_play_aut.py \
    --run-name run_v1 --num-envs 4096 --num-players 2 \
    --total-timesteps 2000000 --batch-size 8192 --learning-rate 2e-4 \
    --save-dir checkpoints/run_v1 --log-dir tb_logs
```

CLI の `--num-players 2` はあくまでデフォルト値で、phase ごとの設定 (4P) が上書きする。

The CLI flag `--num-players 2` is just a default; each phase config overrides it (forces 4P).

---

## 次の打ち手 / Next steps

議論まとめ ([notes/rl_discussion_summary.md](../../../notes/rl_discussion_summary.md)) §9 と一致 / aligned with the discussion summary §9:

1. **Self-play 第二段階 / Self-play stage 2**
   - gen 32 を seed に DRL fine-tune
   - 固定ヒューリスティック相手では starter 超えが困難なため、自己対戦で方策探索の幅を広げる
   - Seed the next run with gen 32 and run DRL fine-tuning via self-play. Fixed heuristic opponents cannot push past `starter`; self-play opens up the search space.

2. **Reward shaping 強化 / Stronger reward shaping**
   - Tom が議論で紹介していた「攻撃結果に正負両方の event-based reward」「惑星所有変更の shaping」を導入
   - Add Tom's event-based shaping (positive/negative on attack outcomes, planet-ownership changes) instead of relying only on terminal reward

3. **Curriculum 再設計 / Curriculum redesign**
   - Phase 4 を「starter 単独」から「starter 高難度 + 軽い self-play mix」に書き換え
   - Replace the all-`starter` Phase 4 with a mixed `starter + light self-play` schedule

4. **starter 専用 BC warmstart / Behavior cloning warm start vs. `starter`**
   - starter 系のリプレイ (top25_data など) から模倣学習で土台を作り、そこから DRL で finetune
   - Imitation-pretrain on `starter`-class replays (e.g. the top-25 replay collection in `top25_data/`), then DRL fine-tune from that warm start
