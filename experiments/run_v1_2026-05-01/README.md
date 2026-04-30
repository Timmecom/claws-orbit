# run_v1 — 2026-05-01

claws-orbit の最初の本番学習。`train_self_play_aut.py` の curriculum を全 40 gen 完走させ、Kaggle に提出した実験。

## サマリー

| 項目 | 値 |
|---|---|
| 開始 | 2026-05-01 00:58 JST |
| 完了 | 2026-05-01 06:16 JST |
| 所要 | 5h17m |
| 計算ノード | `isws-dnnserver02` (Ubuntu 20.04, AMD EPYC 7453 56-core, A100 80GB MIG 7g.79gb, 1TB RAM) |
| Python | 3.12.13 / PyTorch 2.7.1+cu118 |
| Rust env | `orbit_wars_rs` 0.1.0 (maturin develop --release) |
| カリキュラム | Phase 1 → 2 → 4 → 5 (40 gen) |
| 1 gen = timesteps | 2,000,000 |
| 累積 timesteps | 80,000,000 |
| num-envs | 4096 |
| num-players | 4 |
| n-steps | 500 |
| batch-size | 8192 |
| learning-rate | 2e-4 |

## ディレクトリ構成

```
run_v1_2026-05-01/
├── README.md                      ← このファイル
├── training.log                   stdout/stderr
├── training.pid                   起動時の PID 情報
├── tb_logs/run_v1/                TensorBoard event files (40 sub-runs)
├── checkpoints/run_v1/            40 gen × 130MB final + 10 intermediate ckpts/gen
├── training_charts/               時刻付き学習曲線 PNG (latest.png は symlink)
└── submission/
    └── run_v1_gen32.tar.gz        Kaggle に提出した tar.gz (gen 32, stochastic)
```

## 相手別の最終勝率

最終 gen 時点での learner policy の対 heuristic 勝率(単一 gen 結果なので、ノイズ ±0.05 程度を想定):

| Opponent | 学習回数 | 最終 gen 勝率 | 平均 |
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

**達成度**:
- 弱〜中強度の 5 種類のヒューリスティックを撃破 (勝率 0.7+)
- noop は事実上完封
- カリキュラム再循環時 (gen 12 で再 noop など) でも以前学んだ知識を保持 → 壊滅的忘却なし

**残った課題**:
- **`starter` 相手で勝率 0.11–0.24 の壁**(14 gen 投じても突破できず)
- `one_ship_enemy` (0.29) も同種の苦手相手
- 議論まとめ §2.2 で言及されていた「ヒューリスティックの壁」に予想通り当たった

## starter 勝率履歴 (改善トレンドの確認)

| gen | win | gen | win |
|---|---|---|---|
| 10 | 0.15 | 25 | 0.11 |
| 11 | 0.11 | 26 | 0.14 |
| 20 | 0.18 | 28 | 0.13 |
| 21 | 0.19 | 30 | 0.14 |
| 22 | 0.14 | **32** | **0.24** ★最高 |
| 23 | 0.18 | 34 | 0.16 |
|    |      | 36 | 0.22 |
|    |      | 38 | 0.18 |

ピークは **gen 32**(`starter` 勝率 0.24)。トレンドとしてはノイズの範囲で停滞しており、現カリキュラムでは starter 突破は難しい。

## Kaggle 提出

- ファイル: [submission/run_v1_gen32.tar.gz](submission/run_v1_gen32.tar.gz) (614KB)
- gen: 32 (starter 勝率最高)
- policy mode: stochastic (sidecar `recommended_policy_mode` 準拠)
- 提出日時: 2026-04-30 22:15:29 UTC
- メッセージ: "run_v1 gen32 stochastic — starter 0.24 (best), center_obsessed 0.75, 80M PPO steps over 40-gen curriculum"
- 状態: PENDING (matchmaking 待ち、確認は `kaggle competitions submissions orbit-wars`)

過去 submission のベースライン:
- smoke5__20_det.tar.gz 最終回 (2026-04-30 18:38): public score **1098.2**

## 再現コマンド

```bash
cd /home/st6324034/orbit/claws-orbit
CUDA_VISIBLE_DEVICES=0 ../.venv/bin/python python_version/train_self_play_aut.py \
    --run-name run_v1 --num-envs 4096 --num-players 2 \
    --total-timesteps 2000000 --batch-size 8192 --learning-rate 2e-4 \
    --save-dir checkpoints/run_v1 --log-dir tb_logs
```

(`--num-players 2` は CLI default。phase config 内で 4P が上書きされる)

## 次の打ち手 (議論まとめ §9 参照)

1. **Self-play 第二段階**: gen 32 を seed に DRL fine-tune。固定ヒューリスティック相手では starter 超えが困難なため、自己対戦で方策探索の幅を広げる。
2. **Reward shaping 強化**: 議論まとめで Tom が紹介していた「攻撃結果に正負両方の event-based reward」「惑星所有変更の shaping」を導入。
3. **Curriculum 再設計**: Phase 4 を「starter 単独」から「starter 高難度 + 軽い self-play mix」に書き換える。
4. **starter 専用 BC warmstart**: starter リプレイ (top25_data など) から模倣学習で土台を作り、そこから DRL で finetune。
