# ver18_20260509 — smoke10a__18 + 24h セルフプレイ訓練アーカイブ

**作成日**: 2026-05-09
**ベースモデル**: smoke10a__18 (Kaggle 提出版 `_det.tar.gz` をスナップショットとして同梱)
**訓練スクリプト**: `claws-orbit-2026-05-07/python_version/train_self_play_aut_updated.py` (master 取込 + ローカル修正版)
**ハードウェア**: NVIDIA A100 80GB PCIe MIG 7g.79gb (CUDA_VISIBLE_DEVICES=0)

---

## ディレクトリ構成

```
ver18_20260509/
├── README.md                        ← このファイル
├── kaggle_package/                  ← Kaggle 提出形式 (再提出可能)
│   ├── smoke10a__18_det.tar.gz      (618 KB) 元 tar
│   └── smoke10a__18_det/            展開済 (envs, gymnasium, sb4, main.py, policy.pth)
├── checkpoints/                     ← 訓練アーカイブ (1.9 GB)
│   ├── smoke10a__18.zip             起点 (det → SB3 zip 変換、weight 同一)
│   └── smoke10a__18_resumeckpt_gen{N}_{step}_steps.zip + .meta.json
│                                    各 generation で 200K step ごとに保存 (gen 0-35+)
│                                    (experiments/run_v2_2026-05-01/checkpoints/ と同じ規約)
├── scripts/                         ← 訓練/変換コード
│   ├── convert_det_to_zip.py        policy.pth → SB3 zip 変換ツール
│   └── train_self_play_aut_updated.py 訓練本体 (master 取込 + OPPS autofill 修正)
└── logs/                            ← 訓練ログ
    └── train_aut_updated_20260508_232945.log (経過 9h 時点)
```

---

## 主要ファイルの説明

### 起点: `kaggle_package/smoke10a__18_det/`

Kaggle 提出済の deterministic agent パッケージ。`policy.pth` が訓練済 NN 重み (531 KB)。
変換せずそのまま再提出可能。

### 起点 (SB3 形式): `training_checkpoints/smoke10a__18.zip`

`policy.pth` を SB3 PPO checkpoint 形式にラップしたもの。**重みは同一** (missing=0/unexpected=0)。
訓練の `--load-model` 引数で読むためにこの形式が必要だった。

### 訓練 checkpoint: `smoke10a__18_resumeckpt_gen{N}_{step}_steps.zip`

24h セルフプレイ訓練中、各 generation で 200K step ごとに保存。
- `gen0_199936` → 起点直後
- `gen35_*` → 9h 時点 (24h で gen 96 まで予定)

ファイル名規則:
```
gen{generation_id}_{cumulative_step_in_gen}_steps.zip
```

各 zip は SB3 PPO 形式 (policy + value + optimizer state + hyperparams)。

### 訓練スクリプト: `scripts/train_self_play_aut_updated.py`

upstream (master) から取り込んだ後、以下の修正を適用:
1. **OPPS autofill** — upstream OPPS が全 missing の場合、ローカル `rl/checkpoints/training_stage_1/` + `experiments/run_v2_2026-05-01/checkpoints/` から自動補充
2. **PHASES `*60` → `*96`** — 24h を fps 2200 で完走するための調整

### 変換スクリプト: `scripts/convert_det_to_zip.py`

`_det/policy.pth` を SB3 PPO `.zip` に変換。`--load-model` 引数で訓練再開可能にする。

---

## 再現方法

1. **訓練の継続** (任意の checkpoint から):

   ```bash
   cd /home/st6324034/orbit/claws-orbit-2026-05-07
   CUDA_VISIBLE_DEVICES=0 python3 python_version/train_self_play_aut_updated.py \
       --run-name smoke10a__18_continue \
       --load-model /home/st6324034/orbit/ver18_20260509/training_checkpoints/smoke10a__18_resumeckpt_gen35_xxxx_steps.zip \
       --save-dir rl/checkpoints/training_stage_1 \
       --log-dir rl/tensorboard
   ```

2. **任意 checkpoint の Kaggle 提出形式への変換**:

   現状は逆変換 (`zip → det/.pth`) の自動ツールはなし。
   必要なら `_det/main.py` に SB3 model loading を組み込む形に書き換えで対応可能。

3. **元の Kaggle 提出を再現**:

   ```bash
   cp -r kaggle_package/smoke10a__18_det /tmp/submit
   cd /tmp/submit && tar -czvf submit.tar.gz .
   # → submit.tar.gz が Kaggle にアップロード可能
   ```

---

## 訓練の状態 (アーカイブ時点)

- **gen 35 / 96 進行中** (36% 完了)
- **fps**: 2272
- **mixed_score**: 0.65
- **4p/win_rate (ピーク)**: 0.70 (gen 25, 32 付近)
- **explained_variance**: 0.982 (value 関数ほぼ完璧)
- **approx_kl**: 0.006 (target=0.005 にほぼ収束)

---

## 注意点

- `training_checkpoints/` 内の `.zip` は **訓練フォーマット** (SB3 PPO)。Kaggle に直接アップロードはできない。
- 訓練は **PID 843736 で並走中** (このアーカイブ作成は coexist 安全な copy 方式)。アーカイブ後も checkpoint は元の location に増え続ける。
- `kaggle_package/` 配下は **元の `_det.tar.gz` の重みそのまま** で、訓練の更新は反映されていない。最新 weights を Kaggle 提出形式にするには、最終 checkpoint からの逆変換が別途必要。
