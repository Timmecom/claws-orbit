# outlook — Orbit Wars time-series outlook model

Supervised, multi-output time-series regression that learns from **top-player
replays** to predict, from a short look-back window, each player's near-future
resource trajectory. Intended to eventually replace the hand-tuned MCTS cutoff
evaluator (`score ≈ 0.4·ship_share + 0.6·production_share`) with a learned one.

## Problem

At decision step `i`, use the window of steps `[i-9 .. i]` (10 steps) to predict,
for the state `15` steps ahead (`i+15`), each player's **net gain** in:

- **ships** — owned planet ships + in-flight fleet ships
- **planets** — count of owned planets
- **production** — sum of owned-planet production

Targets are rescaled toward `[-1, 1]`. **4-player model = 12 outputs**
(4 seats × 3), 2-player = 6. 4p is the primary focus; the entity-set transformer
also runs on **2p** (`exp_entity geo mode=2p`), where the geometry-bias
architecture is a clear win (see findings).

## Frozen decisions

- Window = 10 (inclusive of `i`), horizon = 15. **Not** A/B-tested for now.
- **Absolute** 12-output model (not egocentric). Seats ordered by home quadrant
  `[BR=0, TR=1, BL=2, TL=3]`, detected from start positions. All state read from
  the canonical **player-0 frame** (player 0 always starts BR).
- Ships target = planet + fleet ships. Eliminated seats bleed to final value.
- Warm-up windows (`i<9`) and horizon-past-end windows are dropped.
- Features restricted to **agent-observable** state (no hidden comet schedule).
- Split is **by game**, never by step.

## Feature groups (per seat, per step)

- **A — economy:** planets, ships, production, densities, static/rotating split,
  static-planet constellation centroid + spread.
- **B — fleets in flight:** counts/ships by ETA bucket `[0-2],[3-7],[8-15],[16+]`
  and by inferred target type {own, neutral, enemy}, + unresolved count.
- **C — global:** angular velocity, step fraction, player count, neutral planets
  + production remaining.
- **D — launch intent (this step):** fleets/ships launched, by target type;
  derived from fleet-ID diffs vs the next step (frame-agnostic).

Fleet target/ETA is found by an **engine-faithful forward simulation** (tick-by-
tick swept-pair collision with rotating planets moving each tick), matching
`python_version/orbit_wars.py` and `rule-agents/lib/physics.py`. Miss rate
<1% (all residual = genuine bounds/sun fly-offs).

## Quickstart — run it locally

Everything runs on **CPU** (no GPU needed). Tested on Python 3.11.

### 1. Set up the environment

All commands are run **from the repo root** (`claws-orbit/`), because the code is
a namespace package invoked as `python -m outlook.outlook.<module>`.

```bash
git switch claude/timeseries-resource-prediction-ux8zqi   # this branch
cd claws-orbit                                            # repo root

python3.11 -m venv .venv
source .venv/bin/activate                                 # Windows: .venv\Scripts\activate
pip install -r outlook/requirements.txt                   # numpy, torch (cpu), lightgbm
```

### 2. Get the data

The game replays are **not** committed (`outlook/data/` is git-ignored), so fetch
them once. The script downloads the public Kaggle zip (~1.4 GB, no auth needed)
and extracts the top-scoring games per mode into `outlook/data/episodes/`:

```bash
# downloads the zip, then extracts the top 300 4-player games
python -m outlook.outlook.data.fetch --download --p4 300

# already have the zip? point at it and skip the download:
python -m outlook.outlook.data.fetch --zip /path/to/episodes.zip --p4 300
```

`--p4 N` / `--p2 N` choose how many top games per mode; `--per-mode N` does both.
Use more games (e.g. `--p4 1305`) for the full-scale numbers in the results below.

### 3. Run the headline model (entity-set transformer)

```bash
python -m outlook.outlook.exp_entity        # builds the dataset, trains, prints a table
```

**First run builds and caches the tokenised dataset** (`outlook/data/cache/`,
~10 min for 300 games — the per-game tokenisation is fanned across all CPU cores,
~2.7× on a 4-core box; pass `workers=` to `build_entity_dataset` to override).
Subsequent runs load the cache in ~1 s. Expected result
(300 top 4p games, by-game split) — the entity transformer with the physics prior
is the first model to beat the GBDT plateau on ships:

```
model                        ships  planets   prod
gbdt +E+F+G+I (ref)          81.04    0.729   2.122
entity-tf phys=1             76.58    0.764   2.217   <- best ships
entity-tf phys=0             96.29    0.813   2.355
```

Push a bigger config (more capacity / data / epochs) with the `scaled` entrypoint
— note it does **not** beat 76.6 at 300 games (see "Scaling" in the findings):

```bash
python -m outlook.outlook.exp_entity scaled d_model=160 layers=3 stride=2 epochs=40
```

A/B the **pairwise-geometry attention bias** (relative-position variant) against
the same small config — `geo=0` vs `geo=1` (see the geometry-bias finding below;
null at 300 games):

```bash
python -m outlook.outlook.exp_entity geo
```

### Other experiments

| command | what it does |
|---|---|
| `python -m outlook.outlook.train --mode 4p` | baselines + per-target LightGBM (scaled & raw MAE) |
| `python -m outlook.outlook.train_seq` | GBDT vs neural sequence models (MLP / GRU / LSTM) |
| `python -m outlook.outlook.ablate` | leave-one-feature-group-out sweep on the GBDT |
| `python -m outlook.outlook.exp_feats` | feature-group A/B test (does group E help?) |
| `python -m outlook.outlook.exp_history` | does the 10-step window beat a single snapshot? |
| `python -m outlook.outlook.exp_launch` | group J — windowed launch-behaviour features |
| `python -m outlook.outlook.exp_rollout_oracle 150` | targeting ceiling: engine-exact rollout under varying launch knowledge |
| `python -m outlook.outlook.exp_scale` | ship-target scaler (÷200 vs ÷600) for the joint neural loss |

Most experiment modules take an optional `limit`/games argument in their `main()`
and reuse the same by-game-split cache.

## Heavy runs — run these locally (not in the web container)

The hosted CPU container is reclaimed on idle, so the long runs (full 1305-game
builds, the 1305-game geometry-bias lever) get killed mid-training. Run them on
your own machine, where the session won't be reclaimed and you can use a GPU.

**GPU is auto-detected** — `train_entity` picks `cuda` whenever it's available
(`models/entity.py`), no flag needed. To use it, install the CUDA torch build
instead of the CPU wheel from `requirements.txt`:

```bash
pip install -r outlook/requirements.txt          # numpy, lightgbm, torch (cpu)
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available())"   # expect True
```

Then, from the repo root, in priority order:

```bash
# 1. fetch the full 1305-game 4p set (~1.4 GB zip, one-time)
python -m outlook.outlook.data.fetch --download --p4 1305

# 2. THE OPEN LEVER — geometry-bias A/B at 1305 games (geo=0 vs geo=1).
#    First call builds + caches the 1305 entity set (entity_4p_1305.npz, ~3 GB)
#    before training; the build is parallelised across cores (~40 min serial ->
#    ~12 min on 4 cores, more on a bigger box); later calls reload it in seconds.
#    stride=1 uses every window; drop to stride=2 if you want it faster.
python -m outlook.outlook.exp_entity geo limit=1305 stride=1 epochs=40

# 3. larger-capacity entity-tf at 1305 games (phys prior, single run)
python -m outlook.outlook.exp_entity scaled limit=1305 d_model=256 layers=4 stride=1 epochs=50

# (sanity, fast) reproduce the 300-game numbers first if you want a baseline
python -m outlook.outlook.exp_entity            # headline phys=0/1
python -m outlook.outlook.exp_entity geo        # geo A/B at 300g (null, ~3 h CPU)
```

**Why local matters here.** On this CPU box the geo A/B at 300 games took ~3 h
(geo=1 originally ~207 s/epoch, ~2.2× the baseline); at 1305 games with
`stride=1` that is ~4× the data and impractical on CPU (many hours to days) but
routine on a GPU. The geometry bias was **null/slightly-negative at 300 games**
(data-limited, see the geometry-bias finding below) — the 1305-game run is the
test of whether the extra inductive bias finally pays for itself with enough
data. If `cuda` isn't available, keep `stride=2`/`3` and a smaller
`d_model`/`epochs` so the run fits.

**On CPU speed / parallelism (this box and similar).** The two phases behave
oppositely:
- **Cache build — parallelised, big win.** The per-game tokenisation (per-fleet
  forward sim + group-I rollout for every step) is pure-Python and independent
  per game, so `build_entity_dataset` fans games across a process pool
  (`workers=`, default = all cores): ~2.7× on 4 cores, byte-identical to the
  serial build, more on a bigger box. This is where multiprocessing actually pays.
- **Training — already parallel, no further win.** PyTorch runs the matmuls across
  *all* physical cores (intra-op threads = cores, 4 here), so launching geo=0 and
  geo=1 at once just makes them contend for the same cores — no net win.

Profiling showed
the geo model's cost was **not** attention (~12 ms/call) but the O(B·N²) pairwise
geometry MLP (the 96×96 entity-pair bias). Two changes cut the per-step cost
~1.5× (1480→930 ms at B=256) without changing the attention math:
  - attention now uses the fused `F.scaled_dot_product_attention` kernel (the
    same one the stock encoder uses; bias passed as its additive `attn_mask`);
  - the bias MLP hidden width dropped 32→**16** (`geo_hidden`, plenty for a smooth
    9-feature bias) — `geo_hidden=8` barely helps, the `_pair_geo` build is the floor.

Multi-run parallelism only pays off where one small run *can't* saturate the
cores — i.e. a many-core box (16+). There, run the independent jobs concurrently
in separate shells with the thread pool split per job, e.g.:

```bash
OMP_NUM_THREADS=8 python -m outlook.outlook.exp_entity geo limit=1305 stride=1 &
OMP_NUM_THREADS=8 python -m outlook.outlook.exp_entity scaled limit=1305 &
wait
```

Set `OMP_NUM_THREADS` (and `torch.set_num_threads` is taken from it) so the two
jobs don't both grab all cores and thrash. On a GPU none of this matters — the
pairwise tensors are cheap and one run already uses the device fully.

## Layout

```
outlook/
  requirements.txt        the three deps (numpy, torch-cpu, lightgbm)
  config.py               frozen knobs + scalers (window/horizon/seats/divisors)
  data/fetch.py           download + top-N extraction from the Kaggle zip
  data/replays.py         self-contained episode loader (player-0 frame)
  datasets.py             by-game split, cached to data/cache/ (tabular features)
  targets.py              scaled net-gain targets
  features/geometry.py    seats, rotating/static, ETA + target ray-cast
  features/per_player.py  groups A/B/C/D -> per-step vector
  features/windows.py     10-step windows + 15-ahead targets + drop rules
  features/rollout.py     group I: engine-exact no-launch combat forecast
  models/baselines.py     zero / mean / trend (persistence)
  models/gbdt.py          per-target LightGBM (the A/B workhorse)
  models/seq.py           MLP / GRU / LSTM sequence models
  models/entity.py        entity-set transformer (the headline model)
  train.py / train_seq.py fit + report vs baselines (scaled + raw MAE)
  ablate.py               leave-one-feature-group-out sweep
  exp_*.py                individual A/B experiments (table above)
```

Notes:
- **Caches** live in `outlook/data/cache/` and are keyed by mode + #games (+ feature
  dim for the tabular set). Delete them (or pass `use_cache=False`) after changing
  feature extraction. They can be large (the 300-game entity cache is ~750 MB).
- **Split is by game, never by step** — windows from one replay overlap by 9 steps,
  so a per-row split would leak val into train and report a fantasy score. Absolute
  MAE therefore shifts with the #games (different val split); compare *skill vs the
  run's own zero baseline* across different data scales.
- Long training runs are CPU-bound but modest (entity-tf ~75 s/epoch at 300 games).

## Status (300 top 4p games, by-game split)

LightGBM aggregate scaled MAE **0.275** vs zero-baseline 0.385 (~29% better),
winning on every target. Raw MAE ≈ ships ±90, planets ±0.9, production ±2.6.

**Feature-group ablation (raw MAE increase when removed; bigger = more useful):**

| group | ships | planets | prod | takeaway |
|---|---|---|---|---|
| A economy | +30.96 | +0.03 | +0.06 | dominant — current resources predict future |
| B fleets in flight | +4.33 | +0.03 | +0.06 | real ships boost (near-term arrivals) |
| C global | +0.19 | ~0 | +0.01 | dead weight (droppable for 4p) |
| D launch intent | +1.14 | +0.01 | +0.01 | marginal (likely redundant with B) |

**Model comparison (raw MAE per kind):**

| model | ships | planets | prod |
|---|---|---|---|
| **gbdt** | **93.1** | **0.92** | **2.63** |
| gru | 99.6 | 1.02 | 2.91 |
| mlp | 105.1 | 1.01 | 2.87 |

GBDT is the workhorse: it beats GRU and MLP on every target at this data scale
(typical for tabular features). GRU > MLP, so the temporal structure has some
value. Ships is the high-signal target; planets/production at a 15-step horizon
are low-variance and near their predictability ceiling. **Main remaining lever:
more games.** Neural models may close the gap only with a much larger dataset.

## Data scaling (300 → 1305 4p games)

Absolute MAE is not comparable across runs (different by-game val splits move the
baseline). The fair measure is **skill = % error reduction vs that run's zero
baseline**. GBDT:

| target | 300 games | 1305 games |
|---|---|---|
| ships | 37% | **55%** |
| planets | 9% | **19%** |
| production | 13% | **20%** |

More data helped substantially across all targets — ship skill 37%→55%, and
planet/production skill roughly doubled. Full-set comparison (raw MAE):

| model | ships | planets | prod |
|---|---|---|---|
| zero | 159.7 | 0.94 | 2.70 |
| **gbdt** | **72.5** | **0.76** | **2.15** |
| gru | 78.6 | 0.82 | 2.31 |
| mlp | 80.2 | 0.83 | 2.36 |
| lstm | 80.5 | 0.83 | 2.34 |

GBDT still wins; among neural nets GRU is best and LSTM ≈ MLP (recurrence adds
little — the window signal is mostly in the per-step snapshot, not fine temporal
dynamics).

## Feature engineering (300-game 4p, raw MAE, same split)

Added beyond the original A–D groups:
- **E — incoming threat:** enemy fleets inbound to a seat's planets, by ETA.
- **F — relative position + net flux:** share of total ships/planets/production,
  lead over strongest opponent, net incoming (threat − own outgoing).

- **G — planets at risk:** per owned planet, incoming enemy ships vs defenders +
  inbound friendly reinforcements (within the horizon); aggregate at-risk
  planets/production/ships and total defense deficit.

| model | config | ships | planets | prod |
|---|---|---|---|---|
| gbdt | base A–D | 95.0 | 0.833 | 2.434 |
| gbdt | +E | 88.7 | 0.775 | 2.271 |
| gbdt | +E+F | 86.5 | 0.771 | 2.250 |
| **gbdt** | **+E+F+G** | **86.2** | **0.755** | **2.198** |
| gru | base A–D | 95.3 | 0.930 | 2.736 |
| gru | +E+F+G | 89.3 | 0.849 | 2.484 |

**Group E is the big win (~6–7% on every target).** F is marginal (~2% GBDT
ships, slightly negative for GRU). **G specifically rescues the weak targets**
(planets/production −2 to −4%). Cumulative base→+E+F+G: GBDT ships −9.3%,
planets −9.4%, production −9.7%. In skill-vs-zero terms the hard targets jumped
most — GBDT planet-skill 15.7%→23.6%, production 16.6%→24.6%.

## Full 1305-game validation (+E+F+G)

Same val split as the old-features 1305 run (identical zero baseline 159.70), so
directly comparable — the feature gains replicate at scale:

| model | ships | planets | prod |
|---|---|---|---|
| zero | 159.70 | 0.939 | 2.696 |
| gbdt old (A–D) | 72.51 | 0.760 | 2.149 |
| **gbdt +E+F+G** | **65.42** | **0.690** | **1.945** |
| gru old (÷200) | 75.10 | 0.834 | 2.375 |
| **gru +E+F+G** | **70.08** | **0.768** | **2.187** |

### Group I — combat-resolved forecast (the key feature)
A no-new-launch forward simulation (`features/rollout.py`) resolves the in-flight
combat to the horizon (engine-exact: production → rotation → swept-pair movement
→ combat). Feeding the projected per-seat deltas gives the biggest single win
after E. On 300 games, GBDT +E+F+G → +E+F+G+I: ships 86.2→**81.0 (−6.0%)**,
planets 0.755→**0.729**, production 2.198→**2.122**. Helps GBDT >> GRU. As a
standalone (no-ML) predictor the rollout already halves ship-delta error
(~118 vs ~224). Cumulative GBDT base A–D → +E+F+G+I: ships −14.7%, planets
−12.5%, production −12.8%.

### Error decomposition — where the ship error actually lives
On the 300-game val set, decomposing the true ship delta against the rollout:
- predict-zero MAE 168.3; **no-launch rollout alone MAE 101.1** (−40%); GBDT ~81.
- the **launch-effect residual** (true − rollout) is **39% of the target variance**.
- that residual is **unpredictable from launch behaviour**: linear R²(residual ~
  own+enemy past launch) = **0.017**; corr(residual, own past launch) = −0.12.

Interpretation: launch *volume* is 94%-autocorrelated, but net ship change is set
by *where* fleets are aimed and *what they hit* — an opponent targeting decision
made in response to future states, not a constant recoverable from history. This
is why **group J (launch-rate features) was null** and why a present-only model
floors well above 20: ~39% of the variance is future-combat the present cannot
see. Next test: an oracle-/heuristic-targeting rollout to bound how much of that
39% is recoverable in principle.

### Targeting decomposition — the ceiling and the one remaining lever
`exp_rollout_oracle` shares the engine-exact tick with the rollout and injects
future launches under different amounts of knowledge (150 games, ship MAE):

| predictor | ship MAE |
|---|---|
| predict zero | 156.5 |
| no-launch rollout (group I) | 84.5 |
| + predicted volume, naive nearest target | 84.4 |
| + true intent-type, nearest-of-type | 81.0 |
| + past-target persistence (temporal) | 81.0 |
| **oracle, near launches only (t<5)** | **46.9** |
| oracle, far launches only (t>=5) | 155.5 |
| **oracle, all real launches** | **10.9** |

Conclusions:
- The forward sim is **engine-exact** (oracle 10.9 ≈ perfect); the entire residual
  is *future launches*, recoverable in principle.
- `future resources = engine(present, future launches)`. The engine half is
  solved; **launch targeting is the only open problem**, and it must be predicted
  at the **exact destination-planet** level — volume, intent-type, nearest, and
  temporal persistence all plateau at ~81 (exactly where GBDT already sits).
- The recoverable, predictable signal lives in **near-term launches** (first ~5
  ticks): exact near targets alone recover half the gap (84→47). Far launches are
  unpredictable and low-value for a 15-step horizon.

**The one lever left:** a learned per-fleet *near-term target-planet* model
(rank candidate destinations from board state), fed into the rollout. Bound:
~81 → ~47 ship MAE (~40%). Reaching ~20 would need accurate targeting deep into
the horizon, which the data says is opponent strategy reacting to unseen future
states — i.e. not reachable from present/past information.

### Entity-set transformer — first model to beat the GBDT plateau
Tokenising the present step as a set of planet + in-flight-fleet tokens and
running self-attention (4 learnable seat-query read-out tokens -> 12 targets)
breaks the 81 plateau on ships (300 games):

| model | ships | planets | prod |
|---|---|---|---|
| GBDT +E+F+G+I | 81.04 | 0.729 | 2.122 |
| entity-tf, phys prior (group I) | **76.58** | 0.764 | 2.217 |
| entity-tf, entities only (no prior) | 96.29 | 0.813 | 2.355 |

Findings:
- Attention over **raw entities** extracts residual launch/combat structure that
  the hand-aggregated per-seat features hid from GBDT -> best ship MAE of the
  project (76.6), even at a tiny config (d=96, 2 layers, 1/3 data, CPU).
- The deterministic group-I rollout, fed as a single-pass **input feature**, is
  essential: entities-only stalls at 96.3. The winning form is a *physics-informed
  single model call* (rollout feature + transformer residual), NOT a learned
  predict-then-simulate chain and NOT learning combat physics from scratch.
- Joint 12-output loss trades a little planet/production accuracy for the ship
  win; per-target weighting can recover it.
- Scaling levers (model still descending at the epoch cap): bigger d/layers,
  full data (stride 1), more epochs, 1305 games. (Relative-position attention was
  tried — see the geometry-bias subsection below; null at 300g.)
- Scaling capacity does NOT help at 300 games: a larger config (d=160, 3 layers,
  1/2 data) plateaus slightly *worse* (val MAE 27.3 vs 26.9) and never beats the
  small model's 76.6 ships. The 300-game ceiling for this architecture is ~76-77;
  the real lever is more *games* (1305), not more parameters — and not relative-
  position attention either (tested below, null at 300g).

### Architecture: pairwise-geometry attention bias (relative-position) — null at 300g (4p)
`GeoEntityTransformer` (`models/entity.py`) feeds the pairwise planet/fleet
geometry into attention as a learned per-head additive bias (T5-style relative
position, specialised to combat): a small MLP over 9 features per entity-pair —
relative displacement, distance + a `1/(1+d)` locality gate, bidirectional
fleet-aim alignment (`heading·unit(i→j)` — is fleet *i* flying at *j*?),
orbital-radius separation, and angular separation about the sun. Features are
derived on the fly from the present-step token tensor (no cache rebuild); the
bias MLP is zero-initialised so training starts *exactly* at the baseline and
learns how much geometry to inject. A/B at the headline small config
(`exp_entity geo`, d=96 L=2 stride=3, phys=True, same val split):

| model | ships | planets | prod |
|---|---|---|---|
| entity-tf geo=0 (baseline rerun) | **76.49** | 0.763 | 2.220 |
| entity-tf geo=1 (geometry bias) | 77.45 | 0.765 | 2.222 |

(Recorded numbers are the original `geo_hidden=32`, hand-rolled-attention run.
The layer has since been sped up — see CPU note below — without changing the
attention math; the null conclusion is unaffected by the smaller bias MLP.)

**Result: the geometry bias does not break the 76.6 ceiling at 300 games — it is
marginally worse** (+0.96 ships, best aggregate val MAE 26.81 vs 26.49), and was
~2.2× slower per epoch (since cut to ~1.5×). geo=1 tracked geo=0 epoch-for-epoch and converged
slightly higher. Interpretation: at 300 games the model is *data-limited*, not
geometry-limited — the pairwise structure is already recoverable from the
absolute-position tokens (cols 7/8), fleet heading/ETA, and the group-I physics
prior, so the explicit relative bias is redundant here and just adds parameters
to fit on a fixed dataset. Consistent with the capacity-scaling null above: at
300 games nothing architectural beats ~76-77. The bias is retained behind the
`use_geo` flag for the one test that could still move it — **1305 games**, where
the extra inductive bias has enough data to pay for itself (not run here: ~2.2×
epoch cost over ~4× data is a multi-hour CPU run, and this container is reclaimed
on idle — needs a kept-alive session or GPU). **Note: this null is 4p-specific —
on 2p the same bias is a clear win (next section).**

### 2p: the geometry bias is a clear win (unlike 4p)
Running the identical A/B on **2-player** (`exp_entity geo mode=2p limit=300`,
same d=96 L=2 stride=3 config) tells the opposite story. Absolute MAE is not
comparable to 4p (different target, different val split), so the table reports
skill vs the predict-zero baseline (the comparable metric):

| model | ships | planets | prod | skill: ships / planets / prod |
|---|---|---|---|---|
| zero baseline | 234.36 | 1.714 | 4.863 | — |
| LightGBM (GBDT, tabular) | 94.85 | 0.950 | 2.595 | 59% / 45% / 47% |
| entity-tf geo=0 | 97.54 | 1.043 | 2.888 | 58% / 39% / 41% |
| **entity-tf geo=1** | **93.19** | **0.999** | **2.780** | **60% / 42% / 43%** |

**The geometry bias beats the entity baseline on all three 2p targets** (ships
−4.6%, planets −4.2%, prod −3.7%), and it pulled ahead from the lowest epochs —
not a noise-level tie. Against the **GBDT**, geo=1 edges it on ships (93.2 vs
94.9) but the tuned GBDT still wins planets/prod — a strong tabular baseline on
2p. Note the entity runs above used `stride=3` (⅓ of the training windows) vs the
GBDT's full set, so the entity model is data-handicapped here; `stride=1` is the
first lever (see push runs).

Why 2p and not 4p: with two players the board is a head-to-head
contest where the pairwise *who-is-aimed-at-whom* geometry is close to decisive,
whereas in the 4-way game per-seat aggregates already capture most of the
structure and the launch-targeting residual (the dominant 4p error) is set by
opponent choices the geometry can't see. So the relative-position bias is a
**mode-dependent** lever: redundant in 4p-300g, genuinely useful in 2p. (Build
parallelised across 4 cores: 300 2p games tokenised in 196 s; geo=0 ~57 s/epoch,
geo=1 ~95 s/epoch.)

#### 2p push: ~61% ship skill is an information ceiling at 300 games
Driving geo=1 harder to break past 60% skill (`exp_entity push mode=2p`):

| config | ship MAE | ship skill |
|---|---|---|
| GBDT (tabular, full data) | 94.85 | 59% |
| entity geo=1, stride=3, d96/L2 | 93.19 | 60.0% |
| entity geo=1, stride=1 (3× data), d96/L2 | 92.48 | 60.5% |
| entity geo=1, stride=1, d128/L3/8-head | 91.72 | 60.9% |
| + Phase-1 launch-targeting aux, w=0.5 | 93.29 | 60.2% |
| + Phase-1 launch-targeting aux, w=0.2 | 92.44 | 60.6% |

**Every lever is spent — this is an information ceiling at 300 games, not a
modelling gap.** Tripling the training data (stride 3→1) bought +0.5% skill;
nearly doubling capacity bought +0.4% more *and overfit* (best val at epoch 3,
then val ship MAE climbed back to ~98); and the **Phase-1 launch-targeting
auxiliary head** (per-planet near-term incoming friendly/enemy ships, the signal
the analysis says drives ship-delta) was **neutral** — w=0.2 matched the baseline
(92.44 vs 92.48), w=0.5 slightly hurt (capacity competition). Six setups across
two model classes, two data scales, two capacities and two aux weights all
converge to **~91–95 ship MAE (~60% skill)** / **~42–45% planets-prod**. Present
state + the group-I rollout contain ~60% of the 15-step ship-delta signal at 300
games, full stop.

Why Phase-1 doesn't break it (yet): the 4p oracle decomposition showed it was the
*oracle* (true) near-term targeting that recovered the gap — *learned* targeting
plateaued. The aux head learns targeting, so at 300 games it hits the same wall:
too little data to learn the launch-targeting map well enough to add signal the
present doesn't already imply. **The dominant lever is more games** (4p:
37%→55% ship skill over 300→1305). Phase-1 is built and retained behind
`push ... aux_weight=`, to be re-tested at 1305+ games where the aux signal has
the data to pay off. Getting *well past 80%* at 300 games is not supported by the
data.

#### 2p data scaling: 300 → 1305 games breaks the ceiling (60% → 69% ship skill)
The 300-game ceiling is informational, not a model limit — adding games lifts it,
exactly as on 4p. `push mode=2p limit=1305 stride=2 d96/L2 aux_weight=0.2` (same
small config + Phase-1 head; zero baseline ships 240.2, comparable to 300's 234):

| games | ship MAE | ship skill | planets skill | prod skill |
|---|---|---|---|---|
| 300 (best) | 92.4 | ~60% | ~44% | ~45% |
| **1305** | **74.63** | **68.9%** | **46.3%** | **47.7%** |

**Ship skill 60% → 69%** (MAE 92→75, ~19% error cut) from 4.35× the games — the
same data-scaling story as 4p (37%→55% over 300→1305). Planets/production also
improved. So the path past 75–80% is *more games* (2192 2p games exist in the
dataset; 4p-scaling kept climbing to 3642), not more parameters at 300. Note:
on this 4-core CPU box the 1305 run was ~9 min/epoch and the first attempt was
killed mid-train (OOM/idle-reclaim) — the cache persists, so it resumed straight
to training. Heavier 2p scaling belongs on a GPU / kept-alive box.
- Infra note: CPU-only, and the remote container is reclaimed on idle — two
  multi-hour background runs were killed mid-training. Long runs need either a
  kept-alive session or (better) a GPU; otherwise keep runs short and cached.

### Negative results (rejected)
- **Group F / Group H marginal-or-worse.**
- **History is unused — even with group I.** present×10 ≈ full window for both
  GBDT and GRU, before *and* after adding the combat-resolved forecast. Reason:
  group I resolves combat by simulating *forward* from the present, which
  subsumes any past-trend extrapolation. Implication: the window can be collapsed
  to a single present step (~10× smaller inputs, ~10× faster GBDT, no sequence
  model needed). Explicit trend features (Δ over 3/5/7 steps) are very unlikely
  to help — the GRU can compute trends and does worse with history.
- Static proximity (H) doesn't forecast captures: whether a reachable enemy
  actually attacks is an unmade opponent decision.

### Full-scale gain
Feature gain at full scale: GBDT ships −9.8%, planets −9.2%, production −9.5%.
GBDT still wins; GRU best neural, LSTM ≈ MLP. Combining both levers (more data +
features), GBDT skill vs zero rose from ~37/16/13% (300g, A–D) to **59/26/28%**
(1305g, +E+F+G) for ships/planets/production. GBDT trains in ~37 min here (12
targets × 400 trees × 2530 flat features); neural nets ~2 min and ~7% behind.

### Scaler note (joint neural loss)
ships ÷200 beats ÷600 for MLP/GRU/LSTM: ÷600 worsened ships (+3.5) while only
marginally helping planets/production. Emphasising the high-variance ships target
is net better. (GBDT is per-target, so scaler-invariant.)


