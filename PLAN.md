# Plan: `clawser/` — Replay & Model Analysis Tool

## Context

Today the team has 557+ replay JSONs (`episode-*.json`), a Rust+PyO3 env (`orbit_wars_rs`) with a documented 2929-dim obs / 132-dim action contract ([SPACES.md](SPACES.md)), and many SB4 PPO checkpoints under `rl/checkpoints/` and `checkpoints_for_training/`. There is **no** way today to:

- Step through a replay turn-by-turn and watch board / fleets / production / scores evolve.
- Inspect what *the model* would see at any step (obs-feature activations, centroid placement, action distribution, the "would I have launched here?" counterfactual).
- Compute derived metrics (quadrant presence, board fingerprint, similar-seed lookup) over single replays or whole folders.
- Export a single rich text artifact summarising a game so it can be pasted into another LLM.

`clawser/` will be a self-contained, web-based analysis tool living at `C:/Builds/hackathon/claws-orbit/clawser/`. Backend is **pure Python**; frontend is **served HTML + vanilla JS + Plotly.js** (no heavy framework). The UI has six tabs matching the user's spec. A core design goal is **maintainability**: every metric, every model-view feature, and every summarizer section is registered through a decorator + JSON-config so anyone can add or disable items both from code and from the UI.

The intended outcome is a tool we run locally during the hackathon to debug models, understand boards, and produce LLM-ready game write-ups.

---

## High-level architecture

```
clawser/
├── README.md                    # Tool overview + quickstart (required)
├── pyproject.toml               # Optional: editable install, console script `clawser`
├── run.py                       # `python -m clawser.run` → uvicorn server
│
├── clawser/
│   ├── __init__.py
│   ├── config.py                # Paths, defaults, env vars
│   │
│   ├── api/                     # FastAPI app
│   │   ├── app.py               # FastAPI() + tab routers + static mount
│   │   ├── routes_replays.py    # upload, list, get-step, scrub
│   │   ├── routes_board.py      # board info, similar-seed search
│   │   ├── routes_trends.py     # per-step time-series
│   │   ├── routes_derived.py    # registered derived metrics
│   │   ├── routes_model.py      # checkpoint listing + per-step model run
│   │   ├── routes_summary.py    # build / download summary
│   │   └── routes_metrics_admin.py  # enable/disable any registered metric
│   │
│   ├── replay/                  # Replay parsing — pure data, no UI
│   │   ├── loader.py            # load single file OR folder of files
│   │   ├── schema.py            # pydantic models for Step, Planet, Fleet, Action
│   │   ├── parser.py            # JSON → typed Steps[]
│   │   └── store.py             # in-memory cache of loaded replays (id → Replay)
│   │
│   ├── board/                   # Static-board analysis
│   │   ├── info.py              # # planets, rotating vs static, production totals, seed
│   │   ├── quadrants.py         # Q1..Q4 production share, starting-planet quadrant
│   │   ├── fingerprint.py       # vector of board characteristics for similarity
│   │   └── similar_seeds.py     # cosine-sim search over indexed corpus (sqlite)
│   │
│   ├── trends/                  # Per-step series
│   │   ├── series.py            # production/ships/fleets/planet-counts/remaining-time
│   │   └── events.py            # key moments (planet swaps, wipeouts, big launches)
│   │
│   ├── derived/                 # Pluggable metrics — the user-facing template
│   │   ├── registry.py          # @derived_metric decorator + enable/disable JSON
│   │   ├── presence.py          # Q1..Q4 presence values per player
│   │   ├── economy.py           # production-misuse, idle-ship %, etc.
│   │   ├── tempo.py             # turns-to-first-launch, expansion rate
│   │   └── README.md            # "How to add a metric" — copy-paste recipe
│   │
│   ├── model/                   # Model's-view tab backend
│   │   ├── checkpoint.py        # list .zip files + metadata, lazy-load via sb4
│   │   ├── obs_rebuild.py       # uses orbit_wars_rs `debug_set_state` to rebuild obs
│   │   ├── inference.py         # run policy → logits, probs, action mask
│   │   ├── decode.py            # SPACES.md-driven slicing: feature → human label
│   │   └── activations.py       # per-feature activation vector, noisy-feature flag
│   │
│   ├── summarizer/
│   │   ├── builder.py           # walks selected sections → renders templates
│   │   ├── templates/           # Jinja2 templates per section (.j2)
│   │   │   ├── header.j2
│   │   │   ├── board.j2
│   │   │   ├── trends.j2
│   │   │   ├── key_moments.j2
│   │   │   ├── derived.j2
│   │   │   └── model_view.j2
│   │   └── exporter.py          # write .txt / .md, return for download
│   │
│   └── web/                     # Static frontend (no build step)
│       ├── index.html           # tab shell
│       ├── styles.css
│       └── js/
│           ├── app.js           # tab routing, drag-drop upload
│           ├── board.js         # SVG board renderer + scrubber + 2x play
│           ├── trends.js        # Plotly line charts
│           ├── derived.js       # metric list + enable/disable checkboxes
│           ├── model.js         # checkpoint dropdown, prob bars, action arrows toggle
│           └── summary.js       # section toggles + download
│
└── tests/
    ├── test_loader.py
    ├── test_board_info.py
    ├── test_derived_registry.py
    └── test_obs_rebuild_parity.py   # critical: rebuilt obs == training obs
```

---

## Key design decisions

### 1. Backend = FastAPI + uvicorn
- `starlette`, `pydantic`, `typer` already in [requirements.txt](requirements.txt). FastAPI is a thin layer over those.
- Async-friendly for play-mode streaming and for serving model inference without blocking.
- One process, one port (default `127.0.0.1:8765`); static frontend served from the same app.

### 2. Frontend = static HTML + vanilla JS + Plotly.js (CDN)
- No build step, no node toolchain — keeps the tool low-maintenance.
- Plotly for trend charts (already installed for backend exports too).
- Board rendered as **SVG** (planets = circles, fleets = small triangles, centroid = ✕ marker, action arrow = `<line>` with thickness = probability). SVG is easy to inspect/style and supports per-element click/hover.

### 3. Replay parsing — pydantic schemas
- `replay/schema.py` mirrors the JSON layout reported by exploration: `Step`, `PlayerObs`, `Planet([id,owner,x,y,radius,ships,production])`, `Fleet([id,owner,x,y,angle,from,ships])`, `Action([from, angle, ships])`.
- `loader.load_path(path: Path)` accepts a single file or a directory; returns a list of `Replay` objects.
- `store.ReplayStore` keeps loaded replays in-memory keyed by an `id` derived from `info.EpisodeId` (or filename hash). Folder uploads stay loaded until evicted.

### 4. Obs rebuild via `debug_set_state` — exact training parity
- Most subtle piece. To show the model's view at replay step *t*, we **must** produce the obs the training stack would have produced.
- Approach: instantiate a single-env `VectorizedOrbitWars` (1 env), call `debug_set_state` ([src/lib.rs:640](src/lib.rs:640)) with the replay's planet/fleet/comet state at step *t*, then call the env's standard observation getter (the same one used during PPO rollouts).
- Why not re-derive in Python: SPACES.md is documentation, not a guarantee against drift. Driving the actual Rust env eliminates the risk of "model view" diverging from training reality.
- A parity test (`test_obs_rebuild_parity.py`) replays an episode end-to-end through the env and asserts the rebuilt obs at each step matches what the env produced live.

### 5. Model loading reuses `PolicyOpponent` ([orbit_env.py:977](python_version/orbit_env.py:977))
- `model/checkpoint.py` lazy-loads via `sb4.PPO.load(...)` with the same `custom_objects` block already used in production.
- Action distribution: `model.policy.get_distribution(obs_tensor)` → per-slot `(launch, target, bucket)` probabilities, the same shape `MultiDiscrete([2, 88, 4] * 44)` decomposes into.
- Action masking: reuse `apply_action_masks_torch` ([orbit_env.py:267](python_version/orbit_env.py:267)) so the displayed probabilities reflect *legal* moves only.
- Centroid: pulled from obs global slots 5–7 (per [SPACES.md](SPACES.md)), de-normalised back to board coords for SVG overlay.

### 6. Pluggable metric registry — the "anull / add" requirement
- `derived/registry.py`:
  ```python
  REGISTRY: dict[str, MetricSpec] = {}

  def derived_metric(*, name, category, description, default_enabled=True):
      def deco(fn):
          REGISTRY[name] = MetricSpec(name, category, description, fn, default_enabled)
          return fn
      return deco
  ```
- Author a new metric → drop a `@derived_metric(...)` function in any file under `derived/` → it appears in the UI automatically.
- Enable/disable state lives in `clawser/derived_config.json`. The `routes_metrics_admin.py` endpoint flips bits there; UI reflects via checkboxes. Disabled metrics are skipped during compute and excluded from the summarizer.
- The same registry pattern is reused for **board metrics** (`board/registry.py`) and **summarizer sections** (`summarizer/registry.py`) so the "remove if not useful" mechanism is uniform across the tool.

### 7. Seed-similarity search
- One-shot indexer: walks `replay_tool_archive/submission_data/replays/`, computes a board fingerprint per replay (vector of: total planet count, rotating-planet count, static-planet count, total production, rotating production share, quadrant production split (4 dims), starting-planet quadrant one-hot, angular_velocity bucket, comet count) → stores in `clawser/data/board_index.sqlite`.
- Search = cosine over fingerprints. UI shows top-K with episode IDs and a "load this replay" button.
- Indexer is a CLI subcommand: `python -m clawser.cli index-boards`.

### 8. Summarizer = Jinja templates + section registry
- Each tab contributes a section template under `summarizer/templates/*.j2`.
- `builder.build(replay_id, sections=[...])` collects metric outputs, renders each template, concatenates.
- Numbers are referenced inline (e.g. `Player 0 production share Q1: 0.42`). Output is **long-form text with explicit numbers** as the user requested — no short headlines.
- Downloadable as `.txt` or `.md`.

---

## Tab → backend mapping

| Tab                  | Routes                                | Core modules                                  |
|----------------------|---------------------------------------|-----------------------------------------------|
| Board info           | `/api/board/{id}`, `/api/board/similar` | `board/info`, `board/quadrants`, `board/similar_seeds` |
| Trends (per step)    | `/api/trends/{id}`                   | `trends/series`                               |
| Replays & Key moments| `/api/replay/{id}/step/{t}`, `/api/replay/{id}/events` | `replay/parser`, `trends/events`              |
| Detailed & Derived   | `/api/derived/{id}`, `/api/derived/admin` | `derived/registry` + all `derived/*.py`       |
| Model's View         | `/api/model/checkpoints`, `/api/model/run` | `model/checkpoint`, `model/obs_rebuild`, `model/inference`, `model/decode` |
| Summarizer           | `/api/summary/{id}`, `/api/summary/{id}/download` | `summarizer/builder`, `summarizer/exporter`   |

---

## Files to create (the critical ones)

- **`clawser/replay/schema.py`** — pydantic types matching the replay JSON; the rest of the codebase consumes these, never raw dicts.
- **`clawser/replay/loader.py`** — single-file and folder ingestion; reuse JSON parsing, no Rust dependency here.
- **`clawser/model/obs_rebuild.py`** — wrap `orbit_wars_rs.VectorizedOrbitWars` + `debug_set_state` (Rust binding at [src/lib.rs:640](src/lib.rs:640)). This is the single chokepoint for "what did the model see".
- **`clawser/model/inference.py`** — copy the lazy-load + `get_distribution` pattern from [orbit_env.py:977-1007](python_version/orbit_env.py:977); add an `evaluate(obs)` returning launch/target/bucket probabilities **with masks applied** via [orbit_env.py:267](python_version/orbit_env.py:267).
- **`clawser/model/decode.py`** — translates obs index → human label using a table derived from [SPACES.md](SPACES.md) (e.g. `idx 17..21 of planet block k → centroid features for slot k`).
- **`clawser/derived/registry.py`** — the decorator + JSON config. This file is the maintainability anchor.
- **`clawser/derived/README.md`** — single-page recipe: copy this function, change the name, return a number-or-dict, restart server, done.
- **`clawser/board/fingerprint.py` + `clawser/board/similar_seeds.py`** — fingerprint extractor + sqlite-backed cosine search.
- **`clawser/summarizer/templates/*.j2`** — six templates, one per tab.
- **`clawser/web/index.html` + `js/board.js`** — the SVG board view with scrubber, 2x play, action-arrow toggle.
- **`clawser/README.md`** — required by the user. Covers: install, run, drag-drop, how to add a metric, how to register a checkpoint, where the templates live.

## Files to read but **not** modify

- [SPACES.md](SPACES.md) — authoritative obs/action layout; `model/decode.py` references it.
- [src/lib.rs:640](src/lib.rs:640) — `debug_set_state` PyO3 signature.
- [python_version/orbit_env.py:185-330](python_version/orbit_env.py:185), [977-1010](python_version/orbit_env.py:977) — obs-slicing helpers, `PolicyOpponent` loading pattern, action-mask helpers.
- [requirements.txt](requirements.txt) — confirm FastAPI/Jinja2/Plotly availability before adding to deps.

## Reuse, don't reinvent

- **`apply_action_masks_torch` / `_action_masks_numpy`** ([orbit_env.py:267](python_version/orbit_env.py:267), [orbit_env.py:223](python_version/orbit_env.py:223)) — for legal-action masking in Model's View.
- **`PolicyOpponent._lazy_load`** pattern ([orbit_env.py:977](python_version/orbit_env.py:977)) — for checkpoint loading.
- **`OrbitWarsTransformerPolicy`** — required as `policy_class` in `custom_objects`.
- **Rust `debug_set_state`** ([src/lib.rs:640](src/lib.rs:640)) — for state injection.
- **Existing `replay_tool_archive/submission_data/replays/`** — corpus for similar-seed indexing; no need to fabricate data.

## Dependencies to add to requirements.txt

- `fastapi`, `uvicorn[standard]`, `jinja2`, `python-multipart` (for upload).
- `plotly` already present (backend export); `plotly.js` loaded from CDN in frontend.
- No new ML deps — `torch`, `sb4`, `stable-baselines3`, `numpy` already installed.

---

## Verification

1. **Smoke test** — `python -m clawser.run`, open `http://127.0.0.1:8765`, drag `episode-75896068.json` into the upload zone. All six tabs populate without error.
2. **Replay correctness** — On the **Replays** tab, scrub to step 0; planet positions, ownership, ship counts match the replay JSON's `steps[0][0].observation.planets` exactly. Press play at 2× and confirm fleet motion is monotonic.
3. **Obs-rebuild parity** — `pytest clawser/tests/test_obs_rebuild_parity.py`: drives a fresh env through one full episode, asserts each rebuilt obs (via `debug_set_state` path) is bit-identical to the live obs the env produced. **This is the gate** for trusting the Model's View.
4. **Model's View end-to-end** — Select `rl/checkpoints/training_stage_1/smoke7__13.zip`, scrub to a mid-game step. The action arrow points at a *legal* target (passes mask), the centroid ✕ overlays the board near the player's mass, and the launch-probability bar matches `policy.get_distribution(obs).probs[...]` if you call it manually in a Python REPL.
5. **Counterfactual** — Toggle "show action the model would have taken" against the actual replay action; arrows differ when the agent disagrees. No exception when the replay's actor was a non-PPO opponent.
6. **Folder upload** — Drag `replay_tool_archive/submission_data/replays/` (or a 5-file subset). All replays appear in the replay list; switching between them in any tab does not require re-upload.
7. **Metric registry** — Add a dummy `@derived_metric(name="dummy_metric", ...)` function in `derived/economy.py` that returns `{"value": 42}`. Restart server. The metric appears in the Derived tab with a checkbox. Uncheck it → it disappears from `/api/derived/{id}` response and from the summarizer output. Recheck → it returns. No restart needed for enable/disable.
8. **Similar-seed search** — Run `python -m clawser.cli index-boards` once. On the Board tab, click "find similar boards" → top 5 results returned, all loadable as replays.
9. **Summary export** — Click Download on the Summarizer tab → produces a multi-paragraph `.md` file with explicit numbers (production totals, quadrant shares, key-moment timestamps, model-view notes for the picked checkpoint), not a short template stub.