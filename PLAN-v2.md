# Clawser — Improvement Plan v2

Follow-up to the original `PLAN.md`. Implementation v1 is complete (see [CHECKLIST.md](../CHECKLIST.md)) but the result is functional-but-primitive: the UI is a light-theme grid of text metrics, the board view is a static SVG, the Trends page is one Plotly chart with default colors, "Detailed & Derived" and "Model's View" both dump JSON into a `<pre>`, players are labelled `P0/P1`, and the Find-Similar button doesn't actually let you open the matched replay.

This document is the **explicit upgrade plan** — every item lists *what* needs to change, *why* it matters, *how* to do it (with concrete files, functions, data shapes), and *how to verify* it.

The reference for visual polish is [test_agents_v1/viewer.html](../test_agents_v1/viewer.html) — a Canvas-2D dark-theme replay viewer with player-colored glows, animated starfield, fleet trails, scoreboard, and keyboard-driven scrubbing. We borrow its visual vocabulary; clawser keeps its broader analytical scope.

---

## 0. Theme overhaul (foundational — affects every tab)

### Why
The user said *"No color at all"*. Strictly false (the v1 CSS defines `--p0..--p3`), but in practice:
- `web/styles.css` is a **light theme** (`background: #fff`, `--ink: #20242a`) that reads as a forms-page, not a tool.
- [board.js:53](clawser/web/js/board.js:53) hardcodes only **two fleet colors** (`#2474b5`, `#c44e52`) instead of using `--p0..--p3`.
- [trends.js:6-10](clawser/web/js/trends.js:6) lets Plotly auto-pick colors; the `--p*` palette never reaches charts.
- No fonts loaded; everything renders in default `Inter`/`Segoe UI`. The reference uses `Outfit` for UI and `JetBrains Mono` for numbers, which makes data feel *legible*.

### Goal
A **dark space theme** consistent across all six tabs, with **one canonical player palette** referenced from CSS variables AND a JS constant — so trends, board, derived, model, and summary all use the same color for the same player.

### How — concrete changes

**File: [clawser/web/styles.css](clawser/web/styles.css) — full rewrite**

Adopt the reference palette:
```
--bg-base:    #0a0a1a
--bg-panel:   linear-gradient(180deg,#0d0d2b,#060614)
--ink:        #e0e0f0
--muted:      #8a8aa8
--line:       rgba(100,120,255,0.15)
--accent-1:   #6e8efb     /* electric blue */
--accent-2:   #a777e3     /* purple */
--p0-main:    #4fc3f7  --p0-glow: rgba(79,195,247,0.35)
--p1-main:    #ef5350  --p1-glow: rgba(239,83,80,0.35)
--p2-main:    #66bb6a  --p2-glow: rgba(102,187,106,0.35)
--p3-main:    #ffa726  --p3-glow: rgba(255,167,38,0.35)
--neutral:    #555570
```
- Glassmorphic buttons: `background: rgba(110,142,251,0.12); border: 1px solid var(--line);` with `:hover` brightening.
- Tab bar gets a subtle accent underline on the active tab.
- `.metric` cards: dark panel with left-border tinted by category color.
- Add `font-family: "Outfit", system-ui, sans-serif;` for body and `"JetBrains Mono", ui-monospace, monospace;` for `.mono` and number-heavy elements.

**File: [clawser/web/index.html](clawser/web/index.html)**
- Add Google Fonts `<link>` for Outfit (300–700) and JetBrains Mono (400, 500).
- Add a JS constant module `web/js/palette.js` that mirrors the CSS palette so Canvas/Plotly code uses the **same hex values**:
  ```js
  export const PLAYER_COLORS = [
    {main:"#4fc3f7", glow:"rgba(79,195,247,0.35)", bg:"rgba(79,195,247,0.10)"},
    {main:"#ef5350", glow:"rgba(239,83,80,0.35)",  bg:"rgba(239,83,80,0.10)"},
    {main:"#66bb6a", glow:"rgba(102,187,106,0.35)",bg:"rgba(102,187,106,0.10)"},
    {main:"#ffa726", glow:"rgba(255,167,38,0.35)", bg:"rgba(255,167,38,0.10)"}
  ];
  export const NEUTRAL_COLOR = {main:"#555570", glow:"rgba(85,85,112,0.25)"};
  ```
- Load `palette.js` first (`<script src="/js/palette.js">`) so other scripts can read `window.PLAYER_COLORS`.

### Verify
- Open the app — every tab is dark, monospace numbers, accent gradients on the title.
- A planet owned by player 1 in the board canvas, a "P1 ships" trace in trends, the player-1 derived bar, and the player-1 row in the scoreboard are all the **exact same hex** (`#ef5350`).

---

## 1. Replay viewer — promote from primitive SVG to polished Canvas

### Why
[board.js](clawser/web/js/board.js) renders a static SVG snapshot per step:
- Planets don't rotate, even though `angular_velocity` is sent.
- Fleets jump from frame to frame with no interpolation, no trail, no owner glow.
- Only two fleet colors (broken for 3+ player FFA replays).
- Comets are not rendered (the `is_comet` flag is ignored).
- Play loop is `setInterval(..., 250)` with **fixed 250ms** and step jumps of **+2** (skips half the steps!).
- No keyboard shortcuts, no speed control, no step-back/forward, no restart, no jump-to-end.
- No scoreboard panel, no battle log, no current-step header.

The reference [viewer.html](../test_agents_v1/viewer.html) shows what good looks like — Canvas 2D, planet glow gradients, fleet trail gradients, animated starfield, sun corona pulse, ¼×–16× speed, `Space/← →/R/Home/End` shortcuts, per-player scoreboard.

### Goal
A Canvas-based replay tab that:
1. Renders a **starfield + sun + orbits + planets + fleets + comets + actions + centroid** every animation frame.
2. **Interpolates** fleet positions between adjacent steps so motion is smooth even at 1×.
3. Has a real control bar: play/pause, ⏮ restart, ⏪ step-back, ⏩ step-forward, ⏭ end, speed buttons (¼ ½ 1 2 4 8 16), and keyboard shortcuts.
4. Has a **scoreboard** showing each player's name (from `team_names`), ships, planets, production — colored to match planet colors.
5. Has a **battle log** of key moments (already produced by `routes_replays.py /events`); clicking an event jumps to that step.

### How — concrete changes

**File: [clawser/web/js/board.js](clawser/web/js/board.js) — full rewrite as Canvas renderer**

Skeleton:
```js
const canvas = document.getElementById("board-canvas");   // replace #board-svg
const ctx = canvas.getContext("2d");
const state.replay = {...};        // already loaded via app.js
const stepCache = new Map();       // step index -> step JSON (lazy-fetched)
let currentStep = 0;
let speed = 1;                     // multiplier
let playing = false;
let lastFrame = performance.now();
let stepProgress = 0;              // 0..1 progress within current step (for fleet interp)

function tick(now) {
  const dt = now - lastFrame; lastFrame = now;
  if (playing) {
    stepProgress += (dt / BASE_FRAME_MS) * speed;
    while (stepProgress >= 1) { advanceStep(); stepProgress -= 1; }
  }
  render(currentStep, stepProgress);
  requestAnimationFrame(tick);
}
```
- `BASE_FRAME_MS = 200` — at speed 1 each replay step covers 200ms; speeds scale this.
- `render(step, t)` draws: starfield (cached image), sun + corona pulse (`Math.sin(now*0.003)`), faint orbit rings for rotating planets only, planets (glow→body→border→ship-count text→production dots), fleets (trail gradient + glow + dot), comets (dashed orbit + ✦ marker), action arrows if toggle on, centroid ✕ if model overlay enabled.
- **Fleet interpolation**: when the next step is loaded, compute `(x,y)` linearly between this step and next using `t`. For a fleet on a curved path this is approximate but visually fine.
- **Player color**: `PLAYER_COLORS[fleet.owner % 4]` — supports up to 4 players (FFA).
- **Comet**: in the planets array those with `is_comet=true` get a star marker (`✦` text glyph or 5-point ctx path) and dashed orbit ring.

**File: [clawser/web/index.html](clawser/web/index.html) — restructure replay tab**
```html
<section id="tab-replay" class="tab">
  <div id="scoreboard" class="scoreboard"></div>
  <div class="board-stage">
    <canvas id="board-canvas" width="800" height="800"></canvas>
    <div class="board-controls">
      <button id="restart-btn" title="Restart (R)">⏮</button>
      <button id="step-back-btn" title="Back (←)">⏪</button>
      <button id="play-btn" title="Play/Pause (Space)">▶</button>
      <button id="step-fwd-btn" title="Forward (→)">⏩</button>
      <button id="end-btn" title="End (End)">⏭</button>
      <div class="speeds">
        <button data-speed="0.25">¼×</button> ... <button data-speed="16">16×</button>
      </div>
      <input id="step-slider" type="range" min="0" max="0" value="0">
      <span id="step-label" class="mono">0 / 0</span>
      <label><input id="action-toggle" type="checkbox" checked> actions</label>
      <label><input id="centroid-toggle" type="checkbox"> centroid</label>
      <label><input id="orbits-toggle" type="checkbox" checked> orbits</label>
    </div>
  </div>
  <aside class="battle-log">
    <h3>Key moments</h3>
    <ul id="events-list"></ul>
  </aside>
</section>
```

**File: [clawser/web/js/app.js](clawser/web/js/app.js)**
- Add helper `playerLabel(idx)` that reads `state.replay.team_names[idx]` (fallback `"Player ${idx}"`). Used everywhere player text is shown.

**Keyboard shortcuts**: bind on `window`: `Space → toggle play`, `← → → step`, `↑ ↓ → speed up/down`, `R → restart`, `Home/End → first/last`.

**Scoreboard**: rendered each step from current planets' ownership and ships, plus production summed per owner. One card per player, colored background `var(--p{N}-bg)`, monospace numbers.

**Step prefetch**: when the user lands on a replay, fire-and-forget `for (let i=0;i<replay.steps;i+=20) prefetchStep(i)`; on demand fetch contiguous neighbors of `currentStep`.

### Verify
- Drag `episode-75896068.json`, click Play. Fleets glide smoothly (not teleport). Pressing `2×` halves time-per-step. Pressing `← ←` rewinds two steps. Pressing `R` returns to step 0. Closing the tab and reopening keeps the keyboard handlers alive only on the replay tab.
- Open a 4-player FFA replay from `replay_tool_archive/submission_data/replays/`. Players 2 and 3 fleets render in green and orange — not the same color as players 0/1.
- Comet planets show a dashed orbit and ✦ glyph; static planets do not have an orbit ring.

---

## 2. Board Info — make it actually informative

### Why
Currently [board/info.py](clawser/clawser/board/info.py) returns 5 number fields and a tiny `starting_planets` list. The frontend ([board.js:13-17](clawser/web/js/board.js:13)) renders them as 5 plain text cards. The user said:

> *"No enough info in the Board info section"* and *"Add a board to the board info section with these representations"*.

### Goal
A dedicated **Board Info tab** with:
1. A **mini board canvas** showing the *initial* layout (step 0, before any actions) with the same visual treatment as the replay tab — color-coded planets, comet markers, orbit rings, starting-planet halos.
2. A rich metric grid covering everything one might want to know about the board *as a board*, not as a replay.
3. The "Find similar boards" feature done properly (see §3).

### How — concrete changes

**File: [clawser/board/info.py](clawser/clawser/board/info.py) — extend output**

Return additional fields:
- `episode_id`, `seed`, `configuration` (subset: `episodeSteps`, `shipSpeed`, `cometSpeed`, `actTimeout`)
- `team_names` — pass through replay summary
- `rotating_production` (sum over rotating planets) and `static_production`
- `rotating_production_share` = `rotating_production / total_production`
- `production_per_planet` (mean) and `production_stddev`
- `comet_planet_ids` — actual ids, not just count
- For each quadrant: `{ planet_count, rotating_count, production, production_share, quotient }`
  - **Quotient formula** (new — define explicitly): `quotient = production_share * (1 + 0.5 * rotating_share_in_quadrant)`. Gives quadrants with both lots of production AND lots of rotating planets a higher value.
- `starting_planets` — already there, but enrich each entry with `team_name` (resolved from `replay.team_names[owner]`) and `init_x/init_y/radius`.
- `largest_planet` — `{id, production, ships, owner, quadrant}` (often a useful seed-distinguisher).
- `closest_starting_pair` — distance between any two starting planets owned by different players (a "rush distance" indicator).

**File: [clawser/board/quadrants.py](clawser/clawser/board/quadrants.py)**
- Add `quadrant_breakdown(planets, rotating_set) -> dict[str, dict]` returning the per-quadrant dict above.
- Add `quadrant_quotient(production_share, rotating_share_in_quadrant) -> float`.

**File: [clawser/web/js/boardInfo.js](clawser/web/js/boardInfo.js) (NEW)**
- Splits Board Info logic out of `board.js`.
- Renders the mini board canvas (re-uses the renderer from §1, but with `showOrbits=true`, `showFleets=false`, `showActions=false`, no playback controls).
- Renders metric grid in **categorised sections**:
  1. **Identity** — episode id, seed, players, episode steps, ship/comet speeds.
  2. **Layout** — total planets, rotating count, static count, comet count, total production, rotating prod share, mean/stddev production per planet, largest planet.
  3. **Quadrants** — 4 cards, one per quadrant, showing planet count + production share + rotating share + quotient.
  4. **Starting positions** — table: planet id, team name, ships, production, quadrant; closest opponent-pair distance.
- Each metric card uses CSS variables for per-category accent color.

**File: [clawser/web/index.html](clawser/web/index.html)**
- Replace `<div id="board-info" class="grid">` with categorised sub-sections + a new `<canvas id="board-info-canvas">` and a `<div id="board-info-similar">` for §3.

**File: [clawser/api/routes_board.py](clawser/clawser/api/routes_board.py)**
- No new routes for this section; the existing `GET /api/board/{id}` returns the new fields.

### Verify
- For `episode-75896068.json`: Board Info tab shows the actual team names ("typeIIIfairy", "Claws"), seed, planet count = 28, breakdown of rotating/static/comets, four quadrant cards with quotients summing to ~1, a list of the 2 starting planets with team names, and a mini board image with those starting planets glow-haloed.
- For an FFA replay: 4 players in the identity strip, all 4 quadrants reasonably populated, multiple starting planets.

---

## 3. Find similar boards — fix end-to-end

### Why
Three problems compound:
1. The button only renders text divs; the matched replays **are not clickable**, so the feature dead-ends ([board.js:91-94](clawser/web/js/board.js:91)).
2. The sqlite index is built only when the user manually runs `python -m clawser.clawser.cli index-boards`. If they haven't, the button silently returns `[]` and the UI shows a one-line hint that's easy to miss.
3. There's no thumbnail or descriptor of *why* a result is similar — just a path and a cosine score.

### Goal
A working Find-Similar workflow: empty index → user is offered to build it inline → results render as **clickable cards** with a thumbnail and human-readable similarity reasons → click → that replay loads and the UI switches to it.

### How — concrete changes

**File: [clawser/api/routes_board.py](clawser/clawser/api/routes_board.py)**
- New `GET /api/board/index/status` → `{indexed: int, paths: [...]}` (count of rows in sqlite, root paths it scanned).
- New `POST /api/board/index/build` → triggers `index_replays()` synchronously (it's fast for the local corpus; ~557 replays in seconds). Return `{indexed: N, took_ms: M}`. For UX, run in a thread and stream progress with SSE if it gets slow.
- Existing `GET /api/board/{id}/similar` augmented to return — per result — the **delta vector** between query and candidate fingerprints, and a one-line human-readable diff like `"+2 rotating planets, +0.05 Q3 production share"`.
- `POST /api/board/load-similar` already exists and accepts a `path` — ensure it's used by the frontend on click.

**File: [clawser/board/similar_seeds.py](clawser/clawser/board/similar_seeds.py)**
- Extend `search_similar` to also store/return the fingerprint vector and produce a `reasons: [str]` list (top-3 dimensions that contributed most to the similarity, with their values for both replays).
- Add `thumbnail_for(replay_path) -> dict` returning `{planets: [{x,y,r,owner}], comets: [...]}` — minimal data for the frontend to draw a 80×80 mini board.

**File: [clawser/web/js/boardInfo.js](clawser/web/js/boardInfo.js)**
- On Board Info tab load, call `/api/board/index/status`. If empty, render a banner: *"Index is empty — click to build"* with a button that POSTs `/api/board/index/build`.
- "Find similar" renders results as cards:
  ```
  ┌─────────────────────────────────────┐
  │ [80×80 thumbnail]  episode-12345.json│
  │                    score 0.93        │
  │                    +2 rotating,      │
  │                    +0.05 Q3 share    │
  │                    [Open]            │
  └─────────────────────────────────────┘
  ```
- Clicking *Open* calls `POST /api/board/load-similar` with the path → on success, re-runs `refreshReplays()` and `selectReplay(newId)`.

### Verify
- Delete `clawser/clawser/data/board_index.sqlite`. Open Board Info → see "Index is empty" banner. Click Build → progress shown, then 557+ rows indexed.
- Click "Find similar boards" → 5 cards appear with thumbnails. Click a card → that replay loads and the URL/select reflects the change.

---

## 4. Player names everywhere

### Why
The user's spec is explicit: *"P0 and P1 makes no sense when you can view the player's name unless not specified"*. v1 hard-codes `P${player}` in [trends.js:6](clawser/web/js/trends.js:6), tooltips, scoreboard, summary headings.

### Goal
A single source of truth for player labels (`team_names` or `Player {N}` fallback) used by **every** renderer.

### How

**File: [clawser/web/js/app.js](clawser/web/js/app.js)**
- After `selectReplay`, populate `state.playerLabels = state.replay.team_names.map((n, i) => n || \`Player ${i}\`)`.
- Export `window.playerLabel = (i) => state.playerLabels[i] ?? \`Player ${i}\``.

**File audit** — replace hardcoded `P${player}` / `P0/P1` references in:
- [trends.js:6-8](clawser/web/js/trends.js:6) — legend names
- [board.js:41](clawser/web/js/board.js:41) — planet tooltip
- new `boardInfo.js`, `derived.js`, `model.js`, `summary.js`
- backend [summarizer/templates/*.j2](clawser/clawser/summarizer/templates/) — pass `team_names` into the Jinja context (already accessible via `replay.summary()`); update templates to write `{{ team_names[0] }}` instead of `Player 0` (already partly done — audit and unify).

### Verify
- Load `episode-75896068.json`. Trends legend reads "typeIIIfairy ships", "Claws ships". Scoreboard shows real names. Summary text uses the names. No literal "P0" appears anywhere except in deliberate index-style references.

---

## 5. Trends — multiple charts, toggles, color consistency

### Why
[trends.js:11](clawser/web/js/trends.js:11) jams 13+ traces onto one Plotly chart with default colors and no per-metric toggles. The user said:

> *"The Trends page should be able to check and uncheck some graphs. They also do not all need to be on the same graph. Similars can be but same color notation must be maintained throughout."*

### Goal
A panel-stacked layout — one chart per *metric family* — with master toggles for which metrics are visible and a vertical "current step" cursor that follows the replay scrubber.

### How — concrete changes

**File: [clawser/api/routes_trends.py](clawser/clawser/api/routes_trends.py) — extend payload**
- Existing keys: `step`, `players[i].{ships, production, planet_count}`, `fleet_count`.
- Add: `players[i].{ships_in_flight, fleets_owned, comets_held, production_delta_per_step, expansion_radius}` and global `comet_count`.
- `expansion_radius` = max distance from player's centroid to any owned planet at each step.

**File: [clawser/web/index.html](clawser/web/index.html) — restructure trends tab**
```html
<section id="tab-trends" class="tab">
  <div class="trends-toolbar">
    <label><input type="checkbox" data-family="ships" checked> Ships</label>
    <label><input type="checkbox" data-family="production" checked> Production</label>
    <label><input type="checkbox" data-family="planets" checked> Planets</label>
    <label><input type="checkbox" data-family="fleets" checked> Fleets</label>
    <label><input type="checkbox" data-family="comets"> Comets</label>
    <label><input type="checkbox" data-family="expansion"> Expansion radius</label>
  </div>
  <div id="chart-ships"     class="trend-panel"></div>
  <div id="chart-production" class="trend-panel"></div>
  <div id="chart-planets"   class="trend-panel"></div>
  <div id="chart-fleets"    class="trend-panel"></div>
  <div id="chart-comets"    class="trend-panel" hidden></div>
  <div id="chart-expansion" class="trend-panel" hidden></div>
</section>
```

**File: [clawser/web/js/trends.js](clawser/web/js/trends.js) — full rewrite**
- One Plotly chart per family. Each player has a trace using **its canonical color** (`PLAYER_COLORS[i].main`), so player 0 is always cyan, player 1 always red, etc.
- Common layout: dark theme (`paper_bgcolor: 'rgba(0,0,0,0)'`, `plot_bgcolor: 'rgba(255,255,255,0.02)'`, `font: {color: '#e0e0f0'}`).
- All charts share X axis range; on `relayout` of one, propagate to others (`Plotly.relayout(otherDiv, {xaxis: {range}})`).
- Family checkbox shows/hides the chart div (`hidden` attribute).
- Inside each chart, Plotly's built-in legend allows per-trace toggling (so the user can hide just player 1's ship line while keeping player 0).
- A vertical line at `state.currentStep` is added via `shapes` and updated when the scrubber on the Replay tab moves.

### Verify
- Trends tab has 4 visible charts by default; ticking "Comets" reveals a 5th. Unticking "Ships" hides the ships chart entirely.
- Player 0's color in *every* chart matches the player 0 planet color in the replay tab.
- Scrubbing the replay tab's slider moves the vertical line in all visible trend charts.

---

## 6. Detailed & Derived — proper visualisations

### Why
[derived.js:5](clawser/web/js/derived.js:5) does `JSON.stringify(derived.metrics, null, 2)` into a `<pre>`. The user said:

> *"The way things are represented on the Detailed and Derived section is too primitive and there are not enough here."*

### Goal
1. Each metric is rendered with a **viz appropriate to its shape** (scalar / per-player bar / time-series sparkline / pie).
2. Metrics are **grouped by category** in cards.
3. There are **more metrics**, including ones the user implied: presence Q1–Q4, ship-loss rate, expansion rate, model-divergence count.

### How — concrete changes

**File: [clawser/derived/registry.py](clawser/clawser/derived/registry.py) — extend MetricSpec**
```python
@dataclass
class MetricSpec:
    name: str
    category: str           # "presence", "economy", "tempo", "aggression", "control"
    description: str
    fn: Callable
    default_enabled: bool = True
    viz_type: Literal["scalar", "per_player_bar", "per_player_pie",
                       "sparkline", "table", "stacked_area"] = "scalar"
    unit: str = ""           # "ships", "%", "turns"
    format: str = ".2f"      # numeric format for display
    higher_is_better: bool | None = None  # for delta-vs-opponent coloring
```

**File: [clawser/derived/](clawser/clawser/derived/) — new metric files**
- `presence.py` — `presence_q{1..4}_per_player` (already exists — confirm `viz_type="per_player_bar"`).
- `economy.py` — `production_efficiency`, `idle_ship_share`, `ship_loss_per_turn` with `viz_type="per_player_bar"` and `sparkline` variants.
- `tempo.py` — `turns_to_first_launch`, `expansion_rate_planets_per_100_turns`.
- **NEW** `aggression.py` — `launches_per_turn` (per_player_bar), `avg_ships_per_launch`, `aggression_index = launches_per_turn * avg_ships_per_launch`.
- **NEW** `control.py` — `quadrant_control_share_q{1..4}` per player + `quadrant_control_timeline` (stacked_area).
- **NEW** `combat.py` — `sun_crossings_count` per player (uses planet positions and fleet angles per step), `interceptions_count`.
- **NEW** `volatility.py` — `production_share_volatility` (rolling stddev of production share), `lead_changes` (count of ship-lead swaps).

**File: [clawser/web/js/derived.js](clawser/web/js/derived.js) — full rewrite**
- Fetch `/api/derived/admin` to get spec list (now includes `viz_type`, `unit`, `description`, `category`).
- Group by `category` into collapsible sections.
- Each card renders:
  - Title + tooltip on hover with description
  - The metric value(s) using a renderer keyed by `viz_type`:
    - `scalar` → big number + unit + delta-vs-opponent if `higher_is_better` set
    - `per_player_bar` → horizontal bar per player, length proportional to value, colored by player
    - `per_player_pie` → small donut chart
    - `sparkline` → 200×40 inline SVG line chart
    - `stacked_area` → 240×80 stacked area (for quadrant control timeline)
    - `table` → compact HTML table
  - Enable/disable checkbox (existing behavior preserved)

**File: [clawser/api/routes_derived.py](clawser/clawser/api/routes_derived.py)**
- Ensure `/api/derived/admin` returns the new spec fields.
- `/api/derived/{id}` returns `metrics` keyed by name with `value` and a `meta` block carrying `viz_type` etc., so the frontend doesn't have to cross-reference.

### Verify
- Derived tab shows 4-5 categorised cards, ~12+ metrics in total. "presence_q1_per_player" renders as two horizontal bars labelled with team names. "production_share_volatility" renders as a sparkline. Toggling a metric off via its checkbox makes it disappear and excludes it from the summarizer.

---

## 7. Model's View — make 2929 numbers visually meaningful

### Why
The user's most important critique:

> *"Model's view is not decent see how it looks at the moment, what do I do with these 2000+ numbers, I want to see good representations of these."*

[model.js:9](clawser/web/js/model.js:9) literally does `JSON.stringify(data, null, 2)`. The backend already exposes the right hooks ([orbit_env.py:267, 977-1007](../python_version/orbit_env.py:977)) but the UI doesn't use them. The 2929-dim obs is a **structured tensor** (44 my planets × 33 features, 44 enemy × 33, 25 globals — see [SPACES.md](../SPACES.md)) which lends itself perfectly to **heatmaps**.

### Goal
A Model's View tab with 4 sub-views, each tailored to a question the analyst would actually ask:

1. **Observation heatmap** — *"What did the model see?"*
2. **Action distribution** — *"What did the model want to do? With how much confidence?"*
3. **Board overlay** — *"Where on the map did its attention go? Which arrows point where?"*
4. **Feature inspector** — *"Is feature X useful or is it always saturated?"*

Plus a **counterfactual mode**: actual action vs predicted action, side-by-side and overlaid on the board.

### How — concrete changes

**File: [clawser/api/routes_model.py](clawser/clawser/api/routes_model.py) — return a richer payload**
```json
{
  "step": 42,
  "checkpoint": "rl/checkpoints/.../smoke7__13.zip",
  "obs": {
     "my_planets":    [[33 floats] x 44],
     "enemy_planets": [[33 floats] x 44],
     "globals":       [25 floats]
  },
  "obs_meta": {
     "planet_features": ["active flag", "comet flag", ...33 names],
     "global_features": [25 names],
     "active_my_slots": [list of slot indices that are non-padded],
     "slot_to_planet_id": {"0": 12, "1": 5, ...}
  },
  "centroid": {"x": 53.2, "y": 41.7, "radius": 18.0},
  "action_distribution": {
     "per_slot": [
        {"slot": 0, "planet_id": 12, "launch_p": 0.86,
         "target_top10": [{"slot":17,"planet_id":3,"prob":0.41}, ...],
         "bucket_p": [0.05, 0.20, 0.30, 0.45]}, ...
     ],
     "best_action": {"slot": 0, "target_planet_id": 3, "ship_bucket": 3, "ships": 27}
  },
  "actual_action": [
     {"from_planet_id": 12, "angle": 1.7, "ships": 25}, ...
  ],
  "divergence_score": 0.83
}
```

**File: [clawser/model/inference.py](clawser/clawser/model/inference.py)**
- Replace the current "best action only" return with the per-slot distribution. Apply masks via `apply_action_masks_torch` ([orbit_env.py:267](../python_version/orbit_env.py:267)).
- For each of 44 source slots, return `launch_p` (probability of launch=1), top-10 target probabilities, all 4 bucket probabilities. Mask zero-probability targets out before ranking.
- Compute `divergence_score` = mean over actual-action slots of `1 - prob_of_actual_action`.

**File: [clawser/model/decode.py](clawser/clawser/model/decode.py)**
- Add `obs_grid(obs: np.ndarray) -> dict` returning the three arrays above (my_planets `(44,33)`, enemy_planets `(44,33)`, globals `(25,)`).
- Add `decode_centroid(globals_slice, board_size=100) -> (x, y, r)` — un-normalise per [SPACES.md](../SPACES.md) globals 5/6/7.
- Add `slot_to_planet_id(replay, step, perspective_player)` — uses the same canonicalization rules described in SPACES.md to map slot index → actual `planet.id`. This is the bridge between the model's "slot" and the user's "planet on the board".

**File: [clawser/model/activations.py](clawser/clawser/model/activations.py)**
- Keep `top_activations` for backward compat, but add `feature_saturation(obs) -> dict` returning per-feature: fraction of slots where `|value| > 0.95`. Used to flag noisy features.

**File: [clawser/web/index.html](clawser/web/index.html) — Model's View sub-tabs**
```html
<section id="tab-model" class="tab">
  <div class="model-toolbar controls">
    <select id="checkpoint-select"></select>
    <input id="model-step" type="number" min="0" value="0">
    <button id="model-run">Run</button>
    <span id="model-divergence" class="mono"></span>
  </div>
  <nav class="subtabs">
    <button data-sub="obs"      class="active">Observation</button>
    <button data-sub="action">Action distribution</button>
    <button data-sub="board">  Board overlay</button>
    <button data-sub="feature">Feature inspector</button>
  </nav>
  <div id="model-sub-obs"     class="subtab active">
    <canvas id="obs-my"></canvas>
    <canvas id="obs-enemy"></canvas>
    <div id="obs-globals"></div>
    <ul id="muted-features"></ul>   <!-- features the user has muted -->
  </div>
  <div id="model-sub-action"  class="subtab">
    <div id="action-bars"></div>
  </div>
  <div id="model-sub-board"   class="subtab">
    <canvas id="model-board-canvas"></canvas>
    <div class="controls">
      <label><input id="show-predicted" type="checkbox" checked> predicted</label>
      <label><input id="show-actual"    type="checkbox" checked> actual</label>
      <label><input id="show-centroid"  type="checkbox" checked> centroid</label>
    </div>
  </div>
  <div id="model-sub-feature" class="subtab">
    <select id="feature-select"></select>
    <canvas id="feature-distribution"></canvas>
    <p id="feature-saturation"></p>
  </div>
</section>
```

**File: [clawser/web/js/model.js](clawser/web/js/model.js) — full rewrite**
- **Observation sub-tab**: render two `(44, 33)` heatmaps side-by-side with a diverging colormap (blue=−1, gray=0, red=+1). Hovering a cell shows `{slot, planet_id, feature_name, value}`. Hovering a row highlights that planet on a small accompanying mini-board. Globals rendered as a horizontal bar chart of 25 bars, labelled.
- **Action sub-tab**: per-slot accordion. Each slot row shows: planet id, launch probability bar (0–1), and on click expands to show target distribution (top-10 horizontal bars) + 4 ship-bucket bars. Slots with `launch_p < 0.05` collapsed by default. "Best action" pinned at top.
- **Board overlay sub-tab**: re-uses the canvas board renderer from §1, but adds:
  - Centroid ✕ marker at `decode_centroid` coords.
  - Predicted action arrows (`predicted` toggle): from each source planet to its top-target, **thickness ∝ probability**. Color = predicted-action-blue.
  - Actual action arrows (`actual` toggle): same source/target but pulled from `actual_action`. Color = white outline.
  - Both shown together = counterfactual visualisation (where they overlap, you see both colors stacked).
- **Feature inspector sub-tab**: dropdown lists all 33 planet features and 25 globals. Selecting one shows a horizontal bar of values across all 44 slots (planet block) or a single value (global), plus its saturation %. A "Mute" button adds the feature index to `localStorage.clawser.mutedFeatures`; muted features are dimmed in the Observation heatmap and excluded from the summarizer's "model view" section.

**File: [clawser/web/js/heatmap.js](clawser/web/js/heatmap.js) (NEW)**
- Small canvas helper: `drawHeatmap(canvas, matrix, {colormap, hover, cellSize})`.

### Verify
- Pick `rl/checkpoints/training_stage_1/smoke7__13.zip`, set step 42, click Run.
  - Observation tab: two heatmaps with cells. Hover a cell on the "my_planets" map at slot 3 column 12 → tooltip says `slot 3 (planet id 17): production = 0.42`.
  - Action tab: rows for the 5 slots whose launch probability > 0.05. Expanding the top one shows the predicted target's planet id and a probability of, say, 0.41.
  - Board overlay: the centroid ✕ is roughly between the player's planets. Predicted blue arrows visible. Toggling "actual" on adds white outlines that may differ.
  - Feature inspector: pick "centroid x-offset" → 44 bars showing distribution. Saturation says e.g. "2/44 slots saturated".
- Mute "rotating flag" → it disappears from the heatmap tinting and from the summary.
- The number `divergence_score` is shown in the toolbar; it changes step to step.

---

## 8. Summarizer — long-form, number-rich, rendered preview

### Why
The user said *"Improve the summarizer"*. v1 produces short bullet-style sections that read like field labels. The original PLAN.md spec was "long-form text with explicit numbers… no short headlines." That bar isn't met yet.

### Goal
1. **Rendered markdown preview** alongside the textarea — so the analyst can see the document while building it.
2. Templates that produce **paragraph-length** sections with real prose and numerical references inline.
3. **New sections** that exploit data we now expose: model-divergence highlights, quadrant-control timeline, decision divergence at sample steps, similar-board callouts.

### How — concrete changes

**File: [clawser/summarizer/templates/](clawser/clawser/summarizer/templates/) — rewrite**
- `header.j2` — frontmatter block (`---\nepisode_id: ...\nseed: ...\nteam_names: [...]\ngenerated_at: ...\nclawser_version: ...\n---`).
- `board.j2` — 3-paragraph: identity sentence; layout description (planets, rotating share, comets); quadrant breakdown with quotients in prose ("Quadrant Q3 holds 32% of total production over 9 of 28 planets, weighted upward by 5 rotating planets, yielding a strategic quotient of 0.41…").
- `trends.j2` — per-player paragraphs covering ship/production/planet trajectories with min/max/mean and the steps at which extrema occurred.
- `key_moments.j2` — top 8 events as a numbered narrative ("On step 73, typeIIIfairy launched 41 ships from planet 12 toward planet 5, the largest single launch of the game.").
- `derived.j2` — only metrics whose `default_enabled` is true and not muted; each rendered as a sentence "X is 0.42 for Player 0 vs 0.38 for Player 1 (a 0.04 advantage)".
- `model_view.j2` — *NEW prose section*. Picks 3 sample steps (early, mid, late), runs the selected checkpoint, describes: what features dominated, where the centroid was, what the model would have done, divergence score, top muted features and why they were muted.
- `similar_boards.j2` — *NEW*. If the index has results, lists the top 3 similar replays with their reason strings.
- `closing.j2` — *NEW*. One-paragraph "outcome" summary using `replay.rewards` and `statuses`.

**File: [clawser/summarizer/builder.py](clawser/clawser/summarizer/builder.py)**
- Pass into the Jinja context: `team_names`, `derived_metrics` (dict of name→value), `events` (key moments), `model_samples` (list of 3 (step, model_payload) for sampled steps), `similar_results` (top-3 similar boards if index exists), `quadrant_breakdown`.
- Add `sample_steps_for_model(replay, n=3)` that picks: 10% step, 50% step, 90% step.

**File: [clawser/api/routes_summary.py](clawser/clawser/api/routes_summary.py)**
- Build endpoint returns `{markdown: "...", json_sidecar: {...}}` so the frontend has both the rendered text AND the structured data used to produce it (useful for downstream LLM prompts).
- Download endpoint accepts `fmt: "md" | "txt" | "json"`. `md` is the human-readable doc, `json` is the structured sidecar.

**File: [clawser/web/js/summary.js](clawser/web/js/summary.js)**
- Load `marked.js` from a CDN in [index.html](clawser/web/index.html).
- After Build, render the markdown in a `<div id="summary-rendered">` next to the existing `<textarea>` (split-view).
- Drag-handle on each section in the section list to **reorder** sections (persisted in `localStorage`); reordered list is sent in the `sections` array.

### Verify
- Build a summary for `episode-75896068.json`. The Markdown preview shows e.g. 8 sections each ~2-4 paragraphs long, with numbers everywhere ("Total production at step 250: 142.0 (+38% vs step 0)…"). The "Model view" section names the checkpoint, lists the sample step's divergence score, and quotes the dominant features.
- Download `.md` produces a file with frontmatter; download `.json` produces the structured sidecar with all the inputs the templates used.
- Reorder sections by drag → next build reflects new order.

---

## 9. File-by-file impact summary

| File | Change |
|---|---|
| [clawser/web/styles.css](clawser/web/styles.css) | Full rewrite: dark theme, palette tokens, typography |
| [clawser/web/index.html](clawser/web/index.html) | Tab restructure, font links, sub-tabs in Model, board canvas |
| [clawser/web/js/palette.js](clawser/web/js/palette.js) | NEW — JS-mirror of CSS palette |
| [clawser/web/js/app.js](clawser/web/js/app.js) | Add `playerLabel`, `currentStep` cross-tab state |
| [clawser/web/js/board.js](clawser/web/js/board.js) | Full rewrite: Canvas, animation, scoreboard, controls |
| [clawser/web/js/boardInfo.js](clawser/web/js/boardInfo.js) | NEW — categorised metrics + similar-boards UI |
| [clawser/web/js/trends.js](clawser/web/js/trends.js) | Multi-panel charts with palette + step cursor |
| [clawser/web/js/derived.js](clawser/web/js/derived.js) | Viz-typed renderers, categorised cards |
| [clawser/web/js/model.js](clawser/web/js/model.js) | Sub-tabs: obs heatmap, action bars, board overlay, feature inspector |
| [clawser/web/js/heatmap.js](clawser/web/js/heatmap.js) | NEW — canvas heatmap helper |
| [clawser/web/js/summary.js](clawser/web/js/summary.js) | Rendered preview + reorderable sections |
| [clawser/clawser/board/info.py](clawser/clawser/board/info.py) | Add rotating-prod, quadrant breakdown, largest planet, rush distance |
| [clawser/clawser/board/quadrants.py](clawser/clawser/board/quadrants.py) | Add `quadrant_breakdown`, `quadrant_quotient` |
| [clawser/clawser/board/similar_seeds.py](clawser/clawser/board/similar_seeds.py) | Reasons strings, thumbnails |
| [clawser/clawser/derived/registry.py](clawser/clawser/derived/registry.py) | Extend MetricSpec with viz_type/unit/format |
| [clawser/clawser/derived/](clawser/clawser/derived/) | NEW: aggression.py, control.py, combat.py, volatility.py |
| [clawser/clawser/model/inference.py](clawser/clawser/model/inference.py) | Per-slot distribution, divergence score |
| [clawser/clawser/model/decode.py](clawser/clawser/model/decode.py) | Add `obs_grid`, `decode_centroid`, `slot_to_planet_id` |
| [clawser/clawser/model/activations.py](clawser/clawser/model/activations.py) | Add `feature_saturation` |
| [clawser/clawser/api/routes_board.py](clawser/clawser/api/routes_board.py) | New `/index/status`, `/index/build`; thumbnail; reasons |
| [clawser/clawser/api/routes_model.py](clawser/clawser/api/routes_model.py) | Richer payload (per-slot dist, obs grids) |
| [clawser/clawser/api/routes_trends.py](clawser/clawser/api/routes_trends.py) | Add comets, expansion radius, ships-in-flight |
| [clawser/clawser/api/routes_summary.py](clawser/clawser/api/routes_summary.py) | Return markdown + sidecar; format choice |
| [clawser/clawser/summarizer/templates/](clawser/clawser/summarizer/templates/) | Rewrite all + add `model_view.j2`, `similar_boards.j2`, `closing.j2` |
| [clawser/clawser/summarizer/builder.py](clawser/clawser/summarizer/builder.py) | Sample steps, pass richer context |

---

## 10. Verification end-to-end

After all sections are implemented:

1. **Smoke** — `python -m clawser.run`, drop `episode-75896068.json`, all 6 tabs render with the dark theme using real team names.
2. **Replay polish** — playback at 4× is smooth; fleet trails render in player colors; comet planets show ✦; keyboard shortcuts work.
3. **Board info** — mini board canvas shows initial layout; quadrant cards show quotients; metric grid covers seed, episode steps, rotating share, etc.
4. **Find similar** — first visit prompts to build index; build runs; clicking a result loads that replay.
5. **Trends** — 4 charts visible by default; toggling families hides/shows charts; player-1 color is the same red across all charts and the replay tab.
6. **Derived** — categorised cards with bars/sparklines, not JSON; ≥12 metrics including the new aggression/control/combat/volatility ones.
7. **Model's view** — checkpoint+step → 4 sub-views populated; feature mute affects heatmap and summary; divergence score shown in toolbar.
8. **Summarizer** — Build shows Markdown preview alongside the textarea; sections are reorderable; downloaded `.md` has frontmatter and 4-paragraph sections; `.json` sidecar contains all inputs.
9. **Tests** — `pytest clawser/tests` still green; add `test_decode_grid.py` for `obs_grid`, `test_quadrant_quotient.py` for the new formula, `test_similar_reasons.py` for the diff strings.
