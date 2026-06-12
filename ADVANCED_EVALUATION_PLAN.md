# Advanced Heuristic Evaluation Plan

Status: investigative design only. No implementation is proposed in this file as completed work.

Goal: design a pure-heuristic position evaluator that returns `P_feels_win in [0, 1]` for a seat in the current Orbit Wars state. The evaluator should be tunable from harvested replays, useful as a richer `score_state` replacement for rollout cutoffs/search, and expressive enough to capture initiative, active fleets, combat momentum, production economics, positional geometry, and opponent counterplay.

## 1. North Star

The current simple MCTS cutoff evaluator is basically:

```text
score ~= 0.4 * ship_share + 0.6 * production_share
```

That is sane, but it misses the parts that often decide games:

- fleets already in flight that will flip planets soon
- whether a player can safely do nothing for several ticks
- whether the player has the next forcing move
- whether production is actually defendable
- whether ships are concentrated usefully or stranded
- whether combat is about to erase apparently good material
- whether an opponent has a cheaper recapture path
- map-specific tempo from orbiting planets, sun crossings, and comets

The advanced evaluator should answer:

```text
If everyone plays roughly competent local tactics from here,
how winning does this position feel for player p?
```

It is not a neural model. It is a weighted, inspectable stack of feature groups, projections, and small deterministic simulations.

## 2. Output Shape

For a player `p`, produce:

```text
raw_score(p) = weighted_sum(feature_groups(p)) + interaction_terms(p)
P_feels_win(p) = sigmoid(raw_score(p) / temperature)
```

For multi-player games, optionally normalize across active seats:

```text
soft_win_share(p) = exp(raw_score(p) / tau) / sum_active exp(raw_score(i) / tau)
```

Recommended API concept:

```text
evaluate(env, player, config) -> EvalBreakdown {
    value_01,
    raw_score,
    confidence,
    horizon_breakdowns,
    feature_group_scores,
    top_positive_reasons,
    top_negative_reasons
}
```

The final `[0, 1]` number is the product surface, but the breakdown is essential for tuning and debugging.

## 3. Architecture

Think of the evaluator as four layers.

### Layer A: Static Snapshot

Cheap features from the current state and existing caches:

- ships on planets
- ships in fleets
- production controlled
- planet count
- neutral production remaining
- rank by ships and production
- fleet count and drizzle/fragmentation
- quadrant ships/production/planets
- border adjacency and frontier ships
- inbound enemy/friendly ships
- vulnerability within 25/50 ticks
- reinforcement potential

Most of this vocabulary already exists in `StepCaches` and `V3StepCaches`.

### Layer B: Deterministic Projection

Forward-project only deterministic game mechanics:

- no new player actions
- production continues
- planets move
- fleets move
- fleet collisions resolve
- comets spawn/expire if within horizon
- combat resolves exactly or approximately

This answers: "If everyone does nothing, whose current commitments are already winning?"

This is where the requested active-fleet resolution and fast-forwarding live.

### Layer C: Local Initiative Probes

Evaluate plausible next moves without a full search:

- run Producer-like candidate generation for player `p`
- run Producer variants for opponents
- score best attack, defense, recapture, regroup, expansion, and evacuation opportunities
- estimate whether `p` has forcing moves before opponents do

This answers: "Who has useful threats and who is just reacting?"

### Layer D: Meta Calibration

Convert raw heuristic scores to a calibrated `[0, 1]`:

- fit weights from replay outcomes
- fit temperature per game phase and player count
- fit map-cluster modifiers
- fit confidence from feature disagreement and projection volatility

This answers: "Historically, how often do positions with this heuristic profile win?"

## 4. Core Projection Engines

### 4.1 Quiet Fast-Forward

Run deterministic no-op projections at several horizons:

```text
H = [1, 3, 5, 8, 13, 21, 34, 55]
```

For each horizon:

- clone state
- all players submit empty actions
- step forward `H`
- compute material, production, ownership, active fleets, terminal status
- record deltas from current state

Tunable features:

- `quiet_value_h1`, `quiet_value_h3`, ...
- `quiet_terminal_bonus`
- `quiet_prod_delta_weight`
- `quiet_ship_delta_weight`
- `quiet_planet_flip_weight`
- `quiet_fleet_resolution_weight`
- `quiet_volatility_penalty`

Interpretation:

- If no-op improves our position, our existing threats are live.
- If no-op collapses us, our current "material" is fake or overexposed.
- If no-op is stable but static metrics are behind, we may need initiative rather than patience.

### 4.2 Event-Queue Fleet Resolver

A faster alternative to full stepping for feature extraction:

- precompute predicted planet positions for horizon `H`
- for each fleet, trace earliest collision with any planet, sun, or board edge
- bucket arrivals by `(planet, tick, owner)`
- resolve per-tick combat on each planet
- add production between arrivals

This is very close to Producer's `estimate_existing_arrivals` plus `build_garrison_status`.

Tunable features:

- `incoming_friendly_confirmed`
- `incoming_enemy_confirmed`
- `soon_to_flip_prod`
- `soon_to_lose_prod`
- `fleet_waste_sun`
- `fleet_waste_bounds`
- `fleet_arrival_overkill`
- `fleet_arrival_underkill`
- `fleet_arrival_tie_loss`
- `fleet_eta_decay`

This should be the primary explanation engine for "ships in flight matter."

### 4.3 Combat Simulation Scars

For each projected combat event:

- ships destroyed by owner
- ownership flips
- defender garrison consumed
- overkill wasted
- arrival tie annihilation
- friendly and enemy reinforcements arriving just after resolution

Features:

- `combat_net_kill_ratio`
- `combat_prod_swing`
- `combat_garrison_swing`
- `combat_overkill_waste`
- `combat_underkill_shortfall`
- `combat_timing_error`
- `combat_followup_window`
- `combat_trade_quality`

Key idea: not all captured production is equal. Capturing by 1 ship with enemy reinforcements arriving in 2 ticks is a liability, not an asset.

### 4.4 No-Op Safety Curve

Instead of one no-op value, compute a curve:

```text
safety_curve[p][h] = eval_static(noop_forward(h), p)
```

Derived features:

- slope over short horizon
- slope over long horizon
- minimum drawdown
- time to collapse
- time to overtake leader
- volatility amplitude
- first horizon where `p` becomes rank 1
- first horizon where `p` loses home quadrant

Tunable features:

- `safe_to_wait_bonus`
- `must_act_now_penalty`
- `delayed_threat_bonus`
- `quiet_slope_weight`
- `quiet_drawdown_penalty`

This directly captures "fastforwarding the game by multiple X steps."

## 5. Producer-Style Initiative

Producer already contains the right kind of abstraction:

- build future positions
- estimate existing arrivals
- project garrisons
- shortlist targets
- compute safe drain
- score attack/defense/regroup candidates
- greedily select feasible waves

For evaluation, do not only ask "what move would Producer play?" Ask "how many high-quality moves exist, how forcing are they, and who gets them first?"

### 5.1 Initiative Terms

For player `p`:

- best offensive candidate score
- sum of top-k offensive candidate scores
- best defensive save score
- best regroup score
- count of targets above ROI threshold
- safe drain capacity
- capture floor gaps
- ETA advantage over nearest opponent
- threat persistence after likely recapture
- ability to create two threats in different quadrants

For opponents:

- same terms from each opponent seat
- strongest opponent threat against `p`
- average opponent threat
- coalition pressure in 4p
- diagonal/cross-map pressure

Tunable features:

- `initiative_best_attack`
- `initiative_topk_attack`
- `initiative_defense_needed_penalty`
- `initiative_safe_drain`
- `initiative_eta_advantage`
- `initiative_multi_threat`
- `opponent_best_attack_penalty`
- `opponent_counterplay_penalty`
- `four_player_coalition_pressure`

### 5.2 Producer Variant Ensemble

Run multiple heuristic personalities as probes:

- Balanced
- Blitz
- Longview
- Fortress
- Conservative
- Wide

Each variant reveals a different pressure surface:

- Blitz asks whether a position has immediate tactical bite.
- Longview asks whether there are profitable slow captures.
- Fortress asks whether the position can be defended and consolidated.
- Wide asks whether many lanes are open.

Features:

- best value across variants
- disagreement across variants
- variant-specific best move classes
- whether multiple variants agree on the same target
- whether only one risky variant likes the position

Tunable features:

- `variant_blitz_weight`
- `variant_longview_weight`
- `variant_fortress_weight`
- `variant_consensus_bonus`
- `variant_disagreement_penalty`

### 5.3 Initiative Race

For each valuable target, estimate:

```text
my_best_eta_to_capture
enemy_best_eta_to_capture
my_cost_to_capture
enemy_cost_to_capture
my_recapture_eta
enemy_recapture_eta
```

Features:

- `race_eta_margin`
- `race_cost_margin`
- `race_recapture_margin`
- `race_denial_value`
- `race_first_mover_bonus`
- `race_second_mover_trap_penalty`

This is especially important for neutral planets and recently flipped high-production planets.

## 6. Feature Groups

All groups below should expose tunable weights and optionally phase-specific weights.

### 6.1 Material

Features:

- controlled ships share
- fleet ships share
- planet ships share
- log ships share
- ships versus strongest opponent
- ships versus softmax opponent aggregate
- reserve-adjusted ships
- effective ships after projected combat
- active committed ships
- stranded ships
- ships trapped behind sun or bad geometry

Parameters:

- `w_ship_share`
- `w_log_ship_share`
- `w_fleet_ship_share`
- `w_planet_ship_share`
- `w_effective_ship_share`
- `w_stranded_ship_penalty`
- `w_committed_ship_quality`

### 6.2 Production Economy

Features:

- production share
- production rank
- projected production after no-op horizons
- secure production
- contested production
- neutral production accessible
- production per ship invested
- production behind defensive depth
- production in threatened quadrant
- production growth slope

Parameters:

- `w_prod_share`
- `w_projected_prod_share`
- `w_secure_prod`
- `w_contested_prod`
- `w_neutral_prod_access`
- `w_prod_growth_slope`
- `w_prod_per_ship_efficiency`

### 6.3 Planet Control

Features:

- planet count share
- high-value planet count
- home/foundation planets retained
- newly captured planets
- planets likely lost soon
- planets likely gained soon
- central/edge control depending on map cluster
- orbital lane control

Parameters:

- `w_planet_share`
- `w_high_value_planets`
- `w_home_security`
- `w_projected_flip_gain`
- `w_projected_flip_loss`
- `w_orbital_lane_control`

### 6.4 Active Fleets

Features:

- inbound friendly to own planets
- inbound friendly to enemy/neutral planets
- inbound enemy to own planets
- fleets with confirmed target
- fleets likely to miss
- fleets likely sun-crossing failure
- overkill/underkill
- fleet ETA distribution
- fleet fragmentation/drizzle
- synchronized fleet arrivals
- split-wave weakness

Parameters:

- `w_confirmed_attack_fleet`
- `w_confirmed_reinforce_fleet`
- `w_enemy_inbound_penalty`
- `w_miss_penalty`
- `w_sun_waste_penalty`
- `w_overkill_penalty`
- `w_underkill_penalty`
- `w_arrival_sync_bonus`
- `w_fragmentation_penalty`

### 6.5 Defense and Vulnerability

Features:

- enemy hit power within 25/50 ticks
- friendly reinforce power within 25 ticks
- vulnerability per planet
- safe drain per source
- defense deficit
- earliest loss turn
- garrison reserve quality
- abandonable low-value planets
- high-production planets underdefended

Parameters:

- `w_enemy_hit_25`
- `w_enemy_hit_50`
- `w_reinforce_25`
- `w_vulnerability`
- `w_safe_drain`
- `w_defense_deficit`
- `w_earliest_loss`
- `w_high_prod_underdefended`
- `w_abandon_ok_discount`

### 6.6 Expansion and ROI

Features:

- best neutral capture ROI
- top-k neutral ROI
- future capture cost
- safe send fraction
- ETA to neutral
- opponent ETA to same neutral
- neutral capture overkill
- neutral production unlock speed
- expansion chain value

Parameters:

- `w_best_expansion_roi`
- `w_topk_expansion_roi`
- `w_eta_to_neutral`
- `w_eta_advantage_neutral`
- `w_safe_send_fraction`
- `w_chain_expansion`
- `w_capture_cost`

### 6.7 Spatial Control

Features:

- quadrant production share
- quadrant ship share
- border adjacency
- frontier ships
- pressure between players
- second-front risk
- center access
- edge raiding access
- choke points near sun
- orbital phase alignment

Parameters:

- `w_quadrant_prod`
- `w_quadrant_ships`
- `w_frontier_ships`
- `w_border_adjacency`
- `w_pressure_to_enemy`
- `w_pressure_from_enemy`
- `w_second_front_risk`
- `w_center_access`
- `w_edge_access`
- `w_sun_choke`

### 6.8 Tempo

Features:

- first useful launch timing
- current launch rate
- ships launched per turn
- useful action count this turn
- ability to create threats faster than opponents
- no-op safety curve
- delayed payoff from in-flight fleets
- turn-clock phase
- remaining episode length

Parameters:

- `w_launch_tempo`
- `w_useful_action_count`
- `w_noop_safety`
- `w_must_act_penalty`
- `w_delayed_payoff`
- `w_phase_tempo`
- `w_endgame_urgency`

### 6.9 Map and Phase Context

Features:

- economy cluster
- orbit cluster
- spatial cluster
- player-specific board raw features
- rotating/static mix
- neutral density
- production gini
- sun-blocked fraction
- comet schedule proximity
- 2p versus 4p
- opening/midgame/endgame phase

Parameters:

- `cluster_weight_overrides`
- `phase_weight_overrides`
- `player_count_weight_overrides`
- `comet_phase_weight`
- `opening_weight_scale`
- `endgame_weight_scale`

## 7. Wild Heuristic Ideas Worth Testing

These should start as low-weight experimental terms, each with telemetry.

### 7.1 Threat Shadow

For every enemy planet, measure how much of our empire lies inside its plausible attack cone over the next `H` ticks. Do the same from our planets to theirs.

Signal:

- we are winning if our threat shadow covers more valuable production than theirs
- losing if our production is inside multiple overlapping enemy shadows

Parameters:

- `w_threat_shadow_value`
- `shadow_horizon`
- `shadow_distance_decay`
- `shadow_production_scale`

### 7.2 Initiative Debt

If a player has multiple urgent defenses and no high-ROI attack, they owe future actions. The position may look materially equal but feel bad.

Features:

- count urgent saves needed
- ships required to stabilize
- turns until each defense expires
- number of separate sources needed

Parameters:

- `w_initiative_debt`
- `debt_urgency_decay`
- `debt_multi_lane_penalty`

### 7.3 Latent Forks

A source planet is valuable if one fleet from it threatens multiple high-value targets with similar ETA/cost. This creates decision pressure.

Parameters:

- `w_latent_fork`
- `fork_eta_window`
- `fork_min_target_value`

### 7.4 Recapture Trap Detector

A capture is suspicious if the enemy can recapture cheaply after our fleet lands, especially if we spent a large fraction of a key garrison.

Parameters:

- `w_recapture_trap_penalty`
- `recapture_eta_window`
- `recapture_cost_ratio_threshold`

### 7.5 Overloaded Defender

A defender is overloaded if the same friendly source is the only realistic defense for multiple threatened planets.

Parameters:

- `w_overloaded_defender_penalty`
- `overload_horizon`
- `overload_source_capacity_scale`

### 7.6 Zugzwang / Waiting Value

Compare:

```text
best_eval_after_my_best_move
eval_after_noop
eval_after_enemy_best_move
```

If no-op is nearly as good as acting, the player is comfortable. If every no-op collapses and best move only barely saves, the player is under pressure.

Parameters:

- `w_waiting_value`
- `w_forced_move_penalty`
- `waiting_horizons`

### 7.7 Plan Compression

A position is easier to play if the best plan uses few high-confidence moves. A position is fragile if it requires many precisely timed launches.

Parameters:

- `w_plan_compression`
- `w_plan_complexity_penalty`
- `min_confident_move_score`

### 7.8 Orbital Timing Window

Some captures are only good because planets align briefly. Estimate whether a player has an upcoming low-cost intercept window.

Parameters:

- `w_orbital_window`
- `orbital_window_horizon`
- `orbital_eta_improvement_threshold`

### 7.9 Sun Tax

Every source-target pair has a hidden tax if the direct path crosses or grazes the sun, forcing slower/less reliable shots.

Parameters:

- `w_sun_tax`
- `sun_tax_radius`
- `sun_tax_eta_penalty`

### 7.10 Kingmaker / Coalition Risk in 4p

A 4p leader may be less winning than raw score says if two opponents can both attack their frontier cheaply.

Parameters:

- `w_leader_coalition_risk`
- `coalition_pressure_softmax_tau`
- `coalition_frontier_radius`

### 7.11 Spoiler Drag

If a weak opponent's remaining fleets mostly hit us rather than the leader, discount our position. If they hit the leader, add a small bonus.

Parameters:

- `w_spoiler_drag`
- `spoiler_strength_cutoff`
- `spoiler_inbound_horizon`

### 7.12 Conversion Momentum

Measure whether recent turns converted advantages into durable production, or merely shuffled ships.

Parameters:

- `w_conversion_momentum`
- `conversion_window`
- `durable_prod_min_age`

## 8. Fitting From Replays

### 8.1 Training Rows

For each replay, each step, each player:

- state snapshot
- feature vector
- terminal win/loss label
- terminal reward
- player count
- step index and phase
- board clusters
- maybe final rank, not only binary win

Existing offline shards already provide `obs`, `reward`, `episode_id`, and `step`. The new harvester should add heuristic feature vectors and breakdowns.

### 8.2 Targets

Primary:

```text
target = 1 if player eventually wins else 0
```

Secondary:

- final rank
- final ship share
- final production share
- time-adjusted win
- comeback-adjusted value
- smoothed target based on remaining steps

Important: early game positions are naturally less certain. Calibration should avoid forcing early states to extreme values just because the eventual winner is known.

### 8.3 Weight Fitting

Start with transparent models:

- logistic regression with L1/L2 regularization
- elastic net
- monotonic constrained regression for obvious terms
- phase-specific logistic models
- separate 2p and 4p models
- map-cluster-specific intercepts

Then allow controlled interactions:

- production share * defense security
- fleet advantage * confirmed arrival quality
- expansion ROI * phase
- leader status * coalition risk
- no-op slope * initiative

Do not jump straight to a black-box model, because inspectability is the point.

### 8.4 Calibration Metrics

Track:

- Brier score
- expected calibration error
- AUC
- log loss
- reliability curves by phase
- reliability curves by player count
- reliability curves by board cluster
- top-decile win rate
- bottom-decile loss rate
- value monotonicity over replay time

Also track usefulness for search:

- candidate action selection win rate
- rollout cutoff agreement with deeper rollout
- tournament Elo delta when replacing simple `score_state`
- runtime per eval

### 8.5 Replay Curation

Use multiple datasets:

- strong-vs-strong games
- self-play generations
- rule-agent tournaments
- known bad-policy games for anti-patterns
- close games
- blowouts
- comeback games

Weighting ideas:

- upweight strong players
- upweight close games for calibration near 0.5
- upweight midgame states where decisions matter
- downweight terminal-adjacent trivial states
- separate "human/replay truth" and "self-play truth"

## 9. Configuration Shape

Use a versioned config profile, likely TOML/JSON/YAML later:

```text
version = 1
output_temperature = 1.0
player_count_mode = "separate_2p_4p"
phase_mode = "opening_mid_end"

[horizons]
quiet = [1, 3, 5, 8, 13, 21, 34, 55]
fleet_resolution = 60
initiative = 24
defense = 50

[weights.material]
ship_share = ...
effective_ship_share = ...
stranded_ship_penalty = ...

[weights.production]
prod_share = ...
secure_prod = ...
projected_prod_share_h13 = ...

[weights.initiative]
producer_best_attack = ...
producer_variant_consensus = ...
opponent_counterplay_penalty = ...

[phase.opening.overrides]
neutral_roi = ...
home_security = ...

[phase.endgame.overrides]
production_share = ...
terminal_score = ...
```

Every term should be:

- named
- bounded or normalized
- logged in breakdowns
- individually disableable
- fitted or manually settable

## 10. Runtime Budget

Possible tiers:

### Tier 0: Static

Only caches and current state.

- target: microseconds
- use: training features, cheap policy diagnostics

### Tier 1: Fleet Projection

Event-queue active fleet resolver for `H <= 60`.

- target: sub-millisecond to low milliseconds
- use: default evaluator

### Tier 2: Quiet Fast-Forward

Clone env and no-op step at multiple horizons.

- target: a few milliseconds depending on horizons
- use: MCTS cutoff, candidate ranking, diagnostics

### Tier 3: Initiative Probes

Producer/variant candidate scoring for all seats.

- target: tens of milliseconds if naive; optimize after proof
- use: search root, replay analysis, high-value decisions

### Tier 4: Mini Search

One-ply or two-ply selected candidate actions, still scored heuristically.

- target: optional
- use: stronger agent, not baseline evaluator

## 11. Integration Points

Potential future integration targets:

- replace or augment `score_state` in `src/mcts.rs`
- expose a Rust eval function for tournament/search
- expose Python bindings for offline feature harvesting
- add Clawser derived metrics to visualize heuristic breakdowns over replays
- compare against `win_value_net` predictions, not necessarily replace them

Important distinction:

- heuristic eval is inspectable and tunable
- win-value net is learned and compact
- best setup may blend them:

```text
final_value = blend(
    heuristic_eval,
    win_value_net,
    confidence = heuristic_confidence
)
```

## 12. Validation Plan

### Step 1: Baseline Reproduction

Fit only static material/production features and confirm it approximates the current simple scorer.

### Step 2: Active Fleet Value

Add fleet resolver features. Validate on positions where the current material score is wrong because in-flight fleets are about to flip planets.

### Step 3: No-Op Curve

Add fast-forward horizons. Validate that positions with strong existing threats score higher before the fleet lands.

### Step 4: Defense/Vulnerability

Add earliest-loss and defense deficit terms. Validate that exposed production is discounted.

### Step 5: Producer Initiative

Add Producer candidate features. Validate that positions with forcing attacks improve, and positions requiring many defensive moves decline.

### Step 6: Replay Fit

Fit weights on replay corpus. Evaluate calibration and tournament impact.

### Step 7: Search A/B

Use it as MCTS cutoff value:

- simple scorer
- advanced static + fleet
- advanced full
- advanced plus win-value blend

Primary metric: tournament win rate/Elo under fixed runtime.

Secondary metric: decisions per second.

## 13. Failure Modes

Likely traps:

- double-counting production in both current and projected terms
- overvaluing temporary captures
- overfitting to one opponent style
- overfitting to rule-agent replays
- making early-game values too extreme
- trusting no-op projections when real opponents obviously act
- slow evaluator making search weaker despite better values
- 4p coalition effects making pairwise scores misleading
- map-cluster modifiers hiding bugs

Mitigations:

- keep feature groups separable
- log top reasons
- fit with regularization
- use phase-specific calibration
- benchmark runtime from the start
- compare to deeper rollouts on sampled states
- keep a simple fallback profile

## 14. Recommended First Design Target

The first serious version should not include every idea. It should include:

1. static material/production/control
2. event-queue active fleet resolver
3. no-op fast-forward curve at `[3, 8, 21, 55]`
4. defense/vulnerability terms
5. best Producer-style attack/defense/expansion probes
6. logistic calibration to `[0, 1]`
7. full breakdown logging

That should already be much stronger than the current `score_state` while staying explainable.

## 15. Mental Model

A winning position is not just more ships or more production. It is:

- production that survives
- ships that arrive with purpose
- fleets that force responses
- defenses that are cheap
- attacks that are hard to recapture
- waiting that improves the state
- map geometry that makes plans cheaper for us than for them

The evaluator should therefore score not only "what exists", but "what is already happening", "what can be forced next", and "how expensive it is for everyone else to stop it."
