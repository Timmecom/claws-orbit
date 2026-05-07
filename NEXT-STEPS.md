# 1. First-iteration 2p agent plan

This is the agent I would build first. It is not weak. It is a strong, testable 2p baseline.

## Core idea

> Play high-tempo expansion, but every launch must be physics-valid and opportunity-priced. Attack enemy only when the swing beats expansion or when enemy overextends.

---

## Per-turn high-level pseudocode

```python
def agent(obs):
    view = parse_observation(obs)
    world = WorldModel(view)
    actions = []

    update_episode_cache_if_needed(world)

    incoming = build_incoming_calendar(world)
    planet_state = project_owned_planet_safety(world, incoming)

    # 1. Emergency handling
    actions += emergency_evacuate_comets(world)
    actions += urgent_defense_moves(world, planet_state)

    # 2. Compute spendable ships
    surplus = compute_surplus_for_all_my_planets(world, incoming)

    # 3. Generate candidate moves
    candidates = []
    candidates += generate_neutral_expansion_candidates(world, surplus)
    candidates += generate_enemy_punish_candidates(world, surplus)
    candidates += generate_reinforcement_candidates(world, surplus)
    candidates += generate_staging_candidates(world, surplus)
    candidates += generate_comet_candidates(world, surplus)

    # 4. Score candidates
    scored = []
    for c in candidates:
        plan = evaluate_candidate(world, c)
        if plan.ok and plan.value > threshold:
            scored.append(plan)

    # 5. Select non-conflicting actions greedily
    scored.sort(key=lambda p: p.value_per_ship_time, reverse=True)
    for plan in scored:
        if source_still_has_surplus(plan.source, plan.ships):
            if does_not_break_locked_defense(plan):
                actions.append([plan.source_id, plan.angle, plan.ships])
                reserve_spent(plan)

    # 6. Endgame/comet cleanup overrides
    actions += final_turn_ship_safety_moves(world)
    actions = sanitize(actions)

    return actions
```

---

# 3. Candidate move types for first iteration

## A. Neutral expansion

Main opening engine.

For each owned source and each neutral target:

```python
ships_plan = solve_capture_ships(source, target)
shot = shot_plan(source, target, ships_plan)

if shot.ok:
    value = production * (turns_remaining - eta)
            - ships_sent
            - travel_penalty
            - defense_opportunity_cost
            - contest_risk
```

Opening should prefer:

* high production,
* low ships,
* short ETA,
* safe source after launch,
* target that improves future launch network.

Do **not** bias heavily toward static planets. Bias toward **shot confidence**.

---

## B. Enemy punish

Trigger when enemy source or important planet is underdefended.

Candidate value:

```text
enemy_punish_value =
enemy_production_denial
+ captured_ship_swing
+ strategic_position_gain
+ opponent_frontier_collapse_chance
- ships_sent
- retaliation_risk
```

Use this especially when the opponent launches a large fleet and drains a planet.

---

## C. Reinforcement

For every endangered owned planet:

```python
if visible_enemy_incoming_can_flip(planet):
    find cheapest friendly source that can arrive before/at attack
```

But reinforcement should compete with counterattack:

```text
if defending costs 80 ships to save production-1,
but counterattack captures enemy production-5,
counterattack may be better.
```

First iteration can use a simple rule:

```text
defend high-value planets, abandon low-value frontier planets if defense is too expensive
```

---

## D. Staging / hammer setup

This should exist in iteration 1, even if simple.

Classify staging hubs:

```text
good staging planet =
    owned
    enough production or nearby support
    clean shot lines to enemy/central targets
    not too exposed
```

Move surplus from rear planets to staging hub if:

```text
staging_hub_future_hammer_value > direct_expansion_value
```

Then fire hammer if:

```text
hub.ships >= hammer_threshold
and target can be captured/flipped
and source not fatally exposed
```

First iteration hammer threshold can be crude:

```text
max(80, 0.55 * available_ships_cluster)
```

But it should exist.

---

## E. Comet handling

Iteration 1 comet rules:

### Capture comet if:

```text
comet_remaining_life >= eta_to_capture + min_use_window
and capture_cost is small
and future comet positions create valuable launch geometry
```

### Load comet if:

```text
we own comet
and comet has enough remaining life
and it will soon be closer/better aligned to target than current planets
```

### Evacuate comet if:

```text
remaining_life <= evacuation_threshold
```

Evacuation target priority:

1. safe owned planet,
2. valuable enemy/neutral target if attack lands,
3. any safe scoring-preserving trajectory if no good planet exists.

This one should be hard-coded.

---

# 4. Candidate scoring formula for first iteration

Use a unified score:

```text
score =
    production_gain
  + enemy_denial
  + ship_swing
  + position_value
  + tempo_bonus
  + comet_mobility_bonus
  - ships_sent
  - travel_time_penalty
  - source_exposure_penalty
  - failure_risk_penalty
  - overkill_penalty
```

For 2p, weights can be aggressive:

```text
production_gain: high
enemy_denial: high
source_exposure: medium
visibility: zero
third_party_risk: zero
```

For 4p later:

```text
source_exposure: higher
multi-neighbor exposure: high
leader-target exposure: medium/high
third-party opportunity: high
```

---

# 5. 2p opening plan

Opening should be ruthless.

## Opening policy

```python
if turn < opening_window:
    prioritize neutral expansion by ROI
    contest shared high-production neutrals
    punish enemy home/frontier if enemy over-sends
    avoid low-production far neutrals unless they unlock geometry
```

Opening target value:

```text
opening_roi =
    production / (ships_needed + eta_penalty)
  + strategic_network_bonus
  - contest_risk
  - source_drain_risk
```

Important: do not send half blindly. Send exact needed + margin, unless speed boosting improves timing.

---

# 6. Defense plan for iteration 1

Do not try to classify every attack manually yet. Classify by **threat effect**.

For every owned planet:

```python
timeline = simulate_planet_timeline(planet, incoming_events, horizon=60)

if planet_lost:
    defense_need = ships_required_to_prevent_loss
    planet_importance = production_value + staging_value + strategic_value

    if planet_importance / defense_need > threshold:
        defend
    else:
        abandon_or_counterattack
```

Then label threats for analysis/debugging:

```text
hammer: large fleet, high speed, short ETA
snipe: target is high-value and weakly defended
centerline: path near sun
flow/counter-flow: relative to orbital direction
comet-drop: source is comet
```

But the decision should be based on simulation result, not labels.

---

# 7. What is left out of iteration 1

This is important. We are not throwing anything away; we are deferring some things deliberately.

## Left out / simplified for now

### 1. Full 4p diplomacy/visibility model

We will not fully solve “do not become everyone’s target” yet. First version can play 4p with 2p logic plus slightly higher reserve, but it will not be elite in 4p.

### 2. Advanced third-party timing

We will include basic third-party scoring only if visible fleets are already heading to a planet. We will not yet predict multi-agent war chains deeply.

### 3. Deep enemy intent modeling

We will detect visible overextension, but not yet infer hidden planned attacks before fleets launch except with crude reach estimates.

### 4. Full hammer network optimization

Iteration 1 should support staging and hammer attacks, but not solve multi-step logistics optimally.

### 5. Multi-turn comet campaigns

We will include comet capture/load/evacuate and obvious attack geometry, but not full “comet as campaign backbone” planning yet.

### 6. Sacrificial bait

Frontier bait is interesting, but dangerous. Defer until the simulator is trusted.

### 7. Endgame exact search

We will implement basic endgame value shift, but not exhaustive final-turn tactical search.

### 8. Opponent-specific adaptation

No learned opponent profiles yet.

### 9. C++/Rust acceleration

Plan for it, but first make the Python physics correct. Faster wrong physics is useless.

### 10. Full route precomputation including comets

Regular planet routes can be cached. Comets only become available after spawn, so comet-related route cache is dynamic.
