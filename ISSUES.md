# 1. Critical review of your helper library

The direction is good. The current lib already has the right modules: observation parsing, geometry, physics, threat, targeting, and cache. The code is clearly trying to simulate the engine ordering: launch, production, fleet movement, collision, bounds/sun, planet sweep, comet movement/sweep. 

But I would not trust it yet as the backbone of a serious agent. The main issue is not style. It is **abstraction mismatch and repeated expensive simulation**.

## Major issue A: `GameCache` and `PhysicsContext` are split-brain

You have `GameCache`, which caches orbiting status, orbital radius, current angle, initial angle, etc. 

Then you also have `PhysicsContext`, which separately stores angular velocity, initial planets, comet ids, comet paths, and prediction methods. 

But the physics functions mostly call `context_from()`, which only recognizes `PhysicsContext`. If a `GameCache` is passed, it is not actually used as a cache; it gets wrapped as if it were a view-like object. That can silently lose comet data and initial-planet data.

This is a serious design flaw.

### Fix

Collapse them into one object:

```text
WorldModel / PhysicsCache
```

It should contain:

```text
turn
player
planets_by_id
initial_by_id
regular_planet_ids
comet_ids
comet_groups
owner_by_id
ships_by_id
production_by_id

is_orbiting[id]
radius[id]
orbit_radius[id]
initial_angle[id]
current_angle[id]
current_position[id]

future_pos[id][dt] for dt = 0..H
comet_remaining_life[id]
speed_cache[ships]
shot_cache
route_cache
incoming_cache
```

There should be only one object passed to all physics, targeting, and threat functions.

---

## Major issue B: `plan_send` is computationally too expensive

Current `plan_send` does this:

1. loop over every future turn up to horizon,
2. compute angle to target future position,
3. for each unique angle, run `simulate_route`,
4. each simulation loops over future turns and planets. 

That is roughly:

```text
O(candidate_turns × simulation_turns × planets)
```

For one source-target-ship query, that can be huge. If many sources and targets call it, it explodes.

This is the biggest performance problem.

### Fix

Do **not** try every future turn.

Use a small candidate set.

For a given source, target, and ship count:

```text
speed = fleet_speed(ships)
estimate t0 by fixed-point:
    t = distance(source_pos, target_pos_now) / speed
    repeat 3-5 times:
        target_future = pos(target, round(t))
        t = distance(launch_point, target_future) / speed
```

Then test only:

```text
round(t0) + offsets
```

Example offsets:

```text
[-6, -4, -2, -1, 0, 1, 2, 4, 6]
```

For high-value targets, widen the window.

So instead of 160 candidate angles, test maybe 9–15.

That gets you most of the strength at a fraction of the cost.

---

## Major issue C: `target_value` underestimates X/speed coupling

Current targeting guesses ships as:

```text
ships_guess = max(10, target.ships + 1)
```

Then it computes a plan, gets ETA, then computes ships needed. 

But after computing the needed ships, it does **not re-plan using that ship count**. That violates the key rule we identified:

> X matters twice, actually thrice.

If the needed ship count is 80 instead of 10, speed and arrival timing may change dramatically. That can change whether the shot is possible, what obstacle it hits, and whether enemy production/reinforcement changes.

### Fix

Use fixed-point ship planning:

```text
ships = initial_capture_need
repeat 3 times:
    plan = shot_plan(source, target, ships)
    if not plan.ok: try larger speed buckets or reject
    ships_needed = capture_need(target, plan.eta, incoming_events)
    if ships_needed == ships: break
    ships = ships_needed + margin
```

Then also test **boosted ship counts**:

```text
needed
ceil(needed * 1.15)
ceil(needed * 1.35)
ceil(needed * 1.75)
all_available_if_hammer_candidate
```

Because sometimes a larger shot is better due to speed and obstacle timing.

---

## Major issue D: target value should subtract arrival time

Current value uses:

```text
production_value = target.production * remaining_turns
```

But if the fleet arrives in 35 turns, we do not get production during those 35 turns.

It should be:

```text
production_value = target.production * max(0, remaining_turns - eta)
```

For enemy planets, add denial value. For neutral planets, no denial. For comets, use remaining comet lifetime, not a hard cap of 100. Current code uses `min(remaining_turns, 100)` for comets, but comet life is actually tied to path length and current `path_index`. 

### Fix

Separate target types:

```text
neutral_value = production * active_turns - capture_cost
enemy_value = production_swing + ship_swing + positional_swing - attack_cost
comet_value = mobility_value + evacuation_value + attack_angle_value - capture/load/collapse_risk
```

Do not score comets mainly by production.

---

## Major issue E: `net_threat` is okay-ish for 2p, wrong for 4p pileups

The current `net_threat` adds friendly incoming to garrison first, then resolves attackers. 

In pure 2p, this often algebraically works out.

In 4p, it can be wrong because the engine resolves **all incoming fleets against each other first**, by owner, before survivors interact with the planet. The engine groups arriving fleets by player, compares top and second, then applies survivors. 

Example:

```text
Our friendly fleet: 100
Enemy A: 90
Enemy B: 80
```

Engine: our 100 beats 90 by 10, so only +10 reaches planet.

Current model may effectively treat it as +100 defense and then enemy A/B fight separately. That overstates safety.

### Fix

Create a shared exact combat resolver:

```text
resolve_arrivals(planet_owner, planet_ships, incoming_by_owner)
```

Use it everywhere:

* threat,
* target capture evaluation,
* reinforcement evaluation,
* third-party planning,
* future rollout.

This function must match the interpreter.

---

## Major issue F: diagnostics/path allocation should be off by default

`simulate_route` stores path diagnostics. That is useful for debugging, but expensive if used inside evaluation loops. 

### Fix

Add:

```text
debug=False
```

Only store paths when debugging a selected plan, not for every candidate.

---

## Major issue G: source angle should use launch point, not planet center

`plan_send` computes candidate angles from `source.x, source.y` to target future position, but actual fleet starts at:

```text
source + direction * (source.radius + 0.1)
```

The difference is small, but for close targets/comets, it can matter.

### Fix

Candidate angle generation should be based on the launch point, or at least refined once after launch point is known.

---

## Major issue H: turn inference is fragile

The fallback turn counter resets when we own exactly one planet with 10 ships. 

That is probably okay in many cases, but it is not robust. It may misbehave across local multi-episode testing, multiple agents in one process, or rare midgame states.

### Fix

Use a stronger episode signature:

```text
episode_signature = hash(sorted(initial_planets positions/radii/production))
```

If signature changes, reset. Otherwise increment. Prefer explicit `step` if available.

---

# 2. Correct/improve plan for the helper library

This is the plan I would follow before adding more strategy.

## Step 1 — build one `WorldModel`

Replace `GameCache` + `PhysicsContext` with one object.

High-level shape:

```python
class WorldModel:
    def __init__(self, view):
        self.view = view
        self.turn = view.turn
        self.player = view.player
        self.planets = view.planets
        self.planets_by_id = {p.id: p for p in view.planets}
        self.initial_by_id = {p.id: p for p in view.initial_planets}

        self.comet_ids = set(view.comet_ids)
        self.comets = view.comets

        self.owner = {p.id: p.owner for p in view.planets}
        self.ships = {p.id: p.ships for p in view.planets}
        self.prod = {p.id: p.production for p in view.planets}
        self.radius = {p.id: p.radius for p in view.planets}

        self.motion = precompute_motion_params()
        self.future_pos = precompute_future_positions(H)
        self.speed_cache = {}
        self.shot_cache = {}
        self.incoming_cache = None
```

This object is rebuilt every turn, but it can use persistent episode-level caches.

---

## Step 2 — create an episode cache

On turn 0, spend extra time.

```python
class EpisodeCache:
    initial_signature
    regular_planet_ids
    symmetry_groups
    is_orbiting
    orbit_radius
    initial_angle
    static_position
    future_regular_pos[pid][absolute_turn]
    pair_static_distance
    production_rank
    planet_type_tags
```

Precompute regular planet positions for all 500 turns. That is cheap:

```text
planets <= about 40
turns = 500
positions = 20k coordinate pairs
```

That is nothing. It removes repeated `sin/cos` from inner loops.

Comets cannot be precomputed before they appear because seed is hidden, but once a comet appears, its future path is directly observed.

---

## Step 3 — replace `plan_send` with `shot_plan`

New signature:

```python
shot_plan(world, source_id, target_id, ships, horizon, mode)
```

Returns:

```python
ShotPlan(
    ok,
    angle,
    eta,
    first_hit_id,
    first_hit_kind,
    impact_point,
    target_pos_at_hit,
    speed,
    reason
)
```

Algorithm:

```python
def shot_plan(world, source, target, ships):
    key = (world.turn, source.id, target.id, ship_bucket(ships), world.comet_version)
    if key in world.shot_cache:
        return world.shot_cache[key]

    speed = world.speed(ships)
    launch = launch_point(source, rough_angle_to_target)

    candidate_times = estimate_candidate_times(world, source, target, speed)

    best_blocked = None
    for t in candidate_times:
        target_pos = world.position(target.id, dt=t)
        angle = atan2(target_pos.y - launch.y, target_pos.x - launch.x)
        plan = simulate_first_hit(world, launch, angle, speed, horizon=t+margin)
        if plan.hits(target):
            cache and return plan
        update best_blocked

    cache and return failure
```

Candidate time generation:

```python
def estimate_candidate_times(world, source, target, speed):
    t = distance(source.now, target.now) / speed
    for _ in range(4):
        pos = world.position(target.id, round(t))
        t = distance(launch_point_est, pos) / speed

    return unique_clamped([
        round(t) + d for d in [-6,-4,-2,-1,0,1,2,4,6]
    ])
```

For high-value moving targets, widen offsets.

For comets, clamp by remaining life.

---

## Step 4 — implement exact combat simulation once

```python
def resolve_planet_event(owner, garrison, production, incoming_by_owner):
    # production should be applied before arrivals if simulating a full turn
    # incoming_by_owner contains only fleets arriving that turn

    if not incoming_by_owner:
        return owner, garrison

    sorted_players = sorted(incoming_by_owner.items(), key=lambda x: -x[1])
    top_owner, top_ships = sorted_players[0]
    second = sorted_players[1][1] if len(sorted_players) > 1 else 0

    if top_ships == second:
        return owner, garrison

    survivor = top_ships - second

    if top_owner == owner:
        return owner, garrison + survivor

    garrison -= survivor
    if garrison < 0:
        return top_owner, -garrison
    return owner, garrison
```

Use this everywhere.

---

## Step 5 — build incoming event calendar

Each turn:

```python
incoming = defaultdict(list)

for fleet in view.fleets:
    plan = simulate_existing_fleet(world, fleet)
    if plan.hits_planet:
        incoming[plan.hit_id].append((plan.eta, fleet.owner, fleet.ships))
```

Then convert into:

```python
incoming_by_planet_turn[planet_id][eta][owner] += ships
```

Cache it once per turn.

---

## Step 6 — replace fixed reserve with soft surplus

For each owned planet:

```python
def compute_surplus(world, planet):
    required = required_defense(world, planet)
    elastic = strategic_margin(world, planet)
    free = planet.ships - required - elastic

    return LockedElasticFree(
        locked=max(0, required),
        elastic=max(0, elastic),
        free=max(0, free)
    )
```

Required defense uses visible incoming and likely enemy launch threats.

For first iteration, visible incoming is enough. Then add potential enemy launch threats.