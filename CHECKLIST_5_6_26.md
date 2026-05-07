# bleed_001 Implementation Checklist

Status markers: `[ ]` not started | `[~]` in progress | `[x]` complete | `[!]` blocked/fallback

## 0. Lib audit & fixes
- [x] Verify WorldModel consolidation is complete (no split-brain) — GameCache inherits WorldModel, single object everywhere
- [x] Verify `incoming_fleets_by_planet` works with WorldModel — uses view attrs, compatible
- [x] Ensure `plan_capture` fixed-point iteration is sound — 3 iterations + candidate ship counts
- [x] Add `compute_surplus` helper — built into agent directly (Surplus class)

## 1. Agent skeleton (bleed_001.py)
- [x] Path setup + imports
- [x] `agent(obs)` entry point with parse + WorldModel
- [x] Episode cache wiring — signature-based episode detection
- [x] Incoming calendar computation — `incoming_fleets_by_planet` call
- [x] Sanitize output — dedup, bounds, ship cap

## 2. Emergency handling
- [x] Comet evacuation (remaining_life <= threshold)
- [x] Urgent defense moves for planets under imminent attack

## 3. Surplus computation
- [x] `compute_surplus` per owned planet (locked/elastic/free)
- [x] Visible-incoming-based required defense via net_threat
- [x] Strategic margin for frontier planets — enemy proximity check

## 4. Candidate generation
- [x] A: Neutral expansion candidates — ROI + opening bonus
- [x] B: Enemy punish candidates — denial + swing + overextension bonus
- [x] C: Reinforcement candidates — value/cost threshold gating
- [x] D: Staging/hammer candidates — hub detection + hammer launch
- [x] E: Comet capture/load candidates — life window gating

## 5. Candidate scoring
- [x] Unified scoring formula (production_gain + denial + ship_swing + position - costs)
- [x] value_per_ship_time ranking

## 6. Greedy selection
- [x] Sort by value_per_ship_time
- [x] Source surplus reservation — tracks spent per source
- [x] Defense lock check — respects locked ships

## 7. Endgame & cleanup
- [x] Final-turn ship safety moves — comet evac in last 30 turns
- [x] Action sanitization (dedup, bounds, valid ships)

## 8. Testing
- [x] Agent loads and runs without crash on 2p match — confirmed
- [x] Beat v2_value baseline in head-to-head (>55% win rate) — 9/10 (90%), seed 100
- [x] No overage timeout issues — 298s→22s after caching fixes

## 9. Performance optimization
- [x] `context_from` WorldModel caching by (player, turn) — 16k→304 constructions
- [x] `_precompute_future_positions` direct computation — 165M→248k predict_position calls
- [x] `predict_position` static planet fast path — set-based _static_pids check
- [x] `_move_planets_once` inlined attribute lookups — eliminated 354M is_comet/is_orbiting calls
- [x] `incoming_fleets_by_planet` accepts WorldModel context — no per-fleet WorldModel
- [x] Physics parity verified — same seed=42 produces identical results

## Progress notes
- 298s → 22s per game (13.4x speedup) via WorldModel caching, physics parity verified
- 22s → ~13s per game (1.7x) via future_pos array lookups in _simulate_from_point, game outcome parity verified
- 90% win rate vs v2_value (9/10 games, seed 100)
