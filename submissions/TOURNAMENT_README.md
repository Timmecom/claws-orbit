# Producer king-of-the-hill tournament submission

A rule-based-only submission (no NN, no RL, no learned policy) that picks which
producer variant to play **per board** by deterministic full-game look-ahead.

## Idea

The `producer` agent has seven variants (`src/rule_agents/mod.rs`):
`producer`, `producer_blitz`, `producer_longview`, `producer_swarm`,
`producer_fortress`, `producer_conservative`, `producer_wide`. One is best on
average, but on any given board a different variant can be stronger.

So we run a **king-of-the-hill tournament at run time**:

1. **Offline** (`rank_producers.py`) — round-robin the seven variants to get a
   prior strength ranking, strongest → weakest. This is baked into the bundle.
2. **Champion** starts as the top-ranked variant.
3. At an early step we place the champion on **our** seat and the next
   **challenger** (next from the ranking, penguin last) on the opponent seat,
   then simulate the whole game to the end deterministically
   (`orbit_wars_rs.VectorizedOrbitWarsV3.play_rule_match`). The winner's policy
   becomes the champion, and we play the champion's real move for this step.
4. Once every challenger has been tried, the champion is **locked** and plays
   the rest of the game — "the best rule agent plays on from there."

The contest reads the **live** board each step, so the choice adapts to how the
real match is actually unfolding.

## Two scheduling modes (the two flags)

* `--mode incremental` — exactly **one** look-ahead contest per early step
  (steps `0..K-1`). Cheap per turn, so each turn stays inside the ~1s free
  budget; the champion is locked once challengers run out.
* `--mode single_step` — run the **whole** tournament on the first turn, then
  play the locked champion every step. Heavier on turn 0 (it spends the free
  second up front and may dip into overage), but commits the strongest mover
  immediately.

`--mode both` (default) emits both tarballs.

## Build & package

Kaggle runs Linux / CPython 3.11 / x86_64, so build a matching manylinux wheel
and bundle it:

```bash
# 1. native engine wheel (includes the play_rule_match look-ahead primitive)
maturin build --release --interpreter python3.11      # -> target/wheels/*.whl

# 2. offline producer ranking  -> submissions/producer_ranking.json
python submissions/rank_producers.py --games 10 --players 2

# 3. package both submissions
python submissions/packager_tournament.py             # --mode both (default)
#   -> submissions/producer_tournament_incremental.tar.gz
#   -> submissions/producer_tournament_single_step.tar.gz
```

## Verify locally

```bash
python tools/test_tournament_submission.py \
    submissions/producer_tournament_incremental.tar.gz --opponent producer
```

Plays a full game against a baseline rule agent through the pure-Python
`orbit_wars.interpreter` and prints the winner plus the champion's evolution.

## Files

| File | Role |
|---|---|
| `rank_producers.py` | Offline round-robin ranking of the 7 variants. |
| `producer_ranking.json` | The baked-in ranking (challenger order). |
| `_main_template_tournament.py` | Kaggle `main.py` template (the controller). |
| `packager_tournament.py` | Bundles `orbit_wars_rs` + `main.py` + ranking. |
| `tools/test_tournament_submission.py` | Full-game integration smoke test. |

The look-ahead primitive itself is `VectorizedOrbitWarsV3.play_rule_match` in
`src/lib.rs`: it clones the current env, plays a named rule agent per seat to
the end without mutating stored state, and returns the unique winner seat
(by alive → ships → planets), or `-1` on a tie.
