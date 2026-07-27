# Ender Writeup Review Against Claws Orbit

Scope: this review compares the pasted "How I made Ender" writeup against the actual contents of this repository. I treated Ender as the top-finisher reference solution and this repo as the Claws Orbit solution lineage centered on V3/V3.1 Rust-backed PPO, BC warm starts, state curriculum, and packaged submissions.

Main evidence read locally:

- `C:\Users\Emmanuel Oluyoyin\.codex\attachments\b31b1965-8b36-4ed8-af23-35994e28d8f1\pasted-text-1.txt`
- `README.md`
- `TUNING.md`
- `python_version/orbit_env_v3.py`
- `python_version/train_v3_4_bc.py`
- `python_version/train_v3_4_bc_4p.py`
- `python_version/train_v3_4_bc_a100.py`
- `python_version/train_bc_v31.py`
- `python_version/offline/README.md`
- `python_version/offline/extract_transitions.py`
- `src/env_v3.rs`
- `src/lib.rs`
- `src/rule_agents/search_producer.rs`
- `checkpoints_for_training/*.meta.json`
- `experiments/run_v3_4_bc_a100/checkpoints/*.meta.json`
- `review/flg_solution_review.md` and `review/flg_solution_review.html` for format/style only.

## Executive Summary

Ender and this repo converged on the same broad theory of Orbit Wars:

- use a native simulator, not pure Python;
- make the policy planet/entity-centric;
- canonicalize seats/player perspective;
- train with PPO/GAE;
- use self-play or checkpoint opponents;
- feed the network engineered timing, ownership, fleet, ETA, and capture-cost information;
- rely on some kind of search, rollout, or planning for selection, evaluation, or packaged strength.

The biggest strategic difference is where each system put its complexity.

Ender put more of the final strength into a clean end-to-end learned agent: pure self-play, separate 2p and 4p policies, a transformer over one CLS token plus planets, a sequential micro-step action process, future/incoming bins, and value-guided test-time search.

This repo put more strength into scaffolding around the policy: replay/BC warm starts, Rust/PyO3 V3.1 environment, broad opponent pools, rule-agent teachers, state-start curriculum, horizon-truncated opener training, rich handcrafted observation blocks, target masks, heuristic/search producers, and packaging parity tests.

That makes this repo more practical and more heavily engineered, but less clean. Ender is closer to "one RL system learned the game." This repo is closer to "a learned policy trained inside a large engineered ecosystem."

## Most Important Similarities

1. Both used PPO and GAE as the core RL optimizer.
   - Ender: PPO with GAE, each micro-step treated as a trajectory step.
   - This repo: local `sb4` PPO with `gae_lambda=0.95`, clipped PPO, value clipping, normalized advantages, entropy schedules, and target KL.

2. Both used self-play or checkpoint leagues.
   - Ender: self-play plus leagues of prior checkpoints and a few strong experiment checkpoints.
   - This repo: `self_pool` opponents containing latest checkpoints, promoted checkpoints, recent checkpoints, V2 bridges, BC checkpoints, and Rust rule opponents.

3. Both used a transformer policy over planet/entity-like tokens.
   - Ender: one CLS token plus one token per planet.
   - This repo: CLS/global token plus mine planet tokens, enemy planet tokens, player tokens, quadrant tokens, board-spec tokens, and expansion-candidate tokens.

4. Both normalized perspective.
   - Ender: seats other than p0 are transformed into a p0 perspective, including labels, positions, and velocities.
   - This repo: seat-canonical ordering and transforms for 2p and 4p, plus owner/player relation embeddings.

5. Both made future timing explicit.
   - Ender: 24-bin incoming-fleet features and 24-bin projected future owner/garrison features.
   - This repo: nearest-own ETA, nearest-enemy ETA, future capture cost, vulnerability, inbound friendly/enemy features, expansion candidates, route ETA, sun crossing, target masks, heuristic terminal values, and rollout/search leaf evaluators.

6. Both moved expensive game mechanics into native code.
   - Ender: JAX port for training throughput and a special CPU launch-geometry harness.
   - This repo: Rust/PyO3 vectorized env, Rust feature caches, Rust target/action compilation, Rust rule agents, and packaged native parity tests.

7. Both learned that tiny partial sends are dangerous.
   - Ender: replaced standard entropy with prior KL partly because agents over-used small fleets.
   - This repo: V3.1 final action space compiles launch decisions into bucket 4 source-pct sends, i.e. full-send semantics; `search_producer` explicitly avoids half-commit candidates because sub-capture fleets are absorbed and slower.

8. Both cared about 4p as a special pain point.
   - Ender: trained a separate 4p model and reserved half of 4p training envs for short early-game rollouts.
   - This repo: has a 4p-focused training script, 4p BC checkpoints, 4p event rewards, 4p search/rule agents, and mixed 2p/4p A100 training.

9. Both used selection/evaluation tooling rather than trusting raw training loss.
   - Ender: checkpoint ELOs and league win/loss estimates.
   - This repo: ranked tournaments, producer rankings, matchup tooling, metadata checkpoints, promoted-model pools, and many submission variants.

## Detailed Differences With Pros And Cons

### 1. Pure Self-Play RL vs Replay/BC Warm Start Plus PPO

Ender explicitly says it never used daily episode datasets and never trained against public agents. It trained from self-play and leagues of its own checkpoints.

This repo did not follow that constraint. The local offline pipeline says it turns Kaggle replay JSON into V3.1/V3.2 training data, extracts `(obs, action-label, mask)` shards, and feeds `train_bc_v31.py`. The BC trainer clones V3.1 launch/target labels and can filter winners-only, max step, and player count. Sidecar metadata includes files such as `bc_v31_isaiah10_winners.pt.meta.json`, `bc_v31_full.pt.meta.json`, and `bc_v31_4p_winners_newboard.pt.meta.json`.

Pros of this repo's approach:

- Faster competence. A BC checkpoint starts with non-random launching, targeting, and tempo.
- Better use of available human/leader signal if the replay corpus contains strong play.
- Easier to warm-start the transformer and critic before expensive PPO.
- Useful for training specialized win-value heads and terminal evaluators from the same replay shards.
- Practical under hackathon pressure because it avoids spending huge compute just to discover basics.

Cons:

- It violates Ender's clean "pure self-play" recipe.
- Demonstration bias can be inherited: bad timing, overfitted openings, public-LB habits, or replay-specific styles can persist into PPO.
- It makes attribution harder. If a checkpoint improves, it is harder to know whether the cause was BC, PPO, state curriculum, shaping, horizon cutoffs, rule opponents, or opponent-pool selection.
- It may reduce strategic diversity compared with a policy that discovers its own equilibria from scratch.
- If the replay data includes public agents or daily episodes, the policy can over-specialize to public meta patterns that do not transfer.

### 2. Separate 2p and 4p Models vs Mixed 2p/4p Lineage

Ender trained separate models for 2-player and 4-player game modes.

This repo has 4p-specific lanes, but the A100/final lane also trains `num_players="both"` with `p_2p=0.95`, meaning 95 percent 2p exposure and 5 percent 4p exposure in that phase. `TUNING.md` also records separate 4p runs and later mixed/final 2p continuation from A100 checkpoints.

Pros of this repo's approach:

- One lineage can share mechanics: targeting, fleet timing, neutral expansion, and geometry all transfer between 2p and 4p.
- Mixed training is operationally simpler if one packaged policy is expected to infer both player counts.
- Light 4p exposure can keep a mostly-2p model from completely forgetting 4p.
- It can reuse the same Rust env, checkpoint pool, and observation contract.

Cons:

- Ender's separation avoids mode conflict. A 2p duel and a 4p free-for-all reward different risk profiles.
- `p_2p=0.95` strongly biases the model toward 2p. That may undertrain 4p despite token support.
- Mixed metrics can hide regressions in one mode.
- Separate Ender models allow different search settings, entropy schedules, rollout lengths, and action calibrations per mode.
- A shared model may spend capacity modelling mode differences instead of mastering each mode.

### 3. Micro-Step RL vs One Environment Step Per Turn

Ender's central action idea is micro-steps. Inside a game turn it repeatedly decides whether to launch or halt. If it launches, it samples origin/fraction, then target/abort, then adds that new fleet to the observation as if already in play. Each micro-step is one PPO trajectory step.

This repo's V3/V3.1 policy emits a per-source action grid for the whole environment step. V3.1 has `[launch, target]` per source slot; the wrapper converts it into V3 format and then Rust compiles it into low-level `(from_planet_id, angle, ships)` actions. There is no inner learned halt/abort loop and no re-observation after each virtual fleet within the same turn.

Pros of this repo's approach:

- Simpler rollout accounting: one environment step maps to one PPO step.
- Faster and easier batching: the policy emits one tensor per board state.
- Easier action masks: V3.1 target masks can invalidate impossible source-target pairs directly.
- Lower sequential inference latency than repeatedly calling the policy up to 16 times per turn.
- More natural fit for SB3/SB4-style PPO and vectorized envs.

Cons:

- It loses Ender's iterative refinement. Ender can make a launch, observe the hypothetical fleet, then decide whether another launch is still good.
- Credit assignment is coarser. If several per-source launches happen together, PPO sees the whole action grid as one decision.
- It is harder to express "launch once, then stop if the new fleet changes the tactical picture."
- It cannot use Ender's abort mechanism to block one origin/fraction while continuing the turn.
- It may over-launch or under-coordinate because all sources decide simultaneously from the pre-launch state.

### 4. Ender's Halt/Abort Mechanics vs Repo's Source Masks and Invalid Counts

Ender has explicit halt and abort decisions. Abort is target-stage specific: after choosing origin/fraction, the model can decline all candidate targets, and that origin/fraction is blocked for the rest of the turn.

This repo has no learned abort. It has per-source launch/no-op logits, target masks, and Rust invalid-action handling. If a source cannot launch, logits are masked. If a compiled action is invalid, the Rust compiler increments invalid counts and the reward assembler penalizes invalid actions slightly.

Pros of this repo's approach:

- Cleaner implementation in a parallel action grid.
- Target masks prevent many illegal choices before sampling.
- Invalid-count penalties provide a small learning signal without complicating the action tree.
- No need to track per-turn blocked fractions.

Cons:

- No direct "I considered this source/fraction and reject it" representation.
- Invalid penalties are a weaker teaching signal than Ender's abort branch when the policy needs to learn "not enough ships yet."
- A source can only hold or launch once; it cannot try multiple candidate fractions and reject them sequentially.
- It loses some expressive control over exploration: Ender can keep searching the action tree after an abort, while this repo's sampled action is already a full grid.

### 5. Expressive Multi-Launch Same-Origin Turns vs One Learned Launch Per Source

Ender allows multiple launches from the same origin in one turn and says the final agent used that ability effectively. It only caps total launches at 16 and restricts fractions to five choices.

This repo's learned V3/V3.1 action surface is one row per source slot. Rust compilation iterates `src_slot` once, resolves one target, and writes one output launch for that source. There is no learned repeated launch from the same source in the same policy step. Rule agents can produce multiple moves in low-level buffers, and comet evacuations can append actions, but the neural V3.1 policy itself is per-source.

Pros of this repo's approach:

- Simpler action tensor and lower sampling cost.
- Avoids pathological repeated-drain behavior from the same planet.
- Easier source-level masking and parity testing.
- Full-send semantics often make repeated same-source splitting less necessary.

Cons:

- Ender found same-origin multiple launches useful; this repo gives that up for the learned policy.
- It cannot split one large garrison between two simultaneous targets.
- It cannot launch a capture and a reinforcement from the same source on the same turn.
- It may rely on future turns for coordination that Ender can execute immediately.

### 6. Ship Fractions: Ender's Five Fractions vs Repo's V3 Buckets and V3.1 Full Send

Ender uses five send fractions: 0.2, 0.4, 0.6, 0.8, and 1.0.

This repo has two action eras:

- V3 supports three launch modes and five ship buckets. Source-percent buckets are `[0.10, 0.25, 0.50, 0.75, 1.00]`. Target-cost buckets are `[0.33, 0.60, exact cost, 1.50, 2.00]`.
- V3.1, which the A100 metadata marks as `space_version: v3.1`, removes the ship-bucket dimension from the policy. `v3_1_actions_to_v3` maps launch to mode 2 and bucket 4, which is full source-percent send.

Pros of this repo's final V3.1 approach:

- It directly avoids the "many small fleets" failure Ender also saw.
- Smaller action space is easier to train and sample.
- Full sends are often strategically strong in Orbit Wars because fleet speed increases with size and under-sized attacks get absorbed.
- It removes a noisy fraction head from PPO.

Cons:

- Ender kept more expressiveness while controlling exploration with prior KL.
- This repo cannot learn partial reinforcement, exact-cost capture, or reserve-aware fractional sends in the final V3.1 policy.
- Full sends can overcommit and expose valuable sources.
- Handcrafted rule agents can reason about safe drain and exact costs, but the final learned V3.1 action no longer exposes that choice directly.

### 7. Factorized Target Candidate Cost vs Per-Source Dot-Product Target Head

Ender factorizes action selection to avoid scoring all `origin * target * fraction` candidates. It samples launch/halt, then origin/fraction, then computes reachable targets and ETAs only for that chosen origin/fraction. The target MLP scores a small candidate set and includes target hidden state, fleet size, ETA, fleet-greater-than-garrison, and future projections for origin and target.

This repo's V3.1 action head scores targets for every source through a source-target dot product over token embeddings. The code has optional flags for source-conditioned target representations and relation-specific keys, but checkpoint metadata for key BC files shows `use_source_conditioned_targets: false` and `use_relation_target_keys: false`. Target legality and reachability are pushed into Rust target masks and observation features.

Pros of this repo's approach:

- Very efficient on GPU: target logits are matrix multiplies over token embeddings.
- Easy to batch for all sources at once.
- Target masks can remove impossible source-target pairs.
- The architecture is simple and stable inside standard PyTorch.

Cons:

- Ender's target scorer directly sees fleet size, ETA, and future outcome features for the concrete candidate; this repo's final head mostly sees whatever the transformer embedded.
- With source-conditioned target features disabled in metadata, the final BC/A100 lineage likely had a less explicit source-target scoring path than Ender.
- Route-specific details such as exact ETA and projected post-launch origin/target state are more indirect.
- It may underuse the rich Rust-computed tactical knowledge unless that knowledge is copied into per-token features in a way the transformer can recover.

### 8. One CLS Plus Planets vs Rich Multi-Token Observation

Ender's backbone is intentionally simple: one CLS token and one token per planet.

This repo's extractor is broader. It builds tokens for:

- one CLS/global token;
- mine planet tokens;
- enemy planet tokens;
- four player-summary tokens;
- four quadrant-summary tokens;
- one board-spec token;
- up to eight expansion-candidate tokens.

Pros of this repo's approach:

- Gives the transformer direct access to summarized macro state.
- Player and quadrant tokens are valuable in 4p, where per-opponent relations matter.
- Board-spec and expansion-candidate tokens encode useful priors about map class and early targets.
- The critic gets pooled mean/max planet summaries plus CLS features.

Cons:

- More engineered and less elegant than Ender's planet-only formulation.
- Summary tokens can bake in heuristic biases.
- Larger observation surface increases parity and packaging risk.
- It may duplicate information already recoverable from planet tokens, making ablation harder.
- Ender's simplicity may generalize better because less of the strategy is hidden in hand-built features.

### 9. 2D RoPE vs Explicit Position/Velocity Features

Ender encodes planet position using 2D RoPE.

This repo does not appear to implement RoPE in the V3/V3.1 transformer. It writes normalized x/y, velocity, rotation, centroid-relative position, sun-crossing indicators, quadrant id, and board-spec features into tokens, then uses a standard transformer encoder.

Pros of this repo's approach:

- Straightforward and easy to inspect.
- Explicit features can include game-specific geometry such as sun crossings, rotation state, and nearest-source relationships.
- No custom positional attention machinery required.

Cons:

- RoPE gives Ender a geometry-aware inductive bias inside attention itself.
- Explicit coordinates may be harder for a small transformer to compose into pairwise spatial relations.
- Standard attention has no built-in notion that nearby/relative positions should matter.
- This repo compensates with many handcrafted route and ETA features, increasing engineering load.

### 10. Incoming Fleet Representation: Ender's 24 Arrival Bins vs Repo's Aggregates and ETA Tables

Ender says planets do not care about origin; what matters is net effect after resolving inter-fleet combat. It encodes incoming fleets as 24 bins for the next 24 turns, positive friendly and negative enemy, with 4p survivor-owner one-hot bins.

This repo does not use the same 24-bin per-planet future-arrival representation. It tracks actual fleets in the Rust env and computes caches such as inbound friendly/enemy ships, fleet-to-planet ETA tables, hit power at 25/50 horizons, pressure between players, reinforcement power, and quadrant/player summaries.

Pros of this repo's approach:

- Keeps richer live state available in Rust.
- Can compute multiple tactical summaries: vulnerability, pressure, frontier, reinforcement, quadrant danger, and expansion ROI.
- Avoids committing to exactly 24 bins.
- Works naturally with heuristic evaluators and rule agents.

Cons:

- Ender's binned representation gives the neural net a clean temporal sequence of arrivals.
- This repo's aggregated features may hide timing collisions or arrival order.
- No explicit survivor-owner bin sequence means some multi-fleet combat details are compressed.
- The learned policy may not see "enemy arrives on turn 7, friendly on turn 8" as sharply as Ender's bins.

### 11. Future Owner/Garrison Bins vs Future Capture Cost and ETA Features

Ender's future features project garrisons and owners for 24 future turns assuming ceasefire. These features are included for planets and for the target MLP's origin/target evaluation. Ender says this fixed early/late attack timing.

This repo has future/capture engineering but not the same 24-bin projected owner/garrison sequence. It computes future capture cost, nearest-own ETA, nearest-enemy ETA, ETA advantage, vulnerability, source reserve, safe-send fraction, expansion ROI, and horizon terminal evaluators. It also has `ADVANCED_EVALUATION_PLAN.md` and advanced eval machinery for quiet projections and active-fleet resolution.

Pros of this repo's approach:

- Directly encodes decision-relevant scalars like capture cost and ETA advantage.
- Easier for a small policy to consume than 24 owner/garrison bins.
- Works well for expansion-candidate ranking and heuristic search.
- Can be tuned and inspected.

Cons:

- Ender's projected owner/garrison bins preserve more temporal structure.
- Scalar cost features can miss edge cases: recapture timing, exact reinforcement timing, or multi-arrival conflicts.
- The repo's future features are partly heuristic and may introduce evaluator bias.
- Ender's approach lets the value head respond immediately to detailed projected consequences of a launch.

### 12. Target MLP Candidate Features vs Repo Expansion Candidate Features

Ender's target MLP consumes target hidden state plus candidate-specific fleet size, ETA, capture boolean, and projected origin/target futures.

This repo places many candidate-specific features into expansion-candidate tokens: source slot, target slot, score, future cost, ETA, opponent ETA, ETA advantage, safe send fraction, source vulnerability after launch, quadrant, sun crossing, and ROI. But the final V3.1 action head does not itself score targets from a separate MLP over those candidate fields. They are additional tokens in the transformer context.

Pros of this repo's approach:

- The policy sees a shortlist of high-level candidate opportunities.
- Candidate tokens can guide both actor and critic.
- The target head stays simple and cheap.
- It reuses Rust route/cost calculations.

Cons:

- The network must learn to connect expansion-candidate tokens back to source-target logits.
- Candidate features are only for selected expansion candidates, not every target action.
- Ender's MLP scores the exact candidate being sampled; this repo's candidate tokens are more indirect.
- It may be weaker for non-expansion tactical launches, reinforcements, and defensive moves.

### 13. Ender's p0 Perspective vs Repo Seat-Canonical Transform

Ender normalizes all seats to look like p0, including opponent labels, positions, and velocities.

This repo canonicalizes seats in Rust. For 2p, seat 1 is flipped into seat-0 perspective. For 4p, rotations/reflections map each player into a canonical frame. It also encodes owner relation, clockwise/counterclockwise/diagonal relations, and player order.

Pros of this repo's approach:

- Strongly aligned with Ender's goal of removing absolute seat identity.
- Extra relation embeddings can help 4p distinguish adjacent versus diagonal enemies.
- Canonical order is tested across arena, packaging, and Kaggle-style adapters.

Cons:

- More complicated than Ender's p0 framing.
- Any mismatch between training, native arena, and packaged adapter can be catastrophic, hence the large parity-test surface.
- Relation embeddings can encode assumptions about 4p geometry that may need careful maintenance.

### 14. JAX Environment With Incoming Bins vs Rust/PyO3 Environment With Full Fleet State

Ender ported the environment to JAX and optimized by not simulating fleet movement once paths were known; it shifted incoming bins each turn.

This repo uses Rust/PyO3 with vectorized envs. It still tracks planets, fleets, comets, movement, collisions, debug fleet lists, and fleet-to-planet ETA caches. The README states it exposes vectorized Rust envs across CPU cores and records fixed-shape obs/action contracts.

Pros of this repo's approach:

- Very faithful to the official mechanics and easier to debug against the Python interpreter.
- Supports rule agents, search producers, parity tests, and Kaggle adapter checks from the same engine.
- Actual fleet state enables rich heuristic features and visual/debug tooling.
- Rust/PyO3 is easier to integrate into Python SB4 and packaging than a full JAX stack.

Cons:

- Ender's incoming-bin trick is likely more efficient for pure RL throughput.
- Tracking full fleets costs more state and compute.
- The Rust feature cache is large and complex.
- JAX can run massive batched environment math on GPU; this repo mainly uses CPU-side Rust plus GPU policy training.

### 15. PPO Reward: Ender's Outcome Reward vs Repo Shaping/Event/Invalid Terms

Ender used reward 0 for loss, 1 for draw, 2 for win. It avoided negative rewards with `gamma < 1` because negative loss rewards can encourage delaying losses.

This repo's Rust reward assembler includes terminal reward, potential-based shaping, invalid-action penalty, optional anti-drizzle penalty, 4p capture/loss event rewards, and survival reward disabled at zero. Rewards are clipped to `V3_REWARD_CLIP`. A100 training uses `GAMMA = 1`, while horizon terminal evaluators can add heuristic/NN terminal values at truncation.

Pros of this repo's approach:

- Shaping can massively improve sample efficiency.
- Invalid penalties teach legal action discipline.
- 4p capture/loss events give denser feedback in long games.
- Horizon terminal evaluators let opener training focus on early game without waiting for full endings.

Cons:

- More proxy-objective risk than Ender's outcome-only reward.
- `gamma=1` may revive the stalling issues Ender warns about unless mitigated elsewhere.
- Capture/loss shaping can overvalue local events versus winning.
- Reward clipping and heuristic terminal values can distort true win optimization.
- Harder to compare training curves because reward is no longer just game outcome.

### 16. Ender's Gamma 0.998 vs Repo Gamma 1

Ender explicitly chose `gamma=0.998` and says `gamma==1` led to policies that did nothing when far ahead or far behind.

This repo's A100 script sets `GAMMA = 1`. It also uses episode horizons, shaping, event rewards, opponent mixes, and state curriculum, which change the stalling dynamics.

Pros of this repo's approach:

- With finite 500-step games, `gamma=1` optimizes undiscounted terminal and shaping return.
- Avoids discounting long-horizon strategic payoffs.
- Works naturally with horizon terminal evaluators when cutoffs are treated as terminals.

Cons:

- Directly conflicts with Ender's stated anti-stalling lesson.
- A policy can learn to preserve a comfortable state rather than finish decisively.
- It may waste throughput on long non-decisive games unless horizons/truncation solve it.
- The design relies on additional machinery to avoid the pathology Ender observed.

### 17. Ender's Entropy Prior KL vs Repo Standard Entropy/Implicit BC Prior

Ender found standard entropy bonus harmful for launch/halt and fraction choices. It replaced parts of entropy with KL to an initial prior: halt probability 0.9 and fraction ratio 1:1:1:1:10. This discouraged excessive small fleets.

This repo uses conventional entropy coefficients and schedules in PPO. The A100 phase uses small coefficients such as 0.0013 down to 0.0003 or 0.0005 to 0.0. It does not implement Ender's explicit prior-KL over halt/fraction. However, V3.1 removes the fraction dimension and BC warm starts act as an implicit behavioral prior.

Pros of this repo's approach:

- Simpler PPO implementation.
- Smaller V3.1 action space reduces the need for a custom fraction prior.
- BC warm start can provide a practical prior over launch/no-launch and target behavior.
- Entropy schedules are easy to tune.

Cons:

- It lacks Ender's principled "default should be halt/full-send" regularizer.
- Standard entropy can still encourage launching from too many sources if not controlled.
- BC prior fades under PPO and is not a stable KL anchor.
- It does not directly encode the lesson that uniform action entropy is the wrong default.

### 18. Ender's 4p Earlygame Env Split vs Repo State Curriculum and Horizon Truncation

Ender set aside half of 4p environments to truncate after 50 turns with value bootstrap, because full 4p games often ran to 500 turns and under-sampled early game.

This repo uses several related but different techniques:

- `state_curriculum` restores prioritized past states into rollouts.
- `episode_horizon_min/max` truncates episodes, often 150-200 or 40-90 in `TUNING.md`.
- `episode_horizon_full_prob` keeps some full games.
- `horizon_terminal_evaluator` can use heuristic or neural values at cutoffs.
- 4p-focused scripts use horizons like 75-125 or 175-275.

Pros of this repo's approach:

- More flexible than Ender's simple half-env earlygame split.
- Can target opener, midgame, and hard states using prioritized GAE signals.
- Can add heuristic/NN terminal values when value bootstrap is not enough.
- Lets the training recipe vary by phase.

Cons:

- Much more complex.
- Horizon terminal evaluators can bias the policy toward the evaluator rather than true outcome.
- State curriculum introduces distribution shift from natural starts.
- Ender's half-env truncation is easier to reason about and ablate.

### 19. Ender's Simple League Prioritization vs Repo Broad Self-Pool/Rule-Pool

Ender's league used past self checkpoints plus a couple of strong prior-experiment checkpoints, prioritized by recent winrate so harder checkpoints appeared more often.

This repo uses broad pools: latest, best, recent, promoted checkpoints, V2 models, V2 rule bridges, Rust rules (`producer`, `penguin`, producer variants), and mixed per-episode opponent sampling. A100 phases include large promoted lists and `LEGENDARY_OPPS2`.

Pros of this repo's approach:

- Very diverse pressure.
- Can target known weaknesses, especially producer-like opponents.
- Rule agents provide stable opponents even when self-play collapses.
- Promoted checkpoints preserve older skills and reduce forgetting.

Cons:

- More hand-tuned and less adaptive than Ender's recent-winrate prioritization.
- Rule-agent overfitting can happen.
- Negative or odd weights in phase configs suggest experimental schedule clutter.
- A broad opponent zoo makes it harder to know whether the policy is improving generally or just learning the pool.

### 20. Ender's Separate Distilled Opponent for Search vs Repo Rule/Checkpoint Search Opponents

Ender's sampled action search and launch/halt search use a small distilled policy for opponent actions and some future ego actions to save time.

This repo's `search_producer` uses rule policies as candidates and as rollout opponent models, with knobs like `SEARCH_OPP=producer`. The repo also has checkpoint opponents for training and evaluation, but I did not find an Ender-like small distilled opponent policy specifically used inside neural test-time search.

Pros of this repo's approach:

- Rule opponents are fast, inspectable, and stable.
- Search producer can be used as a teacher and as a deployable rule agent.
- No need to maintain a separate distilled network.

Cons:

- Distilled learned opponents may better approximate actual ladder policies.
- Rule-based rollout assumptions can bias search toward producer-style continuations.
- Ender's value-guided search is more directly connected to the learned value function.
- This repo's search infrastructure appears more separate from the final neural policy.

### 21. Ender's Test-Time Neural Search vs Repo Search Producers and Composite Packaging

Ender used two search types in competition:

- sampled full-turn action search for 4p;
- launch/halt search for both game modes, with deeper branch simulation around halt vs launch.

This repo has substantial search, but much of it is in rule agents and packaging rather than the core V3.1 policy. `search_producer` performs rollout-based policy improvement over producer variants and candidate move sets. Submission names show composite heuristic packages and search-producer rule packages. The existing review file also notes final packages combining neural checkpoints with heuristic/rule components.

Pros of this repo's approach:

- Search can be engineered independently of the neural policy.
- Rule search is explainable and tunable with env vars.
- Composite packages can combine the strongest pieces: NN policy, producer, heuristic evaluator, and search.
- Fast heuristic leaves can reduce rollout horizon.

Cons:

- It is less unified than Ender's learned value search.
- If final strength comes from composite heuristics, the neural policy may not learn the searched behavior.
- Rule search may not transfer as well across unseen opponents.
- Packaging complexity rises sharply.

### 22. Launch Geometry: Ender's Tangency/Occlusion Sweep vs Repo Intercept Solver

Ender trained by simulating 256 directions in parallel, then used a CPU competition harness that models an expanding circle, solves tangencies with stationary/moving planets, finds angular extrema, performs occlusion sweep, and simulates final ETA.

This repo's Rust V3 route solver is simpler: it solves intercept time by bracketing and binary search against predicted target position, computes a firing angle, and rejects routes crossing the sun. Rule agents have more geometry utilities, but I did not find the same tangency-window plus occlusion-sweep system described by Ender.

Pros of this repo's approach:

- Easier to implement and maintain.
- Works with moving targets and comets through predicted positions.
- Fast enough for action compilation and parity tests.
- Sun-crossing rejection is explicit.

Cons:

- Ender's angular-window approach can reason about all candidate hit windows more globally.
- Occlusion sweep may better handle multiple planets along nearby bearings.
- The repo's direct intercept solver may miss alternative valid angles around blockers or moving geometry.
- Ender's method is better suited to CPU search over many possible actions.

### 23. Environment Throughput and Compute Use

Ender reports limited compute: an aging 3080, 11 days of rented 4090, final 2p run 3.4 days, 4p entirely on 3080. It reports about 15k micro-steps/sec on a 4090, peaking around 4k env steps/sec including PPO.

This repo's README reports about 200k env-steps/sec for Rust vectorized env benchmark on the local machine with 4096 envs x 200 steps and 2 agents. The A100 script uses 720 envs, 512 rollout steps, batch size 10240, two PPO epochs, and 250M timesteps per generation.

Pros of this repo's approach:

- Rust vectorization gives very high CPU environment throughput.
- Large rollouts can stabilize noisy multi-agent PPO.
- A100-scale training can push many more transitions through the policy.

Cons:

- The comparison is not apples-to-apples: Ender's micro-steps are smaller decisions than this repo's env steps.
- More infrastructure and compute can hide algorithmic weakness.
- If the policy is trained on shaped/horizon rewards, more samples do not guarantee better true game outcome.
- Ender's solution got strong under tighter compute, suggesting architecture/action design mattered a lot.

### 24. Architecture Size: Ender's 4x192 vs Repo 2x128 Defaults

Ender used a basic transformer encoder with 4 layers and `d_model=192`, after finding larger models slower and not clearly better.

This repo's final V3.1/BC metadata and A100 defaults use `d_model=128`, 4 heads, 2 layers, dropout 0.0.

Pros of this repo's approach:

- Faster inference and training.
- Lower memory, easier A100 batching, easier packaging.
- May be enough because handcrafted features and BC reduce representation burden.

Cons:

- Ender's larger transformer may have more capacity for relational strategy.
- This repo asks a smaller model to digest more token types and engineered features.
- If source-target reasoning is underpowered, increasing model depth or adding edge conditioning might help.

### 25. Value Head and Win-Value Models

Ender uses a value head from the transformer and uses value estimates in test-time search.

This repo's V3/V3.1 policy uses a scalar value head. V3.2 adds an auxiliary `win_value_net` predicting eventual win probability, and horizon terminal evaluators can load frozen win-value checkpoints. The PPO actor/critic path remains scalar.

Pros of this repo's approach:

- Separate win-value head can serve horizon truncation and search/evaluation without changing PPO actor.
- Scalar PPO critic is simple and stable.
- Frozen value models can be reused in terminal evaluators.

Cons:

- The learned search and the PPO critic are less tightly integrated than Ender's value-guided test-time search.
- A frozen win-value net trained from replay shards can inherit replay distribution bias.
- Multiple value notions, PPO value and win-value, complicate calibration.

### 26. Owner Labels and Opponent Identity

Ender transforms opponent labels under p0 perspective and adds 4p survivor owner bins for incoming fleets.

This repo has owner relation features and embeddings: neutral, self, clockwise, counterclockwise, diagonal, and 2p opponent. It also has player-pair summaries and quadrant summaries from each viewer perspective.

Pros of this repo's approach:

- Richer 4p identity geometry than simply "enemy."
- Helps distinguish adjacent pressure from diagonal pressure.
- Supports player-specific summaries and ranks.

Cons:

- More manually encoded assumptions.
- Ender's survivor-owner bins preserve temporal winner identity of fleet combat; this repo compresses more into aggregate ownership/pressure features.
- Relation encoding must stay consistent through training, native arena, and package adapter.

### 27. Public/Rule-Agent Training vs Ender's No-Public-Agent Constraint

Ender says it never trained against public agents.

This repo trained against many local Rust rule agents and V2/V3 checkpoints. It may not be "public agents" in the exact Kaggle sense, but it absolutely uses non-self opponents such as `producer`, `penguin`, `pressure`, and many producer variants. It also has BC from replays, including files named after external/team sources.

Pros of this repo's approach:

- Rule agents expose predictable weaknesses and stress tests.
- Strong handcrafted agents can teach tactical motifs.
- Opponent variety reduces pure self-play cycles and collapse.

Cons:

- It is less self-contained than Ender.
- Training can overfit to local rule archetypes.
- Public/replay influence may reduce robustness against novel ladder agents.
- It becomes harder to claim the final policy discovered strategies independently.

### 28. Ender's No Daily Episode Dataset vs Repo Offline Shards

This is related to BC but distinct enough to call out. Ender did not use daily episode datasets at all.

This repo contains a full offline replay pipeline with manifest building, transition extraction, mask verification, replay cache, and BC training. `extract_transitions.py` records terminal seat outcome reward, episode id, seat, step, and player count in shards.

Pros of this repo's approach:

- Enables supervised debugging of the observation/action contract.
- Provides cheap labels for launch/target heads.
- Makes win-value and heuristic tuning possible from historical outcomes.
- Can filter winners-only or 4p-only to aim at desired behavior.

Cons:

- Offline data quality becomes a bottleneck.
- It risks copying suboptimal public behavior.
- It can hide policy-action bugs if replay inversion has edge cases, although this repo has mask and round-trip checks.
- The resulting policy may be less creative than pure self-play.

### 29. Ender's Projected-Fleet Observation Update vs Repo Static Pre-Step Observation

Ender adds each newly launched fleet into the observation before the next micro-step. This means the policy can coordinate multiple launches within the same turn while seeing its own commitments.

This repo computes one observation before the step and compiles all chosen launches after. Candidate features include source vulnerability and expansion planning, but the transformer does not re-run after each launch.

Pros of this repo's approach:

- Single policy pass per step.
- Lower computational cost and simpler rollout buffers.
- Easier to keep action parity between training and Kaggle package.

Cons:

- Less precise same-turn coordination.
- No chance to revise after seeing the first launch's projected consequences.
- Harder for the value head to assign credit within a bundle of simultaneous source decisions.

### 30. Ender's "Planets Do Not Care About Origins" vs Repo Source-Aware Features

Ender intentionally discards fleet origins for incoming features, arguing planets only care about net arrival effects.

This repo keeps a lot of source-aware information: target masks by source, nearest-own source, source reserve, source vulnerability after launch, source-target route solves, and expansion candidate source slots.

Pros of this repo's approach:

- Useful for choosing which source should attack.
- Supports safe-drain and reserve heuristics.
- Helps avoid draining exposed frontier planets.
- Enables source-conditioned target masks and optional target heads.

Cons:

- More state and more feature engineering.
- Ender's net-arrival simplification may be a better abstraction for value/future owner prediction.
- Source-aware features can overfit to handcrafted notions of "safe" sources.

### 31. Ender's Candidate Target Pruning vs Repo Target Mask Block

Ender prunes target scoring by choosing origin/fraction first, then scoring only reachable targets plus abort.

This repo appends a V3.1 target mask block of size `MAX_NORMAL_PLANETS * TARGET_INDEX_DIM`. The policy uses this mask to eliminate invalid targets for every source.

Pros of this repo's approach:

- All source-target legality is visible to the policy.
- Masking prevents impossible logits during sampling and evaluation.
- It is compatible with one-shot parallel action generation.

Cons:

- The mask block is large.
- It does not reduce logits to a tiny per-micro-step candidate set the way Ender's factorization does.
- It still requires target logits for every source-target pair, even if many are masked.
- It does not include Ender's candidate-specific future features in the target scorer.

### 32. Training Rollout Unit: Micro-Step Samples vs Env-Step Samples

Ender's reported sample counts are in micro-step samples and env steps: 2p about 3.1B samples over 1B env steps, 4p about 1.5B samples over 413M env steps.

This repo reports timesteps/generation in standard PPO env steps. A100 default is 250M timesteps per generation, with 720 envs and 512 steps per rollout.

Pros of this repo's approach:

- Standard PPO accounting.
- Fewer artificial trajectory boundaries.
- Easier logging, checkpointing, and SB4 integration.

Cons:

- Ender's micro-step training gives more action-level learning signal per game turn.
- This repo's "one env step" may contain many source decisions but one aggregate value/logprob.
- Comparing sample efficiency directly is difficult.

### 33. Ender's Plain Policy for 2p vs Search Split by Mode

Ender used plain sampled policy for 2p in one final submission configuration and sampled action search for 4p, while also using launch/halt search in both game modes in another configuration. It was unsure search helped 2p.

This repo has deterministic and stochastic packaged policy modes, composite heuristic/NN submissions, and rule-search submissions. Metadata recommends stochastic for A100 checkpoints.

Pros of this repo's approach:

- Stochastic mode can avoid deterministic no-op or argmax collapse.
- Composite packaging allows different deployed mixtures without retraining.
- Rule/heuristic wrappers can compensate for policy weaknesses.

Cons:

- Ender's split was value-search-specific and carefully mode-aware.
- This repo's multiple package modes can be hard to reason about.
- Stochastic final play may introduce avoidable variance if the policy is not well calibrated.
- A deterministic/search-calibrated policy is usually easier to debug.

### 34. Ender's Open-Source Single Solution vs Repo Many Experiments and Artifacts

Ender presents one coherent solution and later open-sourced it.

This repo contains many scripts, archived experiments, rule agents, submissions, checkpoints, BC datasets, tuning notes, and review documents. It is a living workbench rather than one clean implementation.

Pros of this repo's approach:

- Many tools for diagnostics, packaging, parity tests, and tactical iteration.
- Easier to pivot when one route fails.
- Keeps historical experiments and checkpoints available for reuse.

Cons:

- Hard to identify the true final recipe.
- More dead knobs and duplicated ideas.
- Harder for a future maintainer to reproduce the final result.
- Ender's writeup is cleaner and easier to ablate.

## Point-By-Point Ender Feature Audit

| Ender point | Repo status | Notes |
|---|---|---|
| RL solution | Similar | Repo uses PPO/GAE in `sb4`. |
| Pure self-play | Different | Repo uses BC/replay pipeline and rule/checkpoint opponents. |
| League of own checkpoints | Partially similar | Repo has self-pool/checkpoints, but also rule agents and BC. |
| No daily datasets | Different | Repo has offline replay extraction and BC shards. |
| No public agents | Different/unclear | Repo uses rule agents and replay-derived BC; not pure no-public. |
| Separate 2p/4p models | Different/partial | Repo has 4p lanes but final A100 mixed mode uses `p_2p=0.95`. |
| Transformer backbone | Similar | Both are transformer policies. |
| One CLS token | Similar | Repo has CLS/global token, plus many extra token types. |
| One token per planet | Similar but expanded | Repo has mine/enemy planet token blocks, plus player/quadrant/board/expansion tokens. |
| Micro-step launch/halt loop | Different | Repo emits one per-source action grid per env step. |
| Add launched fleet to observation during turn | Different | Repo does not re-run policy after virtual launches in the same step. |
| Origin-fraction then target | Different | Repo V3.1 is source launch/no-op plus target. |
| Abort target option | Different | Repo uses no-op/masks/invalid penalties, no abort branch. |
| Mask fraction after abort | Different | No fraction dimension in V3.1. |
| Up to 16 launches | Different | Repo policy has up to one launch per owned source slot; low-level buffer supports many actions. |
| PPO + GAE | Similar | Repo uses PPO with `gae_lambda=0.95`. |
| Micro-step as trajectory step | Different | Repo uses env step as trajectory step. |
| Test-time search/planning | Partial | Repo has search producer and composite search/heuristic submissions; not identical neural value search. |
| Entity type feature | Similar | Repo has active/comet/neutral/owner features and token types. |
| Owner feature | Similar | Repo has owner relation features and embeddings. |
| Production/garrison | Similar | Repo encodes production and ships in multiple normalized forms. |
| Velocity/radius | Similar | Repo encodes velocity/radius and rotation features. |
| Turn index | Similar | Repo global features include step/time-style features in V2/V3 blocks. |
| Net incoming fleets | Partial | Repo has inbound friendly/enemy and threat summaries, not Ender's 24 net bins. |
| Fleet survivor owners, 4p | Partial/different | Repo has owner/pressure summaries, not explicit 24 survivor-owner bins. |
| Blocked fractions | Different | No V3.1 fractions or abort blocking. |
| Projected future garrisons/owners | Partial | Repo has capture cost/ETA/vulnerability, not 24 owner/garrison bins. |
| 2D RoPE | Different | Repo uses explicit normalized geometry, not RoPE. |
| Target MLP with target hidden state | Partial | Repo uses dot-product target logits, optional source conditioning, and expansion tokens. |
| Fleet size as target input | Different in final | V3.1 final head has no ship-size choice; V3 compiler uses full source ships. |
| ETA as target input | Partial | ETA appears in features/masks/candidates, not as direct per-candidate MLP input. |
| Fleet greater than garrison boolean | Partial | Repo has capture cost/exact-cost features and rule logic, not this exact target MLP boolean. |
| Future origin/target projections | Partial | Repo has source vulnerability and expansion future cost, not Ender's exact target MLP future bins. |
| p0 perspective normalization | Similar | Repo seat-canonicalizes perspective. |
| Incoming combat resolved before features | Partial | Repo computes fleet ETA/hit caches from live state; not the same net-bin combat projection. |
| 24 incoming bins | Different | Not present as described. |
| 24 future bins | Different | Not present as described. |
| Expressive action space | Different | Repo final V3.1 is simpler and more constrained. |
| Five fractions | Different | V3 old buckets differ; V3.1 final is full-send. |
| Multiple same-origin launches | Different | Not in neural per-source action grid. |
| Avoid full distribution over all launch candidates | Similar motivation | Both factorize/prune, but by different mechanics. |
| 4-layer, 192-dim transformer | Different | Repo defaults/metadata show 2-layer, 128-dim. |
| Linear heads | Similar | Repo has linear/MLP launch/value/action heads. |
| Target scorer MLP 483-192-96-1 | Different | Repo uses dot-product target heads. |
| No origin hidden state to target scorer | Different/partial | Repo target logits are source-query to target-key; optional explicit source conditioning exists. |
| JAX environment | Different | Repo uses Rust/PyO3 plus PyTorch. |
| LR 3e-5 initially | Different | A100 default LR is 4e-6 cosine to 1e-6. |
| Entropy 0.01 initially | Different | A100 phase uses much smaller entropy, e.g. 0.0013 down. |
| 384 4p envs, 2048 2p envs | Different | A100 default `num_envs=720`, with mixed `p_2p`. |
| Rollout length 512 4p, 256 2p micro-steps | Different/partial | A100 uses 512 env steps for mixed mode. |
| Gamma 0.998 | Different | A100 sets gamma to 1. |
| Lambda 0.95 | Same | Repo uses `gae_lambda=0.95`. |
| Clip epsilon 0.2 | Same | Repo default clip range 0.2. |
| PPO epochs 2 | Same for A100 | A100 default `n_epochs=2`; normal script default 1. |
| Minibatch 2048 | Partial | Normal script default 2048; A100 default 10240. |
| Max grad norm 0.5 | Same | SB4 PPO default max grad norm is 0.5. |
| Reward 0/1/2 | Different | Repo uses terminal +/- style plus shaping/event/invalid terms. |
| Avoid negative reward | Different | Repo terminal values include negative losses and reward assembler uses signed terms. |
| Gamma==1 stalling warning | Different | Repo A100 uses gamma 1 with other mitigations. |
| Prior KL for halt/fraction | Different | Repo uses standard entropy schedules and removes V3.1 fraction head. |
| Halt init 0.9 | Different | Not found as explicit prior. |
| Fraction init ratio 1:1:1:1:10 | Different | Not found; V3.1 maps launch to full-send. |
| Reduce entropy coefficient later | Similar | Repo uses entropy schedules down to smaller/final values. |
| 4p earlygame truncated half envs at 50 turns | Different/partial | Repo uses state curriculum and horizon truncation, often 40-90, 75-125, 150-200, or 175-275. |
| League priority by recent winrate | Different/partial | Repo has broad mixed pools and promoted sampling, not clearly the same adaptive priority. |
| Checkpoint ELO estimates | Similar | Repo has tournament/ranking tools and promoted pools. |
| Incoming bins instead of fleet movement | Different | Repo tracks full fleet state and caches ETA/threat summaries. |
| 15k micro-steps/sec on 4090 | Different context | Repo README claims 200k env-steps/sec benchmark, not micro-step comparable. |
| Sampled action search | Partial | Repo has rollout action search in rule agents/composites, not Ender's exact NN sampled search. |
| Launch/halt search | Different | No learned launch/halt branch search found. |
| Distilled policy for opponent actions | Different/unclear | Repo uses rule/checkpoint opponents; no exact small distilled search policy found. |
| 256 direction training launch simulation | Different | Repo uses route solver/action compiler, not 256 direction GPU launch simulation. |
| Competition tangent/occlusion launch geometry | Different | Repo uses intercept/bracketing and sun-crossing checks; no same occlusion sweep found. |

## What This Repo Did Better Or More Practically

1. It built a much broader engineering harness.
   - Rust env, PyO3 bindings, packaged submission parity, action decode tests, replay extraction, BC training, state curriculum, and multiple tournament tools are all present.

2. It likely reached competent play faster.
   - BC warm starts, winner filters, rule opponents, and heuristic search can bootstrap useful behavior quickly.

3. It had richer 4p handcrafted features.
   - Player tokens, quadrant summaries, relation embeddings, 4p event rewards, and producer variants all directly target 4p complexity.

4. It created strong rule/search teachers.
   - `search_producer` is an explicit rollout-improvement teacher and deployable rule agent.

5. It invested heavily in parity and packaging.
   - Tests cover packaged submission observation/action parity, player-count inference, cold-start smoke, and native arena paths.

## What Ender Likely Did Better

1. Cleaner end-to-end RL objective.
   - Pure self-play with outcome-like reward is easier to reason about than replay + shaping + horizon evaluators.

2. Better action-time credit assignment.
   - Micro-steps turn a multi-launch game turn into sequential policy decisions.

3. More expressive same-turn action space.
   - Multiple launches from same origin, abort, and five fractions preserve tactical flexibility.

4. Better direct target scoring.
   - Ender's target MLP sees fleet size, ETA, capture boolean, and projected origin/target futures for the concrete candidate.

5. More explicit temporal future representation.
   - 24 incoming bins and 24 future owner/garrison bins expose timing in a way scalar capture-cost features may not.

6. More principled exploration prior.
   - Prior KL toward halt/full-send directly addresses small-fleet spam.

7. Cleaner 2p/4p specialization.
   - Separate models avoid mixed-mode capacity and training conflicts.

## Highest-Value Ender Ideas To Copy Into This Repo

1. Add an explicit sequential micro-step mode as an experiment.
   - Start with a small cap like 4 or 8 launches per turn, not 16.
   - Reuse Rust action compilation and V3.1 masks.
   - Compare against current per-source parallel V3.1 on the same seeds and opponents.

2. Add Ender-style future bins.
   - 12 or 24 bins of projected owner/garrison per planet under ceasefire would complement current scalar capture-cost features.
   - Include resolved incoming fleet effects, not just aggregate inbound pressure.

3. Add a target scorer that directly consumes source-target route features.
   - Fleet size, ETA, sun-crossing, future capture cost, source vulnerability, target projected garrison, and target owner should feed the action head directly.
   - The existing optional `use_source_conditioned_targets` is a good starting point, but final metadata shows it was off in important BC checkpoints.

4. Try prior KL for launch/no-op.
   - Even without fractions, a KL prior toward no-launch could reduce over-launching better than entropy alone.
   - For V3 with buckets, try Ender's full-send-biased prior.

5. Separate final 2p and 4p heads or policies.
   - Keep shared pretraining if useful, but branch into mode-specialized heads/checkpoints late.

6. Build a learned distilled rollout opponent if search remains important.
   - Use a small policy to approximate the current strongest packaged policy for rollout/search, instead of only producer-like rules.

7. Add an Ender-style launch/halt branch search using the repo's value/win-value head.
   - Search only the first launch/no-launch branch to control cost.
   - Compare against `search_producer` and composite heuristics.

8. Replace or augment direct intercept geometry with angular-window target discovery for CPU search.
   - The repo's bracketing solver is simpler, but Ender's occlusion sweep may matter when many planets sit on similar bearings.

## Bottom Line

Ender and Claws Orbit agreed on the big pillars: transformer policy, seat-relative observations, PPO/GAE, native simulation, checkpoint opponents, engineered future/timing features, and search/planning. The difference is that Ender made the learned policy itself more sequential, future-aware, and cleanly RL-driven. This repo made the surrounding system far richer: BC data, Rust caches, rule agents, state curriculum, horizon training, and composite packaging.

If this repo wanted to borrow only one Ender idea, it should be explicit source-target future scoring inside the action head. If it wanted to borrow two, add micro-step action sequencing. Those are the two places where Ender's writeup most strongly suggests a real strategic edge over the current V3.1 parallel full-send policy.
