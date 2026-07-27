# FLG Writeup Review Against Claws Orbit Final Training

Scope: this review compares the pasted FLG/top-finisher writeup against the final work centered on `python_version/train_v3_4_bc.py`, `python_version/train_v3_4_bc_4p.py`, and `python_version/train_v3_4_bc_a100.py`. Older V2, rule-only, and tournament files are used only when they explain what those final scripts trained against or packaged around.

Main evidence read locally:

- `python_version/train_v3_4_bc.py`
- `python_version/train_v3_4_bc_4p.py`
- `python_version/train_v3_4_bc_a100.py`
- `python_version/orbit_env_v3.py`
- `python_version/orbit_env.py`
- `src/env_v3.rs`
- `src/env.rs`
- `README.md`
- `TUNING.md`
- `experiments/run_v3_4_bc_a100/checkpoints/*.meta.json`
- `experiments/state_curriculum/ablations/SUMMARY.md`

## Executive Summary

FLG and this repo converged on the same broad thesis: the game is best attacked with a fast native simulator, seat-relative observations, planet-centric transformer policies, PPO-style RL, strong opponent pools, engineered future/timing features, and some kind of inference-time lookahead/search.

The largest difference is where the complexity lives.

- FLG put more of the final strength into one clean end-to-end RL agent: custom edge attention, outcome-only PPO, league/self-play, a value distribution, and a narrow 2p rollout search.
- This repo put more of the final strength into training infrastructure and action/observation engineering: Rust/PyO3 V3.1 environment, BC-initialized PPO continuation, state-start curriculum, horizon truncation with terminal evaluators, mixed 2p/4p training, broad rule/checkpoint opponent pools, and heavy engineered observation features.

That makes this repo more practical and modular under hackathon time pressure, but less elegant. FLG's system is closer to a unified learned game player; this repo is closer to a learned policy trained in a very opinionated scaffold.

## High-Level Similarities

1. Both used RL/PPO as a serious final training path.
   - FLG: async PPO + GAE with self-play and league play.
   - This repo: local `sb4` PPO over `RustOrbitWarsVecEnvV3`, with phase schedules, checkpoint loading, state curriculum, and mixed player-count training.

2. Both used self-play or league-like opponent pools.
   - FLG: manually updated fixed set of previous agents, mainly for 4p stabilization.
   - This repo: `self_pool` specs containing promoted checkpoints, latest checkpoints, V2 checkpoint bridges, and Rust rule agents such as `producer`, `penguin`, and producer variants.

3. Both separated or at least explicitly tracked 2p and 4p.
   - FLG trained separate 2p and 4p models.
   - This repo trained mixed 2p/4p in `train_v3_4_bc.py` and `train_v3_4_bc_a100.py`, plus 4p-focused `train_v3_4_bc_4p.py`. Metadata and callbacks separately track 2p/4p mode.

4. Both used a transformer over planet-like entities.
   - FLG: 4-layer, dim-256 transformer with custom edge attention.
   - This repo: V3/V3.1 planet-token transformer with mine/enemy planet tokens, player tokens, quadrant tokens, board tokens, expansion-candidate tokens, global token, and source-to-target dot-product heads.

5. Both tried to avoid absolute player identity.
   - FLG: relative player ids from starting location and no absolute player ids.
   - This repo: seat-canonical ordering, owner-relation embeddings, player-relation embeddings, and canonical seat transforms.

6. Both moved expensive game mechanics into native code.
   - FLG: C++ extension via pybind plus C++ environment reimplementation.
   - This repo: Rust/PyO3 `orbit_wars_rs` with vectorized envs, action compilation, observation construction, masks, caches, and some search/eval primitives.

7. Both engineered future/timing features.
   - FLG: forward prediction for action outcome and future ownership.
   - This repo: future capture cost, ETA, nearest-own/enemy ETA, target masks, vulnerability, fleet ETA tables, expansion candidates, targetability, and horizon evaluators.

8. Both treated fleets indirectly for the neural policy.
   - FLG: only planets enter the net; fleets become arrival buckets.
   - This repo: V3 policy tokens are not fleet tokens; fleet pressure is summarized into per-planet/player/quadrant/global features and native caches.

9. Both explored multiple ship-share/fleet-size options but ended up leaning toward large/all-in sends.
   - FLG implemented 25/50/75/100 logits but says the final agent only used 100 percent.
   - This repo has V2/V3 bucket machinery, but the V3.1 final policy uses launch+target only and compiles that into all-ships semantics.

10. Both used checkpoint tournaments or matchups for selection.
    - FLG selected via large all-against-all tournaments imitating Kaggle ratings.
    - This repo has tournament/evaluation tools, ranked rounds, producer ranking, checkpoint metadata, and promoted-model pools; final training scripts reference many earlier checkpoints.

11. Both found 4p harder than 2p.
    - FLG explicitly says 4p was weak with weaker agents in the game and search did not transfer cleanly.
    - This repo has a dedicated 4p script and many 4p-focused opponent pools, which implies the same pain: 4p needed separate pressure.

12. Both valued compute highly.
    - FLG says 2p still improved linearly and compute was limiting.
    - This repo's A100 script scales to 250M timesteps/gen, 720 envs, and 115 A100-run checkpoint metadata files in `experiments/run_v3_4_bc_a100/checkpoints`.

## Major Differences With Pros And Cons

### 1. Final Training Center: End-to-End RL vs BC-Initialized PPO Continuation

FLG's final framing is end-to-end RL from self-play/league. This repo's final path is more BC/PPO hybrid: script names and checkpoint names show `train_v3_4_bc*`, the final runs load older BC/RL checkpoints, and `TUNING.md` records continuing from A100 checkpoints into a `final_2p_` run.

Pros of this repo's approach:

- Faster to get a competent policy because BC checkpoints and promoted prior models bootstrap behavior.
- Less fragile early training; the policy starts with non-random launching and timing.
- Easier to keep useful behavior while tuning specific phases, horizons, and opponent mixes.

Cons:

- More risk of inheriting bad habits from older checkpoints.
- Harder to know which improvement came from RL, BC, shaping, curriculum, or opponent-pool selection.
- Less clean than FLG's outcome-only RL story, so ablation and explanation are harder.

### 2. Opponent Pool: FLG League vs Mixed Self-Pool/Rule Pool

FLG used a simple manually updated league of previous agents, mainly in 4p. This repo uses much broader pools: promoted checkpoints, latest checkpoints, V2-bridged models, Rust rules, producer variants, and `penguin`.

Pros of this repo's approach:

- More diverse pressure, especially against known rule archetypes.
- Easier to target a problematic opponent such as `producer`.
- The A100 script's `Grinding Phase V` explicitly mixes prior checkpoints, latest policy, and `LEGENDARY_OPPS2`.

Cons:

- A broad pool can become a hand-tuned curriculum maze.
- Negative weights visible in the A100 script's `v2_weight = -0.1` are a smell: they suggest the schedule evolved experimentally and may contain dead or confusing knobs.
- Less theoretically clean than a fixed league with controlled promotion.

### 3. Player-Count Handling: Separate Models vs Mixed/Focused Scripts

FLG trained separate 2p and 4p models. This repo trained with mixed 2p/4p in the normal and A100 scripts, and used a separate 4p-focused script.

Pros of this repo's approach:

- Shared model benefits from more total data and can transfer generic mechanics between 2p and 4p.
- One mixed policy is operationally simpler if packaging supports both modes.
- The A100 final lane strongly favored 2p (`p_2p = 0.95`) while still maintaining some 4p exposure.

Cons:

- A mixed score can hide regressions in either 2p or 4p.
- 4p may be undertrained when `p_2p` is very high.
- FLG's separate models avoid capacity conflict and allow different search/training choices per mode.

### 4. A100 Scale: Large Batched PPO vs FLG's Smaller Async Actors

FLG reports two rollout workers with 24-48 async envs each, 32-step rollouts, and 800-2000 SPS CPU-bound. This repo's A100 script defaults to 720 envs, 512 steps, batch size 10240, two PPO epochs, and 250M timesteps per generation.

Pros of this repo's approach:

- Much larger rollouts per update can stabilize noisy multi-agent signals.
- Rust vectorization and batching make large synchronous rollouts viable.
- A100 script scale fits the final run's compute story better than the smaller normal scripts.

Cons:

- Synchronous giant rollouts can be less reactive to new policy behavior than FLG's asynchronous queue setup.
- Large batches may smooth away rare tactical mistakes unless state curriculum and opponent diversity compensate.
- More expensive iteration loop; bad phase settings burn a lot of samples.

### 5. PPO Details: Local SB4 PPO vs From-Scratch Async PPO

FLG implemented the RL loop from scratch, with async PPO, GAE, single PPO pass, joint action clipping, and EMA-normalized advantages. This repo uses a local `sb4` PPO fork with custom policy/action distributions and vector env integration.

Pros of this repo's approach:

- Reusing an SB3-like PPO base reduces implementation risk.
- The local fork is easier to integrate with callbacks, VecMonitor, VecNormalize, metadata, and checkpointing.
- Final scripts expose clear knobs: `clip_range=0.2`, `vf_coef=0.5`, `gamma=1`, `gae_lambda=0.95`, `n_epochs=1` or `2`.

Cons:

- Generic PPO may not match FLG's joint-action clipping nuance.
- Earlier repo notes show action-log-prob scaling and deterministic/no-op issues, which are easier to solve if the PPO math is custom from the beginning.
- Local SB4 still becomes a custom fork, but without the full freedom of a from-scratch RL loop.

### 6. Reward Signal: Outcome-Only vs Shaped/Truncated/Terminal-Evaluated

FLG says reward is just the game outcome. This repo uses terminal reward plus potential-based shaping, optional anti-drizzle/consolidation terms, state curriculum, and episode horizon truncation with heuristic/NN terminal evaluators.

Pros of this repo's approach:

- Dense shaping helps learn long-horizon mechanics quickly.
- Horizon truncation with terminal evaluators makes early/midgame training cheaper.
- State curriculum and horizon windows can focus on decisive states instead of replaying openings forever.

Cons:

- Shaping can teach the agent to optimize proxy metrics instead of winning.
- Horizon terminal values can inject evaluator bias.
- FLG's outcome-only reward is slower but cleaner and less likely to overfit to hand-built values.

### 7. State Curriculum: Present Here, Absent In FLG

This repo added a state-set curriculum: restore env states from a buffer and start some future rollouts from high-signal states. FLG did not mention anything similar.

Pros:

- Focuses learning on hard midgame/endgame states.
- Reduces wasted samples on repetitive openings.
- The repo tracks separate 2p/4p partitions and uses advantage-based priorities.

Cons:

- It changes the start-state distribution; fresh-start performance can regress if overused.
- The ablation summary shows mixed results: many variants were rejected at smoke scale, with `frac_020` best in that small run.
- Snapshot correctness becomes part of training correctness.

### 8. Early Termination vs Episode Horizon Truncation

FLG used early termination for clearly won games: if one player has 95 percent ships and all planets, cancel the game and give full future rewards. This repo has normal terminal conditions plus training-time episode horizons, e.g. final A100 metadata shows horizon min 150, max 200, full-game probability 0.2.

Pros of this repo's horizon approach:

- Lets training target specific game phases.
- Can use heuristic or learned terminal evaluation at cutoff.
- More flexible than only terminating already-won games.

Cons:

- It is not the same as FLG's safe early termination of already-decided games.
- If cutoff values are wrong, the learner may learn artificial phase goals.
- Full-game closing skill may be weaker if full-game probability is too low.

### 9. Architecture Size: FLG Larger Transformer vs This Repo's Smaller V3.1 Policy

FLG used roughly 2.5M parameters, 4 layers, dim 256, 8 heads. The final scripts default to `d_model=128`, `nhead=4`, `num_layers=2`, dropout 0.0. `orbit_env_v3.py` defines a V3 extractor default of 3 layers, but the final scripts pass the 2-layer config unless overridden.

Pros of this repo's smaller model:

- Faster training and inference.
- Better fit for Kaggle runtime constraints.
- Easier to train with large env batches.

Cons:

- Lower capacity for subtle 4p politics and long-range timing.
- More dependence on engineered features and opponent curriculum.
- FLG's larger model may absorb richer relational patterns without as many hand-built features.

### 10. Attention Design: Custom Edge Attention vs Generic Token Transformer Plus Target Head

FLG's signature idea was custom edge attention: A-to-B relations such as travel time and ownership change directly affect attention. This repo uses standard transformer self-attention over tokens plus a per-source target head using source queries and target keys. It can optionally use relation target keys and source-conditioned targets, but it is not the same as edge-conditioned attention.

Pros of this repo's approach:

- Simpler and easier to implement in PyTorch.
- Still gives a natural source-target score matrix.
- Engineered features provide some edge-like information without custom attention kernels.

Cons:

- A-to-B facts are not first-class inside every attention layer.
- The model must infer pair relations indirectly from token features and target masks.
- This is probably one of the biggest technical gaps versus FLG.

### 11. Inputs: No Absolute Positions vs Seat-Canonical Coordinates And Board Features

FLG used no absolute x/y and no absolute player ids. This repo uses seat-canonical transforms, owner relations, and canonical ordering, but the observation builder still contains coordinate-derived features, board cluster embeddings, quadrant summaries, and start-aware board spec features.

Pros of this repo's approach:

- Preserves useful geometry while reducing seat bias.
- Board cluster and quadrant features help the smaller model understand map shape.
- Easier to debug than pure relation-only inputs.

Cons:

- More opportunity for the model to learn map/seat quirks.
- Less invariant than FLG's strictly relative representation.
- Requires parity work between Rust obs and Kaggle obs reconstruction.

### 12. Fleet Handling: Arrival Buckets vs Native Threat Caches

FLG converts fleets into 23 arrival buckets per planet. This repo does not feed per-fleet tokens to the V3 transformer; instead it builds native features such as fleet ETA, inbound power, vulnerability, hit/reinforce horizons, fleet density, and per-player fleet summaries.

Pros of this repo's approach:

- Richer handcrafted tactical features.
- The Rust cache can compute many variants once per step.
- Avoids a variable-length fleet entity set in the policy.

Cons:

- More hand-designed and less uniform than FLG's arrival-bucket abstraction.
- It may miss exact timing distributions if the summaries are too coarse.
- Debugging feature interactions becomes hard because many threat concepts are baked into the observation.

### 13. Action Space: Single A-to-B Action vs Per-Source MultiDiscrete

FLG's policy head predicts fire from source A to target B, fleet share logits, plus noop. It selects a single action per actor/source. This repo's V3/V3.1 action surface is per-source: every source slot has launch and target logits; V3 also has ship bucket logits, while V3.1 removes the bucket and compiles full sends.

Pros of this repo's approach:

- Can launch from multiple planets in one turn.
- Natural match for the engine's `MAX_PLANETS` action slots.
- Per-source target logits are easy to mask.

Cons:

- PPO log-prob sums across many planet slots, which caused scaling/masking concerns elsewhere in the repo.
- Deterministic mode can collapse to no-op if launch logits are slightly miscalibrated.
- FLG's joint action clipping and single action framing may be cleaner statistically.

### 14. Ship Share: FLG Tried Four Shares But Used 100 Percent; This Repo Converged To V3.1 Full Sends

FLG says less than 100 percent did not improve gameplay. This repo has older bucket support, but the final V3.1 path uses two action channels: launch and target. The Rust compiler handles the full-send semantics.

Pros of this repo's V3.1 simplification:

- Removes a difficult policy dimension.
- Reduces invalid action and log-prob surface area.
- Aligns with FLG's empirical conclusion that smaller shares were not useful enough.

Cons:

- Cannot learn deliberate partial reinforcement, baiting, or reserve preservation.
- Full sends can overcommit and weaken defense.
- Some rule agents in this repo still reason about exact costs and staged sends, so the neural policy gives up a tactic the heuristic system can represent.

### 15. Value Head: Gaussian Histogram vs Scalar Critic + Auxiliary Win-Value

FLG used a 51-bin Gaussian histogram loss to predict win rate. This repo's PPO critic is scalar value. V3.2 adds an auxiliary sigmoid win-value head trained separately and used by some horizon/search evaluators.

Pros of this repo's approach:

- Scalar critic is simple and PPO-compatible.
- Auxiliary `win_value_net` can be trained or frozen independently.
- Search/horizon code can use either heuristic or NN terminal values.

Cons:

- Scalar MSE/value loss can be noisier in sparse multi-agent outcomes.
- The auxiliary win-value head is not the PPO critic itself.
- FLG's histogram loss likely gave better calibrated uncertainty and stability.

### 16. Inference Policy Mode: FLG Argmax vs This Repo's Stochastic Recommendation

FLG used argmax in 4p and deterministic rollout-search-selected actions in 2p. This repo's checkpoint metadata recommends `stochastic`, and `RECOMMENDATION.md` notes deterministic V3.1 no-op collapse risk.

Pros of this repo's stochastic mode:

- Avoids deterministic launch-threshold brittleness.
- Maintains exploration-like diversity in evaluation if rules allow stochastic submissions.
- Can produce active launches even when argmax is conservative.

Cons:

- Less reproducible and harder to debug.
- Public/private leaderboard variance can increase.
- FLG's deterministic/argmax story is cleaner for deployment.

### 17. Runtime Search: FLG Narrow 2p Greedy 2-Step vs This Repo's Optional Candidate/Rollout Search

FLG's best search was greedy 2-step in 2p against opponent argmax, after trying CFR. This repo has an advanced template that can generate candidates, roll them out in Rust, and score with policy, learned value, or heuristic evaluator. But the final training scripts themselves are training scripts, not necessarily final inference-search proof.

Pros of this repo's search tooling:

- More flexible: rule candidates, learned-value scores, heuristic scores, rollout aggregates, 2p/4p configs.
- Rust handles physics/lookahead, reducing Python overhead.
- Can compare policy candidates and rule-agent candidates.

Cons:

- More complicated than FLG's narrow two-step decision rule.
- It risks overfitting to heuristic evaluators or candidate generators.
- If the final submitted path did not consistently use the search, it is infrastructure rather than final strength.

### 18. 4p Search: FLG Found It Weak On Leaderboard; This Repo Kept 4p Search/Training Hooks

FLG says 4p search gave local gains but weaker LB results. This repo kept 4p-specific runtime-search config and a dedicated `train_v3_4_bc_4p.py` lane with 4p-heavy phases and opponents.

Pros of this repo's persistence:

- It directly attacks the known 4p weakness.
- 4p-specific training lets the model see weaker-agent and coalition-like dynamics.
- Candidate/rule-agent evaluators can cover cases the neural policy misses.

Cons:

- 4p local search is very easy to overfit.
- Joint action space and opponent modeling remain hard.
- More knobs means more chances for false local improvements.

### 19. Feature Engineering Location: C++ Forward Prediction vs Rust Observation/Compiler/Eval Stack

FLG's feature engineering lived inside a C++ extension and forward-predicted action outcomes. This repo puts feature engineering in Rust env V3: observation blocks, target masks, target capture cost LUT, fleet ETA tables, vulnerability, expansion candidates, and heuristic eval.

Pros of this repo's Rust feature stack:

- Fast, type-safe, and shared by training, inference, tests, and packaging.
- Richer than just policy input: it supports masks, action compilation, curriculum snapshots, and search.
- The exact-cost LUT and target mask reduce wasted action learning.

Cons:

- Large native feature surface increases parity/test burden.
- More hand-built features may reduce generality.
- Bugs in Rust observation features can silently bias training.

### 20. Environment Reimplementation: C++ vs Rust/PyO3

FLG reimplemented the environment in C++ for training. This repo reimplemented in Rust/PyO3 and documents vectorized Python bindings.

Pros of this repo's Rust choice:

- Strong safety and testability.
- PyO3/Numpy integration supports zero-copy style batched contracts.
- Existing tests cover dynamics, observation/action parity, packaging, and submission paths.

Cons:

- Rust/PyO3 build and packaging can be trickier on Kaggle than plain Python.
- Native extension parity becomes an ongoing cost.
- FLG's C++/pybind route may be more familiar to some ML workflows.

### 21. Training Throughput Strategy: Async Workers vs Vectorized Native Batch

FLG used multiple async rollout actors and queues. This repo uses large vectorized env batches, mixed env wrappers, and native seated step compilation.

Pros of this repo's approach:

- Simpler process model.
- High throughput with fewer moving parts.
- Easier to run inside a single training script.

Cons:

- Less flexible than independent rollout actor processes.
- Large batches can be memory-heavy.
- Async league workers can refresh opponents/weights more fluidly.

### 22. Initialization: Teacher KL Transfer vs BC Checkpoint Loading

FLG trained a smaller dense-reward model and transferred to a larger transformer with teacher KL. This repo loads BC/RL checkpoints, has BC training scripts, and uses promoted models, but no clear teacher-KL distillation path in the final scripts.

Pros of this repo's approach:

- Simpler: load weights and continue PPO.
- Uses real winner/replay behavior rather than only a smaller teacher.
- Fits iterative hackathon workflow.

Cons:

- KL transfer can preserve behavior more smoothly when changing architecture.
- BC may imitate flawed datasets or previous agents.
- Continuing PPO from many checkpoints can become checkpoint archaeology.

### 23. Model Selection: SWA vs Many Checkpoints/Promotion

FLG used SWA of five checkpoints and selected via tournaments. This repo produces many periodic checkpoints and feeds selected checkpoints into promoted-model pools. I did not find evidence that the final scripts do SWA.

Pros of this repo's approach:

- Many checkpoints provide a rich league/promotion source.
- Easy to revive earlier stronger or more diverse behaviors.
- Metadata records phase, opponent, entropy, state curriculum, and horizon configuration.

Cons:

- No SWA means less smoothing of training noise.
- Manually selecting promoted checkpoints can overfit local eval.
- More storage and naming complexity.

### 24. Compute Target: Single 3090/A100 Story vs A100-Specific Script And Local Continuation

FLG describes local RTX 3090 plus rented 1xA100. This repo has a dedicated A100 script and A100 checkpoint directory, then normal scripts continue from A100 checkpoints.

Pros of this repo's approach:

- Clear separation between high-throughput A100 phase and smaller continuation scripts.
- A100 settings are scaled: 720 envs, batch 10240, 250M steps/gen.
- Later `train_v3_4_bc.py` can sample many A100 checkpoints as promoted opponents.

Cons:

- It creates a split between training scripts that must stay behaviorally compatible.
- Metadata source labels still say `python_version/train_v3.py` in some A100 checkpoint metadata, which is confusing.
- Scaling settings may not transfer cleanly back to smaller runs.

### 25. 2p Emphasis: FLG Separate 2p Search Model vs This Repo A100 95 Percent 2p Mix

FLG had a separate 2p model and a 2p-only search boost. This repo's final A100 lane sets `p_2p=0.95`, then `TUNING.md` records a `final_2p_` continuation from an A100 checkpoint with state curriculum fraction 0.15 and horizon full probability 0.4.

Pros of this repo's approach:

- Strongly focuses compute on the scoring mode if 2p mattered most.
- Keeps a little 4p exposure instead of fully forgetting 4p.
- Allows final 2p specialization without abandoning the shared model lineage.

Cons:

- 4p quality can drift.
- Mixed-model capacity is still shared.
- FLG's separate model plus 2p-only inference search is cleaner.

### 26. 4p Training: FLG League Stabilization vs This Repo Dedicated 4p Script

FLG used league play only in 4p to stabilize. This repo has `train_v3_4_bc_4p.py`, with 4p-focused phases, rule/checkpoint pools, and command history showing early4p runs.

Pros of this repo's 4p script:

- Directly addresses mode-specific weakness.
- Can use lower or zero `p_2p` and 4p-specific horizons.
- Can continue from 4p winner BC checkpoints.

Cons:

- More scripts mean more configuration divergence.
- A 4p policy trained in isolation may not align with mixed-policy packaging.
- FLG's dedicated 4p model avoids shared-script confusion.

### 27. Dense Auxiliary Reward: FLG Used It Only For Bootstrap; This Repo Kept Shaping In Final

FLG used dense capture reward in the small early model, then final reward was outcome-only. This repo uses shaping beta in final phase schedules, e.g. A100 phase beta 0.08 then 0.01.

Pros of this repo's final shaping:

- Keeps learning signal alive in shorter horizon training.
- Helps with capture/production mechanics.
- Useful under limited final-run time.

Cons:

- Proxy objective may remain in final behavior.
- Hard to compare to outcome-only leaderboard performance.
- FLG's final system likely avoided reward-hacking late in training.

### 28. Horizon Terminal Evaluator: Unique To This Repo

This repo can cut episodes early and add terminal estimates from heuristic, NN, mean/min/max blends. FLG did not describe this.

Pros:

- Saves compute.
- Enables phase-specific opening/midgame training.
- Lets the learned policy benefit from an external value estimator.

Cons:

- Terminal evaluator quality becomes a hidden training target.
- Evaluation mismatch if actual games continue differently.
- More moving parts than FLG's rollout-to-outcome method.

### 29. Target Masking: More Explicit In This Repo

This repo has V3.1 target masks built in Rust, including sun-crossing prevention and active-slot masking. FLG likely had legal move handling in forward prediction, but the writeup focuses on edge features rather than masks.

Pros:

- Prevents impossible launches from wasting PPO signal.
- Shrinks the action space.
- Helps deterministic and stochastic policies avoid invalid paths.

Cons:

- Mask bugs can remove valid tactics.
- Mask dependence can hide policy weakness.
- Earlier repo notes show invalid/sun-crossing issues were a major debugging theme.

### 30. Board/Expansion Candidate Tokens: Unique To This Repo

V3 observation includes player, quadrant, board spec, and expansion-candidate tokens. FLG's model used planets plus edge features, not explicit expansion-candidate tokens.

Pros:

- Gives the smaller model ready-made strategic hints.
- Helps policy quickly identify high-ROI targets.
- Supports hackathon speed.

Cons:

- More handcrafted and less pure.
- Candidate heuristics may cap creativity.
- Requires maintaining feature definitions as rules evolve.

### 31. Absolute No-Op Handling: This Repo Has Known Calibration Risk

FLG reports deterministic argmax works for 4p. This repo metadata recommends stochastic, and local review notes say deterministic V3.1 can collapse to no-op.

Pros of this repo's current handling:

- Stochastic mode sidesteps the worst argmax threshold failure.
- The problem is documented and surfaced in metadata.

Cons:

- This is a direct deployment weakness relative to FLG.
- Stochastic dependency makes local eval noisier.
- It suggests launch/no-op head calibration needs more work.

### 32. Inference Search Candidate Sources: FLG Policy Samples vs This Repo Policy + Rule Candidates

FLG sampled actions from agent/opponent policy for search. This repo's advanced path can include policy candidates, candidate model logits, and rule-agent candidates.

Pros:

- More diverse candidate set.
- Can inject known strong rule-agent moves.
- Useful if policy misses tactical plans.

Cons:

- Candidate quality is bounded by generators.
- Search may select "rule-ish" actions the policy itself cannot learn.
- Harder to attribute final strength to the neural model.

### 33. CFR: Tried By FLG, Not Central Here

FLG tried CFR over restricted one-step matrix games before switching to greedy 2-step rollouts. This repo's visible search path is MCTS/candidate rollout/value selection, not CFR matrix-game solving.

Pros of this repo's non-CFR path:

- Simpler implementation.
- Works with more candidate/evaluator types.
- Easier to extend to 4p heuristics.

Cons:

- Less game-theoretically grounded in 2p zero-sum.
- May overfit to a single assumed opponent response.
- FLG's CFR experiment, even if weaker, gave useful validation of opponent-response uncertainty.

### 34. 4p Opponent Identity In Value Net

FLG notes 4p value predictions were noisy and suggests passing agent ids to the value net. This repo has relative player tokens and owner/player relation embeddings, but the final value head is still a generic scalar critic; auxiliary win-value is separate.

Pros:

- Relation/player tokens can give the critic more 4p context than a pure planet list.
- The self-pool can expose the model to opponent variety.

Cons:

- If opponent identity/skill is not explicit enough, 4p value remains noisy.
- Mixed rule/model pools make value targets heterogeneous.
- FLG's warning applies directly here.

### 35. Competition/VM Concerns

FLG comments on compute race and unpredictable inference VMs. This repo's final approach is compute-heavy and native-extension-heavy, so those concerns apply strongly.

Pros of this repo's native approach:

- Native Rust can be very fast when packaging works.
- Training throughput is high enough for large A100 runs.

Cons:

- Native wheel packaging and VM performance variance are real risk.
- Runtime search or Rust-heavy inference can hit Kaggle timing cliffs.
- Compute-heavy training can make reproduction hard.

## Point-By-Point Coverage Of FLG's Writeup

| FLG point | This repo status | Notes |
|---|---|---|
| End-to-end RL | Similar but not identical | Final path is PPO/RL, but BC-initialized and heavily shaped/scaffolded. |
| Self-play | Similar | `self_pool`, latest/promoted checkpoints, and checkpoint opponents. |
| League play | Similar in spirit | Broader and more ad hoc than FLG's fixed previous-agent league. |
| 4-player variant | Similar | Mixed and dedicated 4p training exist. |
| Separate 2p and 4p models | Different | This repo mostly uses mixed/shared policy plus 4p-specific script, not clean separate final models. |
| 2.5M transformer | Similar class, different size | This repo defaults to smaller 128-dim, 4-head, 2-layer final script config. |
| Custom edge attention | Different | This repo uses standard transformer + target dot-product heads and engineered edge-like features. |
| 2p inference 2-step rollout search | Different/similar | Search tooling exists but is broader candidate/MCTS/value search; final training scripts do not themselves prove the same 2-step policy. |
| Heavy feature engineering in native extension | Very similar | Rust V3 feature/caching stack is extensive. |
| Forward prediction of each action | Similar but different | This repo computes target masks, exact/future capture cost, ETA, expansion candidates; not the exact same per-action ownership-prediction scheme. |
| Env reimplementation in native code | Very similar | Rust/PyO3 instead of C++/pybind. |
| Multiple fleet-share sizes | Similar historically, final simplified | V3 buckets exist; V3.1 final action is launch+target/all-ships. |
| Agent only used 100 percent sends | Similar final outcome | V3.1 full-send design mirrors this empirical conclusion. |
| Small dense-reward bootstrap then transfer | Different | This repo uses BC checkpoints and PPO continuation, not clear teacher-KL transfer. |
| No absolute positions | Partly different | Seat-canonical and relative, but still coordinate/board-feature heavy. |
| No player ids | Partly similar | Uses relative owner/player relation embeddings rather than absolute ids, but player tokens exist. |
| Only planets input | Partly similar | No fleet tokens, but V3 adds player/quadrant/board/expansion/global tokens. |
| Fleets handled via arrival buckets | Similar intent, different implementation | Native fleet ETA/threat summaries instead of FLG's 23 arrival buckets. |
| Transformer 4 layers, dim 256, 8 heads | Different | Final script defaults are smaller. |
| GELU/LayerNorm | Partly different | PyTorch TransformerEncoderLayer with norm-first; action MLPs use ReLU. |
| NxN MLP policy head | Similar shape | Per-source target score matrix, but implemented as query/key attention plus launch head. |
| Edge vector concat in policy head | Different | No explicit `concat(src,target,edge)` head in final policy. |
| Noop extra output | Similar | Launch/no-op categorical per source. |
| Single action selection per actor | Different | This repo can act per source slot. |
| CLS-style value token | Similar | Transformer has CLS/global/critic pooled features. |
| Gaussian histogram value loss | Different | Scalar critic plus optional sigmoid win-value head. |
| Async PPO + GAE | Partly similar | PPO+GAE, but vectorized/synchronous local SB4 style. |
| Gamma .999 2p, 1.0 4p | Partly similar | Final scripts use `GAMMA = 1`. |
| Lambda .9-.98 | Similar | Final PPO uses `gae_lambda=0.95`. |
| Batch size 1024 | Different | Normal scripts default 2048; A100 defaults 10240. |
| LR 1e-6..3e-5 | Similar | Final defaults 2e-6/4e-6, inside that order of magnitude. |
| PPO eps 0.2 | Same | Final scripts default `clip_range=0.2`. |
| Light weight decay | Unclear/different | Not prominent in final scripts. |
| Value coef .1-.3 | Different | Final scripts default `vf_coef=0.5`. |
| Entropy coef 2e-3 | Similar | Final phases use around 0.0005-0.0016, with schedules. |
| Single PPO pass | Similar-ish | Normal/4p scripts default 1 epoch; A100 defaults 2 epochs. |
| EMA advantage normalization | Unclear/not central | Local SB4 normalizes advantages, but no clear EMA match. |
| Joint action PPO clipping | Different/unclear | Local SB4 sums log-probs; not FLG's explicitly described joint clipping design. |
| Two rollout actors, queues | Different | This repo uses vectorized Rust env batches. |
| CPU-bound 800-2000 SPS | Different scale | README claims ~200k env-steps/sec on example benchmark; final A100 uses 720 envs. |
| SWA of 5 checkpoints | Different | No evidence of SWA in final scripts. |
| All-against-all tournaments | Similar in ecosystem | Evaluation/tournament tools and promoted pools exist; final selection appears checkpoint/pool-driven. |
| Local 3090 then rented A100 | Similar compute theme | This repo has explicit A100 training script and A100 checkpoint directory. |
| PyTorch RL from scratch | Different | PyTorch model, but PPO loop via local SB4 fork. |
| 4p argmax inference | Different | Repo metadata recommends stochastic for V3.1. |
| 2p CFR tried | Different | Not central here. |
| 2p greedy 2-step rollout best | Similar idea, different implementation | Runtime search can do candidate rollouts, but not the same narrow algorithm. |
| Monte Carlo CFR too costly | Similar concern | Runtime search has compute/timing risk. |
| Relative inputs massive gain | Similar lesson adopted | Seat canonicalization and relation embeddings are major design choices. |
| Gaussian histogram helped | Different | This repo did not adopt it in final PPO critic. |
| Early termination won games | Different | This repo uses horizon truncation/terminal evaluators, not the same 95 percent ships/all planets rule. |
| League stabilized 4p | Similar | 4p script and broad pools address same issue. |
| Forward prediction heavy features helped | Similar | Native forward/timing features are central. |
| Less than 100 percent firing did not work | Similar final result | V3.1 full-send aligns with this. |
| More compute would help | Similar | A100 script and huge checkpoint set support this. |
| 4p weak around weak opponents | Similar risk | This repo uses rule pools/4p scripts because that risk exists. |
| 4p value noisy | Similar risk | Scalar critic plus mixed pools may also be noisy. |
| 4p search local gains but weaker LB | Similar risk | This repo's search/eval tooling should be treated cautiously for 4p. |

## What FLG Did That This Repo Should Most Consider Copying

1. Edge-conditioned attention.
   - The repo already computes the right ingredients: ETA, target mask, capture cost, owner relation, future cost. The missing step is making pairwise source-target edge features first-class inside the policy/attention layers rather than only as token features or masks.

2. Gaussian histogram value head.
   - The scalar critic and auxiliary sigmoid win-value head are serviceable, but FLG's stability note is compelling. A distributional value head could help long-horizon and 4p uncertainty.

3. Cleaner 2p/4p specialization.
   - The final A100 lane is 95 percent 2p. That is almost an argument for a separate 2p policy. A clean 4p-specific model can avoid being dragged by 2p optimization.

4. Deterministic inference calibration.
   - FLG's argmax/search deployment is cleaner. This repo's stochastic recommendation is practical but fragile. Calibrating launch/no-op decisions would be high leverage.

5. Explicit early-win termination.
   - The repo has horizon truncation, but FLG's "clearly won game" termination is lower-bias. It could save training compute without replacing real terminal outcomes with heuristic values.

6. Tighter model-selection story.
   - This repo has many checkpoints and pools. SWA plus standardized all-against-all or Glicko gates could make promotion less ad hoc.

## What This Repo Did That FLG Did Not Emphasize

1. State-start curriculum.
   - This is a meaningful independent idea. It did not clearly dominate at smoke scale, but it is a serious way to spend samples on hard states.

2. Extensive target masking.
   - V3.1 target mask and sun-cross prevention reduce invalid exploration and are a good engineering choice.

3. Rich opponent archetype pools.
   - The repo does not rely only on old self-play agents; it includes rule agents and producer variants. This is useful under low compute or when facing known public strategies.

4. Horizon terminal evaluators.
   - Risky, but useful for phase training and compute control.

5. V3.1 action simplification.
   - Removing ship buckets matches FLG's empirical "less than 100 percent did not help" result and directly reduces PPO action-space pain.

## Practical Takeaways For This Codebase

Highest confidence:

- Keep the Rust feature/mask stack. It is one of the clearest similarities to FLG's winning path.
- Keep relative/seat-canonical observations. Both systems independently arrived there.
- Treat 2p and 4p as separate evaluation problems. The mixed score is dangerous.
- Keep V3.1 full-send unless there is strong evidence partial sends help; FLG's failure there supports this repo's simplification.

Medium confidence:

- Add an edge-feature-conditioned action head before growing model size. The repo already computes enough source-target facts; the policy just does not consume them as explicitly as FLG's.
- Test a distributional value head or win-probability histogram loss.
- Add explicit won-game early termination separate from horizon training.
- Use A100-style scaling only after small phase settings are validated; the A100 script is expensive enough that bad knobs are costly.

Lower confidence but worth tracking:

- Revisit deterministic inference only after launch/no-op calibration; current stochastic recommendation is understandable.
- Use search selectively. FLG got real 2p gains but found 4p search unreliable, so this repo's 4p search should require very strong held-out proof.
- State curriculum needs larger proof than smoke ablations. Its best smoke variant was positive, but many variants regressed.

## Bottom Line

This repo did many of the same important things FLG did: native fast env, relative/canonical inputs, planet-centric transformer, PPO, opponent pools, future/timing features, 2p/4p awareness, and search/eval infrastructure.

The biggest missed FLG ideas are custom edge attention, distributional value learning, cleaner separated 2p/4p final policies, deterministic inference calibration, and low-bias early termination. The biggest original strengths here are the Rust V3.1 stack, state curriculum, extensive masks, broad opponent pools, and pragmatic BC/PPO continuation.

If I had to condense the strategic lesson: FLG made the neural policy itself more relational and cleaner; this repo made the training environment around the policy richer. The next jump probably comes from moving some of this repo's rich source-target engineering into the neural architecture itself.
