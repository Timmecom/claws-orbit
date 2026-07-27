# Claws Orbit Solution Writeup

I finished in the top 3% out of 4,700+ competitors. This writeup describes the solution that led to the final submission in `submissions/final_1.tar.gz`, how it evolved, what the final architecture actually did at inference time, and what I would change after studying stronger writeups such as FLG and Ender.

## Short Version

My final agent was a hybrid learned-policy plus search system:

- a Rust/PyO3 reimplementation of the game environment for fast training, parity checks, feature construction, action compilation, and runtime search;
- a V3.1 planet-centric transformer policy trained from replay behavior cloning and PPO self-play;
- separate packaged 2-player and 4-player policy weights;
- a small candidate policy for 2-player inference;
- rule-agent candidate generation, mainly producer-style candidates;
- short Rust rollouts against `producer_conservative`;
- a calibrated logistic heuristic evaluator, packaged as `heuristic_profile.json`, to choose among candidate actions.

The most important design choice was to stop treating the neural policy as the whole solution. The policy was good at proposing plausible launches. The Rust search/evaluator stack was better at asking, "which of these few plausible plans is robust after the next 15 ticks?"

## Competition Context

Orbit Wars is a long-horizon multi-agent strategy game. A policy has to decide when to expand, when to attack, how much production to prioritize, how to avoid wasting fleets into the sun or dead targets, and how to survive both 2-player duels and 4-player free-for-alls.

The hard parts are not isolated tactics. The hard parts are:

- timing: launches arrive many ticks later, while planets move;
- geometry: sun crossings and orbiting planets can invalidate obvious-looking moves;
- credit assignment: a good move may look bad for several turns before paying off;
- multi-agent non-stationarity: the opponent distribution changes as your agent improves;
- mode conflict: 2p and 4p reward different risk profiles;
- inference budget: a strong planner can be too slow for the competition VM.

My solution evolved around those constraints. I built tools to make the game fast and inspectable, then layered learning and search on top.

## Development Trajectory

The git history shows a fairly clean arc, even though the repo itself became a large workbench.

1. **Baseline and parity**

   The first major stage was getting a faithful local environment and training loop. The Rust environment became the source of truth for high-throughput simulation. The README records a fixed training contract with `OBS_DIM=2929`, `ACTION_DIM=132`, `MAX_PLANETS=44`, `PLANET_FEATS=33`, and `GLOBAL_FEATS=25`. Tests covered generation, dynamics, comet paths, packaged action parity, observation parity, player-count inference, and native arena execution.

2. **V2 and early RL**

   Early training used simpler action spaces and SB3/SB4-style PPO. This produced useful checkpoints, but the policy/action interface had recurring invalid-action problems and brittle deterministic behavior.

3. **V3 and V3.1 action redesign**

   V3 exposed launch mode, target, and ship amount per source. Diagnostics showed that a large fraction of invalid launches came from bad amount/mode choices. V3.1 simplified this: the learned action became binary launch/no-op plus target choice per source. A launch compiled to a full source-percent send. This was less expressive, but much easier to train and much more stable.

4. **Offline replay extraction and behavior cloning**

   The offline pipeline turned replay JSON into seat-canonical V3.1 action labels. Target labels were recovered by tracing launched fleets to their actual destination rather than by matching angles, because collinear targets can share similar bearings. This produced BC checkpoints such as `bc_v31_full.pt` and 4p-specific winners-only checkpoints. The final policy architecture matches these BC checkpoints: `d_model=128`, `nhead=4`, `num_layers=2`, dropout `0.0`.

5. **Rule agents and search agents**

   I built several rule-agent families around producer-style logic: expansion, pressure, conservative play, coordinated attacks, phalanx-like reserves, and rollout-improved search producers. These served three roles: direct baselines, training opponents, and inference-time candidate generators.

6. **State curriculum and horizon training**

   I experimented with restoring high-signal states from a curriculum buffer instead of always starting from the opening. The smoke ablation was mixed, with `frac_020` the strongest small-scale result, but the idea remained useful in later training. I also trained with episode horizon windows and terminal evaluators, especially for opening and midgame phases.

7. **A100 continuation and final packaging**

   The late run centered on `state_curri_3_early120_a100_`, with metadata showing V3.1 space, mixed 2p/4p training, `p_2p` heavily biased toward 2p in late phases, entropy annealing, state curriculum, and horizon windows such as 150 to 200 ticks with 20% full-game probability. The final submission archive then packaged two neural policies, a candidate policy, the Rust extension, the SB4 shim, and the calibrated heuristic profile.

## Final Submission Contents

`submissions/final_1.tar.gz` contained:

- `main.py`
- `policy.pth`
- `policy_4p.pth`
- `candidate_policy_0.pth`
- `heuristic_profile.json`
- `orbit_wars_rs/orbit_wars_rs.cpython-311-x86_64-linux-gnu.so`
- vendored `sb4/`, `gymnasium/`, and `envs/` support files

The final `main.py` is the best description of what actually shipped:

- `V3_1_MODE = True`
- 2p policy kwargs: 2 transformer layers, 128 hidden size, 4 heads
- 4p policy kwargs: same architecture
- one 2p candidate policy
- no 4p candidate neural policy
- 2p candidates: 3
- 4p candidates: 2
- rollout horizon: 15
- rollout opponent: `producer_conservative`
- rollout aggregate: `min`
- candidate rule agent: `producer`
- evaluator: `heu`
- learned value disabled at inference: `USE_LEARNED_VALUE = False`

So the final action pipeline was:

```text
Kaggle obs
  -> Rust reconstructs canonical V3.1 observation and target mask
  -> transformer policy proposes launch/target logits
  -> candidate policy and rule agent add extra candidate action rows
  -> Rust simulates candidate outcomes for a short horizon
  -> calibrated heuristic scores immediate and rollout states
  -> best candidate is selected with a small margin rule
  -> Rust compiles V3.1 action row into low-level launch commands
```

This is important: the final submission did not simply sample a PPO policy. It used the learned policy as a proposal distribution inside a small, fast planner.

## Environment and Parity

The Rust environment was one of the biggest enablers.

It handled:

- vectorized simulation for training;
- planet generation and comet mechanics;
- movement, production, combat, and termination;
- observation construction;
- target masks;
- V3/V3.1 action compilation;
- rule-agent rollouts;
- candidate-observation generation for search;
- debug APIs used by tests and packaging.

This mattered because Orbit Wars has many tiny implementation traps. If training uses one interpretation and Kaggle inference uses another, the policy learns ghosts. I invested heavily in parity tests between local Python, Rust, arena, packaged submission code, and Kaggle-style adapters. That work was not glamorous, but it kept later experiments from collapsing under invisible mismatches.

The other advantage was speed. Once the Rust environment was stable, I could run large vectorized PPO training and candidate rollouts that would have been impractical in pure Python.

## Observation Design

The policy was planet-centric, but not planet-only.

The observation was seat-canonical: each player sees the game from a consistent relative perspective. That reduced the burden of learning absolute player identities or fixed-board quirks.

The V3/V3.1 observation included:

- owned planet slots;
- enemy or neutral planet slots;
- global state features;
- target masks;
- player-summary information;
- quadrant and board-shape summaries;
- expansion and timing features;
- route and threat features computed by Rust caches.

The model was smaller than the top reference systems, so these engineered features mattered. Instead of asking the transformer to infer all tactical geometry from raw coordinates, I exposed high-value summaries such as inbound pressure, targetability, ETA-like facts, vulnerability, expansion candidates, and production/control balance.

The downside is that this made the system less elegant and harder to ablate. The model was not learning from a minimal game representation. It was learning inside a large engineered scaffold.

## Action Space

The final action space was V3.1:

```text
for each source planet slot:
  launch: no-op or launch
  target: one of 88 target slots
```

When launch was selected, the compiler mapped it to a full source-percent send. Earlier versions supported richer amount choices, but this created invalid-action and credit-assignment problems. The simplification was a practical win.

Why full sends?

- Smaller action space.
- Less invalid amount selection.
- Easier PPO optimization.
- Stronger match with observed gameplay, where tiny partial sends are often absorbed or too slow.
- Cleaner inference-time candidate generation.

The cost was expressiveness. The final neural policy could not split one source across multiple targets in the same turn, could not choose exact-cost attacks, and could overcommit. Some rule agents could represent those ideas, but the final learned policy itself could not.

## Neural Architecture

The shipped policy used a compact transformer:

- `d_model=128`
- `nhead=4`
- `num_layers=2`
- `dropout=0.0`
- no relation target keys
- no explicit source-conditioned target head
- no reachability summary injection

The policy produced per-source launch logits and target logits. It also had a value head for PPO training, but the final submission selected actions using the heuristic evaluator rather than a learned value head.

This architecture was intentionally modest. Bigger models were tempting, but inference budget, training stability, and packaging risk mattered. The final model was fast enough to sit inside a candidate-search wrapper.

## Training

Training had four main ingredients.

### 1. Behavior Cloning

The offline replay pipeline produced V3.1 launch and target labels from replays. The BC checkpoints gave PPO a competent starting point.

Example metadata:

- `bc_v31_full.pt`: epoch 56, V3.1, validation launch loss about `0.159`, validation target loss about `1.193`.
- `bc_v31_4p_winners_newboard.pt`: winners-only, 4p, max step 150, validation launch loss about `0.292`, validation target loss about `0.960`.

BC was valuable because random exploration in this game is extremely inefficient. It taught the policy basic launch timing and targeting before expensive self-play.

### 2. PPO Self-Play and Opponent Pools

PPO training used the local SB4 fork with GAE, clipped PPO, entropy schedules, and checkpoint loading. Opponents came from a mixed pool:

- latest self checkpoints;
- promoted checkpoints;
- older V2/V3 checkpoints bridged into the V3 interface;
- Rust rule agents such as producer-style agents;
- 2p and 4p-specific checkpoint sets.

The late A100 metadata shows the final lane as V3.1, mixed 2p/4p, "Grinding Phase V", entropy around `0.0013` with cosine decay, and state curriculum enabled.

### 3. State-Set Curriculum

State curriculum restored some rollouts from buffered game states rather than always starting fresh. The goal was to spend more training samples on midgame and endgame positions where decisions matter.

This was useful but dangerous. The ablation summary showed mixed small-scale results: many variants regressed, while `frac_020` was the best smoke-scale result. In the final A100-style metadata, state curriculum was enabled with a smaller fraction such as `0.05`.

The lesson was that state curriculum should be treated as a sampling tool, not as a guaranteed improvement. It can help the model see hard states, but it can also distort the true opening-to-endgame distribution.

### 4. Horizon Training and Terminal Evaluators

Full games are long, so I trained some phases with horizon cutoffs. For example, final A100 metadata recorded a horizon window of 150 to 200 with 20% full-game probability. Other tuning notes show opening-focused windows such as 40 to 90 or 75 to 125, sometimes with a heuristic terminal evaluator.

This helped focus training on openings and midgames, but it introduced evaluator bias. If the terminal evaluator is wrong, the policy learns the evaluator's preferences rather than the true outcome. I kept full-game probability in the mix to reduce that mismatch.

## Runtime Search and Heuristic Evaluation

The final inference wrapper used a small search, not a massive tree.

For each turn it generated a tiny candidate set:

- the primary policy action;
- candidate-policy action in 2p;
- producer rule-agent candidate;
- policy-sampled or perturbed candidates when needed.

Each candidate was stepped forward in Rust. The rollout continued for 15 ticks against `producer_conservative`, then the resulting state was scored. The final evaluator was a calibrated logistic model over advanced heuristic features.

The heuristic profile had features grouped around:

- material and ship share;
- production economy;
- planet control;
- active fleets;
- combat quality;
- defense and earliest loss;
- V3 enemy hit and reinforcement pressure;
- spatial quadrant balance;
- initiative;
- safe drain;
- ETA advantage;
- fork and counterplay value;
- quiet no-op slope and drawdown;
- endgame leadership;
- 4p no-second-place discount.

The profile was trained on about 2.4M training rows and 256k validation rows, with validation AUC around `0.966` and validation log loss around `0.223` in the packaged `heuristic_profile.json`.

This evaluator was not perfect, but it had two big advantages:

- it was inspectable;
- it was stable and fast enough for runtime candidate selection.

The final wrapper used `ROLLOUT_AGGREGATE = "min"`, which made selection conservative across rollout continuations. That matched the goal: do not pick a flashy candidate if it collapses under a plausible opponent response.

## What Worked

The highest-impact pieces were:

1. **Rust parity and speed**

   A fast simulator made everything else possible. It also reduced the chance that training and Kaggle inference disagreed.

2. **V3.1 action simplification**

   Removing the amount-selection head solved a major invalid-action problem. It gave up some tactics, but the policy became much easier to train.

3. **Seat-canonical observations**

   Relative perspective was essential. The model should not have to relearn the game separately for every seat.

4. **Behavior cloning before PPO**

   BC gave the model a useful prior over launching and targeting. PPO could then refine instead of discovering the game from scratch.

5. **Opponent diversity**

   Training only against one opponent type was brittle. Mixing checkpoints and rule agents made the policy less narrow.

6. **Tiny runtime search**

   A small candidate set plus a good evaluator was more reliable than trusting the raw policy logits. Most turns did not need a huge planner; they needed a few good options and a robust way to reject traps.

7. **Separate 4p policy in packaging**

   4p behaves differently enough that a dedicated policy helped. The final archive shipped `policy_4p.pth`, not only a shared 2p model.

## What Did Not Work As Well

1. **Overly rich action spaces**

   Early V3 amount choices created invalid-action failure modes and noisy PPO gradients. In theory, partial sends are useful. In practice, they were not worth the training instability under time pressure.

2. **Deterministic policy behavior**

   V3.1 stochastic policies could play well while deterministic argmax could collapse toward no-op because launch probability often sat just below the no-op probability. The final submission avoided relying purely on deterministic argmax by using candidate search, but this remained a real weakness.

3. **Rule-only tuning**

   The tuning log shows many heuristic constants that produced little or no improvement. Hand-tuning can find local gains, but it quickly becomes low-signal unless backed by broad evaluation.

4. **State curriculum at small scale**

   Some variants helped, many hurt. It was not a plug-and-play improvement. It needed careful fractions, warmup, and fresh-start validation.

5. **Learned value at inference**

   I built win-value tooling, but the final archive used the heuristic evaluator instead. The learned value path was promising, but the heuristic profile was more reliable for the final packaged search.

6. **Configuration sprawl**

   The repo accumulated many scripts, phases, checkpoints, and packaging modes. This helped exploration, but made final reproducibility harder than it should have been.

## Lessons From FLG and Ender

After reading and comparing the stronger sample writeups, I think the biggest remaining gap was not "more code". It was where the complexity lived.

My solution put a lot of intelligence around the neural policy: engineered observations, rule candidates, heuristic rollout scoring, opponent pools, and horizon training. FLG and Ender put more intelligence inside the learned policy itself.

The highest-value ideas I would copy are:

### 1. Edge-aware or source-target-aware action heads

The final policy scored targets mostly from token embeddings and masks. FLG-style edge attention or an explicit source-target MLP could feed ETA, capture cost, sun tax, source vulnerability, and target projected garrison directly into the action head.

This is probably the biggest architecture upgrade. The Rust engine already computes many of these facts. The model just did not consume them as first-class pairwise features.

### 2. Sequential micro-step actions

Ender's micro-step process lets the policy launch, update the observation with that virtual fleet, then decide whether to launch again. My V3.1 policy chose all source actions from one pre-launch observation.

That is faster and simpler, but it weakens same-turn coordination. A future version should test a capped micro-step mode, maybe 4 to 8 launches, before going all the way to a large action tree.

### 3. Explicit future bins

Ender's incoming and future owner/garrison bins expose timing more cleanly than many scalar threat summaries. My features included ETA, vulnerability, pressure, and capture-cost concepts, but they compressed time heavily.

Adding 12 or 24 per-planet future bins under no-new-action projection could improve attack timing and defense.

### 4. Distributional or calibrated value learning

FLG's distributional value head and Ender's value/search framing both point to a weakness in my final stack: the PPO critic and inference evaluator were separate. A better value model could reduce reliance on the handcrafted heuristic.

### 5. Cleaner 2p and 4p specialization

My late training leaned strongly 2p while still retaining some 4p exposure, and the package shipped a 4p policy. But this was still less clean than fully separate training/evaluation pipelines with mode-specific action calibration and search settings.

### 6. Deterministic calibration

A submission should not depend on fragile sampling behavior or a wrapper rescuing no-op-biased logits. Launch/no-op calibration deserved to be a first-class metric much earlier.

### 7. Stronger model selection

I had many checkpoints and local tournament tools. What I wanted in hindsight was a stricter promotion system: held-out opponent suites, standardized Glicko/Elo gates, and perhaps SWA/checkpoint averaging for final stability.

### 8. Lower-bias early termination

My horizon terminal evaluators were useful but biased. FLG's idea of terminating only clearly decided games is lower-risk because it saves compute without replacing real future play with a heuristic estimate.

## What I Would Build Next

If I continued from this codebase, I would prioritize:

1. Add an explicit source-target feature head using Rust route facts.
2. Train separate late-stage 2p and 4p policies.
3. Add future owner/garrison bins to the observation.
4. Make launch/no-op calibration part of every checkpoint report.
5. Replace final heuristic-only search scoring with a blend of heuristic and learned calibrated value.
6. Test a small sequential micro-step action mode.
7. Standardize model promotion and final selection.
8. Reduce repo sprawl into one reproducible final training recipe.

The shortest path to another jump is probably not a larger transformer by itself. It is moving the source-target geometry and timing knowledge from the Rust evaluator into the neural action head.

## Closing Reflection

The final solution was not the cleanest possible Orbit Wars agent. It was a pragmatic competition system: fast native simulation, careful parity, BC warm starts, PPO continuation, engineered observations, rule-agent pressure, and a small runtime search wrapped around a compact transformer.

That combination was strong enough for a top 3% finish. The main lesson is that in a game like this, strength comes from both learning and infrastructure. The neural policy needs good representations and good opponents, but the engineering around it matters just as much: action masks, packaging parity, replay labels, evaluation gates, and search-time sanity checks.

If I had to summarize the architecture in one sentence:

> The final agent used a compact seat-canonical transformer to propose V3.1 launch plans, then used Rust rollouts and a calibrated strategic evaluator to choose the plan least likely to be a tactical illusion.
