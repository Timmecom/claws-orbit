# Recommendations for V3/V3.1 RL Training

## Executive take

V3.1 is a real improvement over the earlier V3 action space. The previous dominant failure mode, where the policy repeatedly selected `launch_mode=1` with an impossible target-cost amount, is effectively removed by the V3.1 adapter. The updated log and checkpoint diagnostics show much lower invalid action rates, stronger 2-player win rates, and cleaner action causes.

However, V3.1 is not yet ideal. The remaining invalid actions are now mostly geometric/path-validity errors, especially sun-crossing launches. There is also a serious gap between stochastic and deterministic behavior: the stochastic policy performs well, but deterministic action selection mostly collapses to no-op because the learned launch probability is usually just below the argmax threshold.

The way forward is to keep V3.1 as the primary training interface, add better validity masking and diagnostics, and treat deterministic/deployment behavior as a first-class metric before trusting the policy.

## Evidence from the logs and diagnostics

### Original V3 problem

The earlier V3 policy had a structural action-space problem:

- Updated `training_log.txt` still showed invalid action rates around `3.3` per step.
- Deep checkpoint diagnostics showed about `3.60` invalid attempted launches per step per env.
- The main invalid cause was `mode1_overask`, around `35.9%` of attempted active-source actions.
- Deterministic V3 was even worse, with `mode1_overask` around `64.5%`.

That pointed to a policy/action-interface issue, not just a reward-scaling issue.

### V3.1 improvement

The V3.1 adapter simplifies the action surface:

- Binary launch/no-op choice.
- Target choice preserved.
- Launches map to V3 `launch_mode=2`.
- Bucket is fixed to `4.0` for launched actions.

This removes the bad `mode1` amount-selection channel entirely.

From `training_log_3_1.txt`, across iterations `7` to `31`:

- 2-player win rate averaged about `0.919`.
- 2-player invalid action rate averaged about `1.031`.
- 4-player win rate averaged about `0.612`.
- 4-player invalid action rate averaged about `0.817`.
- Mixed score averaged about `0.778`.
- Approx KL averaged about `0.0092`.
- Clip fraction averaged about `0.0019`, which is very low.
- Policy gradient loss stayed tiny, around `-0.00014` on average.

The last 10 logged blocks were similar rather than clearly improving:

- 2-player win rate averaged about `0.929`.
- 2-player invalid action rate averaged about `1.052`.
- 4-player win rate averaged about `0.609`.
- 4-player invalid action rate averaged about `0.823`.
- Mixed score averaged about `0.782`.

So V3.1 is better, but it is also flattening.

### V3.1 checkpoint action diagnostics

For `rl/checkpoints/v3/stoke0__2.zip`, stochastic 2-player rollout:

- Attempted launches per step per env: `2.866`
- Valid launches per step per env: `2.359`
- Invalid launches per step per env: `0.507`
- Cause breakdown:
  - Valid by approximation: `81.85%`
  - Sun crossing: `17.70%`
  - Source has less than 1 ship: `0.44%`

For the same checkpoint, stochastic 4-player rollout:

- Attempted launches per step per env: `1.817`
- Valid launches per step per env: `1.490`
- Invalid launches per step per env: `0.327`
- Cause breakdown:
  - Valid by approximation: `81.44%`
  - Sun crossing: `17.75%`
  - Source has less than 1 ship: `0.82%`

This is a much cleaner profile than V3. The remaining invalids are mostly not amount-selection mistakes anymore. They are mostly invalid trajectories.

### Deterministic V3.1 problem

The final V3.1 checkpoint has a deployment issue:

- Mean active-source launch probabilities were approximately:
  - No-op: `0.545`
  - Launch: `0.455`
- Median probabilities were approximately:
  - No-op: `0.547`
  - Launch: `0.453`
- Argmax over active sources selected no-op for all sampled active decisions.

That means stochastic sampling can produce launches and win games, but deterministic policy selection mostly does nothing. This is dangerous if evaluation, submission, or later self-play uses deterministic mode.

## Recommendations

### 1. Promote V3.1 as the main learner interface

V3.1 should become the default action interface for the next experiments. It directly removes the old V3 `mode1_overask` failure mode and reduces invalid actions from roughly `3.3` per step in the updated V3 logs to roughly `1.0` per step in the V3.1 logs.

Keep the old V3 interface around only as a diagnostic or ablation path. It is still useful for proving what failed, but it should not be the main training surface unless there is a deliberate reason to revisit multi-bucket launches.

### 2. Add a sun-crossing validity mask before training more

The next highest-value fix is a source-target mask for sun-crossing launches. In V3.1, around `17%` to `19%` of attempted active-source actions are invalid because the path crosses the sun.

This is now the dominant invalid cause. Increasing invalid penalties before masking this would mostly teach the policy through a noisy punishment signal. A direct action mask is cleaner, easier to reason about, and should make the policy gradient signal less wasteful.

The mask should be applied at the logits/action-distribution level so impossible targets are not sampled in the first place.

### 3. Do not trust deterministic V3.1 yet

Current V3.1 performance depends on stochastic sampling. Deterministic action selection mostly collapses to no-op because the no-op probability is slightly higher than the launch probability across almost all active sources.

Before any tournament, benchmark, or self-play promotion, deterministic evaluation must be part of the gate. If the system must deploy deterministic actions, then V3.1 needs calibration work. Possible options:

- Use stochastic action selection during evaluation if the rules allow it.
- Add a custom launch threshold instead of plain argmax.
- Calibrate the launch/no-op bias after training.
- Train with an auxiliary objective or schedule that makes high-confidence launch decisions more separable.

The important point is that stochastic win rate alone is currently misleading.

### 4. Keep the invalid penalty conservative for now

The current invalid penalty of `0.0001` is reasonable while the main invalid source is still maskable geometry. A large penalty increase would risk discouraging useful exploration before the action space has been cleaned up.

The earlier concern about scaling was valid: over a long episode, a much larger per-invalid penalty can become comparable to the full game reward range. The better order is:

1. Mask impossible source-target routes.
2. Re-measure invalid causes.
3. Increase penalty only if the remaining invalids are genuinely avoidable policy mistakes.

### 5. Add invalid-cause telemetry to the normal training logs

The single `invalid_action_rate` number is no longer enough. It hides whether invalids are caused by amount selection, sun crossing, empty sources, dead sources, ownership changes, or stale timing.

Training logs should include at least:

- `invalid/sun_cross`
- `invalid/source_lt_1`
- `invalid/not_owned_or_dead_source`
- `invalid/bad_target`
- `invalid/mode_or_amount`
- `valid_launches_per_step`
- `attempted_launches_per_step`
- `deterministic_launch_rate`

This will make future regressions obvious without needing a separate forensic pass each time.

### 6. Fix PPO trust-region diagnostics

The PPO metrics are not ideal yet. Approx KL is not alarming, but the clip fraction is extremely low, and updates appear to stop very early. Policy gradient loss also remains tiny.

This may be acceptable if the policy is already near the local optimum for the current action surface, but right now it is hard to tell whether PPO is learning efficiently or being prematurely constrained.

Add logging for:

- Number of epochs actually completed per rollout.
- Min/mean/max KL by minibatch.
- Early-stop reason.
- Policy ratio distribution.
- Per-head entropy for launch and target choices.
- Per-head KL if possible.

The current aggregate `approx_kl` and `clip_fraction` are too blunt for diagnosing why updates are so small.

### 7. Split 2-player and 4-player evaluation more aggressively

V3.1 looks strong in 2-player games but only moderate in 4-player games. The last 10 blocks show around `0.929` 2-player win rate but only around `0.609` 4-player win rate.

Do not let the mixed score hide this. Add separate promotion thresholds for 2-player and 4-player performance. If the target environment includes 4-player games, introduce more 4-player-specific training pressure.

Possible next experiments:

- A 4-player-heavy phase after the current mixed phase.
- Randomized learner seat positions.
- More diverse 4-player scripted opponents.
- Evaluation against fixed 4-player checkpoint pools.

### 8. Build a held-out opponent suite

Training rollout win rate is useful, but it can overstate progress when the opponent pool is narrow or when the learner adapts to quirks of the current rules bots.

Create a held-out evaluation suite with:

- Direct no-op baseline.
- Greedy expansion bot.
- Pressure bot.
- Older V3 checkpoints.
- Current V3.1 checkpoints.
- At least one deliberately defensive opponent.
- At least one high-expansion opponent.

Track stochastic and deterministic performance separately. Promote a checkpoint only if it improves held-out results, not just training rollout metrics.

### 9. Add a reusable checkpoint diagnostics script

The diagnostics run for this investigation should become a normal tool in the repository. Every important checkpoint should be diagnosable with one command.

The script should report:

- Stochastic and deterministic behavior.
- 2-player and 4-player behavior.
- Attempted, valid, and invalid launches per step.
- Invalid-cause breakdown.
- Per-step invalid profile for early, middle, and late game.
- Launch/no-op probability distributions.
- Argmax launch rate.
- Source activity statistics.

This would make future "is the policy actually better?" questions much faster and less ambiguous.

### 10. Treat V3.1 as a baseline, not the final action design

V3.1 fixed a major bug by forcing all launches into source-fraction mode with a fixed bucket. That is good as a stabilizing step, but it may also be too blunt strategically.

Always launching the fixed high source fraction can overcommit planets, weaken defense, and reduce tactical nuance. Once the sun-crossing mask and deterministic behavior are fixed, consider a V3.2 action surface:

- Binary launch/no-op.
- Masked target selection.
- A very small source-fraction bucket set, for example low/medium/high.

Do not add this complexity back immediately. First make V3.1 clean and measurable. Then test whether controlled amount choice improves held-out performance.

### 11. Make stochastic-vs-deterministic policy mode explicit everywhere

The checkpoint metadata currently recommends stochastic mode, which is correct for this checkpoint. That choice should be surfaced everywhere evaluation happens.

Any evaluation report should say:

- Policy mode: stochastic or deterministic.
- Sampling temperature if applicable.
- Launch threshold if custom thresholding is used.
- Number of episodes.
- Opponent set.

Without this, a checkpoint can appear strong in one report and useless in another simply because action selection changed.

### 12. Run the next experiment in a narrow, controlled sequence

Recommended next sequence:

1. Add action-level sun-crossing masks.
2. Add invalid-cause telemetry to the training log.
3. Continue V3.1 training from the best checkpoint for a short run.
4. Evaluate stochastic and deterministic policies separately.
5. If deterministic still collapses, test launch-threshold calibration before changing the reward.
6. If 4-player remains weak, run a 4-player-heavy phase.
7. Only after those are understood, consider V3.2 amount buckets.

This keeps the next work focused. The current evidence does not suggest that the main answer is "make the invalid penalty much larger." The main answer is to remove the impossible actions from the policy surface, measure causes directly, and fix the stochastic/deterministic mismatch.

## Bottom line

V3.1 is on the right page, but it is not finished. It solved the old invalid-action pathology and gave a large practical improvement. The remaining work is now clearer:

- Mask sun-crossing targets.
- Log invalid causes during training.
- Do not evaluate only stochastic rollouts.
- Fix deterministic no-op collapse.
- Push harder on 4-player generalization.

That is the path most likely to turn the current promising policy into a reliable one.
