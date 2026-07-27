# Tuning Log

## Baseline

Evaluation command:

```powershell
python .\test_agents_v2\run_match.py .\rule-agents\bleed_003.py .\rule-agents\lb-001.py --policy-mode deterministic --players 2 --seed 100 --n 5
```

Result:

- A wins: 0 / 5
- B wins: 5 / 5
- Ties: 0

## Current hypothesis

The agent looks too conservative in its launch gating and staging logic. The first constant I want to probe is `MIN_LAUNCH`, because it is used in multiple capture and send gates and may be suppressing otherwise valid pressure.

## Trial history

- Trial 1: `MIN_LAUNCH` 4 -> 3.
  - Result: 0 / 5 again.
  - Decision: rejected.
  - Notes: the agent is not simply missing launches because the floor is too high.

- Trial 2: `enemy_denial` 1.0 -> 1.4.
  - Result: 0 / 5 again.
  - Decision: rejected.
  - Notes: direct pressure still does not overcome the current candidate ordering or gating.

- Trial 3: `ships_cost` 1.0 -> 0.7.
  - Result: 0 / 5 again.
  - Decision: rejected.
  - Notes: cheaper ships helped tempo a bit, but not enough to change match outcomes.

- Trial 4: `STAGING_SURPLUS_THRESHOLD` 14 -> 10.
  - Result: 1 / 5.
  - Decision: kept for now.
  - Notes: this is the first meaningful improvement; staging/buildup appears to matter.

- Trial 5: `STAGING_SURPLUS_THRESHOLD` 10 -> 8.
  - Result: 1 / 5 again.
  - Decision: inconclusive, but not a win.
  - Notes: more planets qualified for staging, but the overall conversion to wins did not improve.

- Trial 6: `HAMMER_CLUSTER_FRACTION` 0.55 -> 0.45.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: lowering the hammer trigger alone was not enough to convert more games.

- Trial 7: `DEFENSE_ROI_THRESHOLD` 1.5 -> 2.0.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: relaxing abandonment criteria was not enough on its own.

- Trial 8: `SAFETY_HORIZON` 60 -> 45.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: the long-tail valuation was not the main blocker.

- Trial 9: `source_exposure_penalty` 1.0 -> 0.7.
  - Result: 0 / 5.
  - Decision: rejected.
  - Notes: this over-opened the agent and gave up too much position.

- Trial 10: `travel_penalty` 1.0 -> 0.7.
  - Result: 0 / 5.
  - Decision: rejected.
  - Notes: reduced travel cost alone was not enough and likely distorted the candidate mix.

- Trial 11: `production_gain` 1.0 -> 1.4.
  - Result: 0 / 5.
  - Decision: rejected.
  - Notes: the agent appears to overvalue raw production once this term gets too strong.

- Trial 12: `tempo_bonus` 1.0 -> 1.4.
  - Result: 1 / 5.
  - Decision: kept for now.
  - Notes: time pressure appears to be a real part of the search landscape.

- Trial 13: `tempo_bonus` 1.4 -> 1.8.
  - Result: 0 / 5.
  - Decision: rejected.
  - Notes: too much urgency made the policy brittle again.

- Trial 14: `OPENING_WINDOW` 40 -> 30.
  - Result: 1 / 5.
  - Decision: kept for now.
  - Notes: earlier staging still supports the same one-win outcome, but it did not yet improve further.

- Trial 15: `OPENING_WINDOW` 30 -> 20.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: staging even earlier did not unlock more wins.

- Trial 16: `ship_swing` 1.0 -> 1.4.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: valuing raw ship swing more did not materially change the outcome.

- Trial 17: `HAMMER_ABSOLUTE_FLOOR` 80 -> 60.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: the coordinated strike still does not close the gap by itself.

- Trial 18: `IMMEDIATE_DEFENSE_HORIZON` 2 -> 1.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: emergency defense was not the dominant blocker.

- Trial 19: `MIN_LAUNCH` 3 -> 2.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: smaller tactical sends were not enough to convert the extra volume into wins.

- Trial 20: `ENDGAME_WINDOW` 30 -> 50.
  - Result: 1 / 5 again, but runtime increased enough to hit the test timeout.
  - Decision: rejected.
  - Notes: earlier cleanup did not change the win rate and made evaluation less practical.

- Trial 21: `STAGING_SURPLUS_THRESHOLD` 8 -> 6.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: broader staging still did not unlock additional wins.

- Trial 22: `HAMMER_CLUSTER_FRACTION` 0.45 -> 0.35.
  - Result: 0 / 5.
  - Decision: rejected.
  - Notes: the hammer became too easy to trigger and the policy regressed.

- Trial 23: `SAFETY_HORIZON` 45 -> 30.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: the shorter horizon did not improve the conversion rate.

- Trial 24: `failure_risk_penalty` 1.0 -> 0.7.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: more tolerance for risk did not change the match outcome.

- Trial 25: `overkill_penalty` 1.0 -> 0.7.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: the capture oversizing term was not the main issue.

- Trial 26: `position_value` 1.0 -> 1.4.
  - Result: 0 / 5.
  - Decision: rejected.
  - Notes: prioritizing positional value too hard made the policy worse.

- Trial 27: `comet_mobility_bonus` 1.0 -> 1.4.
  - Result: 0 / 5.
  - Decision: rejected.
  - Notes: comet mobility was not the missing edge on this map.

- Trial 28: `COMET_EVAC_THRESHOLD` 8 -> 12.
  - Result: 1 / 5 again.
  - Decision: rejected.
  - Notes: earlier comet evacuation did not produce an additional win.

- Trial 29: `OPENING_ANCHOR_PROD` 3 -> 2.
  - Result: 2 / 5.
  - Decision: kept.
  - Notes: this was the first substantial improvement and is now the best known setting.

- Trial 30: `OPENING_ANCHOR_LOOKAHEAD` 15 -> 20.
  - Result: 2 / 5 again.
  - Decision: rejected.
  - Notes: the broader lookahead did not improve on the Trial 29 result, so the extra reach is not useful by itself.

- Trial 31: `position_value` 1.0 -> 0.8.
  - Result: 2 / 5 again, with a slightly longer runtime in the second game.
  - Decision: rejected.
  - Notes: reducing position emphasis did not improve the matchup, so it does not appear to be the next lever.

- Trial 32: `production_gain` 1.0 -> 0.8.
  - Result: 2 / 5 again.
  - Decision: rejected.
  - Notes: lowering production emphasis did not improve the matchup, so it is not the next lever.

- Trial 33: `OPENING_WINDOW` 40 -> 50.
  - Result: 1 / 5.
  - Decision: rejected.
  - Notes: extending the opening phase hurt the scoreline, so it is not the right direction.

- Trial 34: `enemy_denial` 1.0 -> 1.2.
  - Result: 2 / 5 again.
  - Decision: rejected.
  - Notes: the modest aggression bump did not change the scoreline.

- Trial 35: `tempo_bonus` 1.0 -> 1.2.
  - Result: 1 / 5.
  - Decision: rejected.
  - Notes: the tempo bump hurt the matchup, so the scorer should not lean further in that direction.

- Trial 36: `HAMMER_CLUSTER_FRACTION` 0.55 -> 0.65.
  - Result: 2 / 5 again.
  - Decision: rejected.
  - Notes: making the hammer more decisive did not improve the matchup.

- Trial 37: `STAGING_SURPLUS_THRESHOLD` 14 -> 12.
  - Result: 1 / 5.
  - Decision: rejected.
  - Notes: reducing staging threshold again hurt the matchup, so it is not the right direction.

- Trial 38: `OPENING_ANCHOR_PROD` 2 -> 1.
  - Result: 2 / 5 again.
  - Decision: rejected.
  - Notes: the more permissive anchor threshold did not improve the matchup.

- Trial 39: `IMMEDIATE_DEFENSE_HORIZON` 2 -> 4.
  - Result: 2 / 5 again.
  - Decision: rejected.
  - Notes: reacting earlier to immediate threats did not improve the matchup.

- Trial 40: `HAMMER_ABSOLUTE_FLOOR` 80 -> 70.
  - Result: 2 / 5 again.
  - Decision: rejected.
  - Notes: the smaller hammer threshold reduction did not improve the matchup.

- Trial 41: `SAFETY_HORIZON` 60 -> 80.
  - Result: 2 / 5 again.
  - Decision: rejected.
  - Notes: broader safety projection did not improve the matchup.

- Trial 42: `COMET_EVAC_THRESHOLD` 8 -> 4.
  - Result: 1 / 5.
  - Decision: rejected.
  - Notes: delaying comet evacuation hurt the matchup, so it is not a useful direction.

- Exhaustion note: the remaining logical constant levers have been exercised enough to show they are low-signal on this matchup. The current best known setting remains `OPENING_ANCHOR_PROD = 2`, which reached 2 / 5.




We want to work on a new rust_rule agent called The Seer. 



The idea is quite simple but would require some advanced techniques employed in producer, bleed, RL obs space. Basically as follows:





What is the reachability score and the capturability score for all y planets and neutral planets from the enemy's perspective? Resolving the fleets in travel first and then the fleets still based on planets. 



Then, for each of my owned planets, if the planet has high scoring for being captured by enemy


```
What is the LB score for the just submitted? One thing I must say is that while w eare ensuring not to overfit based on our OOF, we must not overfit to Public LB. So, if a change is reasonable and the OOF increase quite sharply but not so on the LB we might trust it more. In fact I want you to create a md documenting all the recorded OOFs (everything entirely) then a score from 0-10 based on how much trusted it can be then for those that were submitted put their LB score all in a neat table then a remark for some key ones.
```

docker run --rm -v "${winpwd}:/io" -w /io ghcr.io/pyo3/maturin build --release --manylinux 2014 -i python3.11 -o target/wheels

python .\python_version\train_v3_4_bc.py --run-name state_curri_3_ --save-dir .\rl\checkpoints\v3\ --state-curriculum --state-curriculum-frac 0.1 --load-model .\rl\checkpoints\v3\state_curri_3_ckpt_gen0_4499968_steps.zip --start-gen 1

### Normal 
python .\python_version\train_v3_4_bc_4p.py --run-name state_curri_3_early4p_v1_ --save-dir .\rl\checkpoints\v3\ --load-model .\checkpoints_for_training\bc_v31_4p_winners_oldboard.pt --episode-horizon-min 175 --episode-horizon-max 275 --episode-horizon-full-prob 0.9 --state-curriculum --state-curriculum-frac 0.05 --start-gen 0

python .\python_version\train_v3_4_bc_4p.py --run-name state_curri_3_early4p_v1_ --save-dir .\rl\checkpoints\v3\ --load-model .\rl\checkpoints\v3\state_curri_3_early4p_v1_ckpt_gen1_11999232_steps.zip --episode-horizon-min 175 --episode-horizon-max 275 --episode-horizon-full-prob 0.9 --state-curriculum --state-curriculum-frac 0.05 --start-gen 2

python .\python_version\train_v3_4_bc_4p.py --run-name state_curri_3_early4p_v1_ --save-dir .\rl\checkpoints\v3\ --load-model .\rl\checkpoints\v3\state_curri_3_early4p_v1_ckpt_gen2_49996800_steps.zip --episode-horizon-min 175 --episode-horizon-max 275 --episode-horizon-full-prob 0.9 --state-curriculum --state-curriculum-frac 0.05 --start-gen 3

python .\python_version\train_v3_4_bc_4p.py --run-name state_curri_3_early4p_v1_ --save-dir .\rl\checkpoints\v3\ --load-model .\rl\checkpoints\v3\state_curri_3_early4p_v1_ckpt_gen3_39997440_steps.zip --episode-horizon-min 175 --episode-horizon-max 275 --episode-horizon-full-prob 0.9 --state-curriculum --state-curriculum-frac 0.05 --start-gen 4


### OPenin
python .\python_version\train_v3_4_bc_4p.py --run-name state_curri_3_early4p_v1_ --save-dir .\rl\checkpoints\v3\ --load-model .\rl\checkpoints\v3\state_curri_3_early4p_v1_ckpt_gen0_29998080_steps.zip --episode-horizon-min 75 --episode-horizon-max 125 --episode-horizon-full-prob 0.2 --horizon-terminal-evaluator heu --state-curriculum --state-curriculum-frac 0.05 --start-gen 1






python .\python_version\train_v3_4_bc.py --run-name state_curri_3_early120_ --save-dir .\rl\checkpoints\v3\ --load-model .\rl\checkpoints\v3\state_curri_3_early120_ckpt_gen2_18000000_steps.zip --episode-horizon 175 --episode-horizon-full-prob 0.2 --state-curriculum --state-curriculum-frac 0.05 --start-gen 3

### Normal trainin
python .\python_version\train_v3_4_bc.py --run-name state_curri_3_early120_ --save-dir .\rl\checkpoints\v3\ --load-model .\rl\checkpoints\v3\state_curri_3_early120_ckpt_gen6_35997696_steps.zip --episode-horizon-min 150 --episode-horizon-max 200 --episode-horizon-full-prob 0.2 --state-curriculum --state-curriculum-frac 0.05 --start-gen 7

python .\python_version\train_v3_4_bc.py --run-name final_2p_ --save-dir .\rl\checkpoints\v3\ --load-model experiments/run_v3_4_bc_a100/checkpoints/state_curri_3_early120_a100_ckpt_gen0_199944000_steps.zip --episode-horizon-min 150 --episode-horizon-max 200 --episode-horizon-full-prob 0.4 --state-curriculum --state-curriculum-frac 0.15 --start-gen 8

### Openin Trainin
python .\python_version\train_v3_4_bc.py --run-name state_curri_3_early120_ --save-dir .\rl\checkpoints\v3\ --load-model .\rl\checkpoints\v3\state_curri_3_early120_ckpt_gen3_23998464_steps.zip --episode-horizon-min 40 --episode-horizon-max 90 --episode-horizon-full-prob 0.2 --horizon-terminal-evaluator heu --state-curriculum --state-curriculum-frac 0.05 --start-gen 4

python .\python_version\train_v3_4_bc.py --run-name state_curri_3_early120_ --save-dir .\rl\checkpoints\v3\ --load-model .\rl\checkpoints\v3\state_curri_3_early120_ckpt_gen4_11999232_steps.zip --episode-horizon-min 40 --episode-horizon-max 90 --episode-horizon-full-prob 0.3 --horizon-terminal-evaluator heu --state-curriculum --state-curriculum-frac 0.05 --start-gen 5

python .\python_version\train_v3_4_bc.py --run-name state_curri_3_early120_ --save-dir .\rl\checkpoints\v3\ --load-model .\rl\checkpoints\v3\state_curri_3_early120_ckpt_gen5_19998720_steps.zip --episode-horizon-min 40 --episode-horizon-max 90 --episode-horizon-full-prob 0.3 --horizon-terminal-evaluator heu --state-curriculum --state-curriculum-frac 0.05 --start-gen 6





python .\python_version\train_v3_4_bc.py --save-dir .\rl\checkpoints\v3_192_\ --state-curriculum --state-curriculum-frac 0.15 --start-gen 0