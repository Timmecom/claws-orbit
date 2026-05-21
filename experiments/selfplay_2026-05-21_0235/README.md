# selfplay (job 4863) — fictitious self-play run, STOPPED at gen 18

18 final-generation SB3 checkpoints (`selfplay_v1{0..17}.zip`) from a real
fictitious self-play run on top of `smoke10a__23.zip` (== `smoke9 (2)`).
Intermediate (`*ckpt_gen*_steps.zip`) checkpoints deleted to save space.

## Recipe

Enabled the previously-disabled self-play machinery (`--enable-selfplay`):
opponent pool = learner's own latest snapshot (0.25) + recent-8 snapshots
(0.30) + smoke promoted anchors (0.30) + rule anchors (0.15). Hypothesis:
the frozen smoke-era opponent pool was the strength ceiling, so let the
learner train against its own improving versions. lr=1.5e-4, no shaping,
default ent_coef (isolated change). smoke9(2) base, 4p-heavy curriculum.

## Verdict — REJECT (drift below baseline)

Round-robin of gens 0-14 + baseline (`smoke9 (2)`) on the pure-Python
(Kaggle-engine) arena, 1v1 1920 games + 4p 540 games:

- **1v1 Elo: baseline 1274 (win 85%) is strongest; all gens 850-1134.** Elo
  *decreases* with generation (gen0/gen1 best, later gens drift down).
- **4p FFA 1st-rate: baseline 40.2%; all gens <=29.5%.**
- Zero gens beat baseline in either mode. Stopped at gen 18.

Key finding: changing the opponent pool did **not** stop the drift. The real
bottleneck is that `smoke9 (2)` is a sharp local optimum — PPO continuation
from it degrades it regardless of opponent regime (BC, shaping, self-play all
drift down, 1v1 first). See `runs/FAILED_APPROACHES.md` (2026-05-21) and
`.claude/skills/orbit-loss-patch/runs/2026-05-15/research/scout_brief_rl_4p.md`
("実験結果と根本原因分析"). Next direction: build a higher mountain from
scratch with smoke9(2) as a strong *opponent* (not init).
