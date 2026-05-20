# p4_shape_explore (job 4861) — 4p-focused PPO run

30 final-generation SB3 checkpoints (`p4_shape_explore_v1{0..29}.zip`) from a
4p-targeted training run on top of `smoke10a__23.zip` (== `smoke9 (2)`).

## Recipe (reward-path only; NO behavior cloning)

- **Sustained reward shaping** `--shaping-init 0.5 --shaping-final 0.15`:
  Rust env potential = margin vs strongest opponent
  (`0.55*ship + 0.30*prod + 0.15*planet`), 1st-place oriented. Kept alive
  (not annealed to 0 as in the earlier a100_shaping_v3).
- **4p exploration** `--ent-coef-4p 0.02`: entropy coef raised for 4p (FFA)
  phases only; 1v1 phases left at 0.007.
- 30 gen × 5M = 150M steps, curriculum = same alternating 1v1/4p phases that
  produced smoke9 (2).

Strategy sourced from a research brief (Generals.io RL arXiv:2507.06825,
Pommerman curriculum arXiv:2407.00662, Planet Wars / Galcon FFA principles).

## Evaluation verdict — REJECT (1v1 sacrificed)

Stage-1 screening vs `smoke9 (2)` on the pure-Python (Kaggle-engine) arena,
20 games each:

- **1v1 win rate: mean 5.7%, max 35% (v10) — ZERO gens reach 50%.** Every gen
  loses 1v1 to baseline (catastrophic 1v1 regression).
- 4p win rate (2v2 fill=self proxy): mean 32%, max 55% (v122).

Likely cause: reward shaping was applied to **all** phases (the
`--shaping-init/final` knob is global per-gen), so 1v1 phases also received the
strong 0.5 shaping and the 1v1 optimum was distorted. The research's Idea 1
specified "4p only" — applying it globally was an implementation flaw.

These checkpoints are **not recommended over smoke9 (2)** for any mode that
includes 1v1. Kept for reference / possible 4p-only use. Full analysis:
`runs/FAILED_APPROACHES.md` (2026-05-21 entry), `runs/screen_p4_results.json`.

## Top-3 by 4p (Stage 1)

| gen | 4p (2v2 proxy) | 1v1 |
|---|---|---|
| v122 | 55% | 0% |
| v17 | 50% | 5% |
| v117 | 50% | 5% |
