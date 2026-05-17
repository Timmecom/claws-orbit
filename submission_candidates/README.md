# Submission Candidates — Top 5 from a100_shaping_v3 (job 4848)

Drop-in Kaggle submission archives. Each is a full submission package
(`main.py + envs/ + sb4/ + gymnasium/ + policy.pth`), produced from job 4848
(curriculum + reward shaping anneal + expanded opp pool) by swapping only
`policy.pth` into the proven `smoke9 (2).zip` wrapper.

Wrapper: identical across all 5 files and `smoke9 (2).zip`. Only the model
weights differ.

## Files

| File | gen | Training mode just before save | Best internal metric | Note |
|---|---|---|---|---|
| `smoke9_gen1.zip` | 1 | Phase 2 — Division 1 (4p) | **4p succ_last peak: 0.590** | Highest single-iter 4p number; shaping beta still 0.290 (high, dense reward inflation possible) |
| `smoke9_gen9.zip` | 9 | Phase 2 — Division 2 (1v1 alt pool) | 1v1 (Div 2) peak: 0.900 | Alternate 1v1 opp pool, beta 0.207 |
| `smoke9_gen12.zip` | 12 | Phase 1 — Division 1 (1v1) | **1v1 succ_last peak: 0.910** | Best 1v1 candidate, beta 0.176 (moderate shaping) |
| `smoke9_gen13.zip` | 13 | Phase 2 — Division 1 (4p) | 4p succ_avg peak: 0.522, rew_avg +0.059 | Most stable 4p performance |
| `smoke9_gen18.zip` | 18 | Phase 1 — Division 1 (1v1) | 1v1 succ: 0.81 | Latest 1v1 ckpt with lowest shaping (beta 0.114) — closest to terminal-reward-only |

`policy.pth` md5 (sanity check that they're really different):

```
34de99b06dae147e8fc4929c72b7ad63  smoke9_gen1.zip
1e953c9c826350fbed1c4eca7059fd25  smoke9_gen12.zip
62c52a3f03566b168ae7b742dc2c4b1b  smoke9_gen13.zip
c8f7ea78a7643bd48944373c3713b492  smoke9_gen18.zip
4ac1da91ad1ffa7366b2b81a25f0024d  smoke9_gen9.zip
d4e9ad9bd264439cef82f50d6c185a29  smoke9 (2).zip    # baseline, unchanged
```

## Caveats

- **None of these have been gauntleted against `smoke9 (2)` yet.** The internal
  `success_rate` metrics above were measured against the training opponent
  pool, which includes weaker older ckpts. Real strength is unverified.
- Per `runs/FAILED_APPROACHES.md` doctrine `[[feedback_first_place_only]]`, do
  NOT submit any of these without first running a seeded gauntlet vs
  `smoke9 (2)` and confirming a 1st-rate gain at the CI lower bound.
- All weights derive from `smoke9 (2)` after roughly 80–90M additional PPO
  steps in the curriculum (job 4848). Run details: `runs/TRAINING_2026-05-17_a100_shaping.md`.

## Reproducing

The source SB3 checkpoints live in
`claws-orbit/experiments/a100_shaping_v3_2026-05-17_1523/checkpoints/`
as `a100_shaping_v3ckpt_genN_4999680_steps.zip`. To rebuild any candidate:

```bash
SRC="/home/st6324034/orbit/smoke9 (2).zip"
GEN=12
GEN_ZIP=/home/st6324034/orbit/claws-orbit/experiments/a100_shaping_v3_2026-05-17_1523/checkpoints/a100_shaping_v3ckpt_gen${GEN}_4999680_steps.zip
WORK=/tmp/swap_gen${GEN} && rm -rf "$WORK" && mkdir -p "$WORK"
unzip -q "$SRC" -d "$WORK"
unzip -p "$GEN_ZIP" policy.pth > "$WORK/policy.pth"
cd "$WORK" && zip -r -q /tmp/smoke9_gen${GEN}.zip envs gymnasium sb4 main.py policy.pth
```
