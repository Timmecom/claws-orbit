# V3 Training Pipeline — Action Space & Modeling Issues

Investigation date: 2026-05-14
Focus: V3 action space, distribution, policy head, and PPO interaction.

---

## S-TIER — Likely Smoking Guns

### S1. V3 log_prob zeroes out target/pct gradients on noop planets

**Files:** `python_version/orbit_env_v3.py:161-169` (`OrbitWarsActionDistributionV3.log_prob`)

**V3 (broken):**
```python
active_launch = (launches > 0).float()
return (
    self.launch_dist.log_prob(acts[:, :, 0])
    + active_launch * self.target_dist.log_prob(acts[:, :, 1])
    + active_launch * self.pct_dist.log_prob(acts[:, :, 2])
).sum(dim=1)
```

**V2 (working):**
```python
l_lp = self.launch_dist.log_prob(acts[:, :, 0])
t_lp = self.target_dist.log_prob(acts[:, :, 1])
p_lp = self.pct_dist.log_prob(acts[:, :, 2])
return (l_lp + t_lp + p_lp).sum(dim=1)
```

**Why this kills training:**
In V2, every planet (including noop ones) contributes target and pct log-probs to the
total. This means the target selection network and ship-percentage network receive gradient
updates on *every* planet at *every* step — a form of implicit auxiliary training.

In V3, when `launch=0` (noop), `active_launch=0` and target/pct log-probs are multiplied
to zero. Those networks receive **zero gradient** from noop planets. If 35 out of 44
planets noop each step (typical early training), the target/pct networks train on only
~9 samples per step instead of 44. This creates a collapse feedback loop:

1. Agent starts risk-averse, nooping most planets
2. Target/pct networks are undertrained (few gradient samples)
3. When agent does launch, targets are poorly calibrated → launches fail
4. Failed launches reinforce nooping → even fewer gradient samples for target/pct
5. Training flatlines

**Diagnostic results (`tests/run_v3_diagnostics.py`):**
```
  Target net grad  noop: 0.00000000  launch: 87.853714
  Ship net grad    noop: 0.00000000  launch: 20.404520
  ** CONFIRMED: Target/ship networks get ZERO gradient from noop planets **

  Noop fraction in rollout: 0.976 (21986/22528 planet-steps)
  Only 2.4% of planet-steps provide target/pct training signal!

  V2-style fix noop target grad: 66.861404  ship grad: 21.234055
  Gradient improvement: inf (V3 was exactly zero)
```

---

### S2. V3 entropy collapses to near-zero as noop dominance grows

**Files:** `python_version/orbit_env_v3.py:171-176` (`OrbitWarsActionDistributionV3.entropy`)

**V3 (broken):**
```python
launch_probs = self.launch_dist.probs[:, :, 1:].sum(dim=-1)  # P(launch)
return (
    self.launch_dist.entropy()
    + launch_probs * (self.target_dist.entropy() + self.pct_dist.entropy())
).sum(dim=1)
```

**V2 (working):**
```python
return (self.launch_dist.entropy() + self.target_dist.entropy() + self.pct_dist.entropy()).sum(dim=1)
```

**Why this kills training:**
V3 weights target+pct entropy by `P(launch)`. As the agent learns to noop more, this
multiplier shrinks toward zero, and the total entropy reported to PPO drops dramatically:

| P(launch) per planet | V3 entropy (per planet) | V2 entropy (per planet) |
|----------------------|------------------------|------------------------|
| 0.67 (uniform)       | ~5.2                   | ~6.6                   |
| 0.10                 | ~1.7                   | ~6.6                   |
| 0.01                 | ~0.12                  | ~6.6                   |

PPO adds `ent_coef * entropy` to the loss as an exploration bonus. When V3 entropy
collapses, the exploration incentive vanishes, locking the agent into its current
(usually noop-heavy) policy. In V2, entropy stays high regardless of launch rate,
maintaining exploration pressure across the full action space.

This is a **vicious cycle**: noop → low entropy → no exploration → more noop → lower entropy.

**Diagnostic results:**
```
   P(launch) |   V3 entropy |     V2-style |    V3/V2
  -----------+--------------+--------------+---------
        0.67 |        227.8 |        316.2 |    0.720
        0.33 |        126.3 |        305.8 |    0.413
        0.10 |         44.1 |        285.2 |    0.155
        0.01 |          5.4 |        270.6 |    0.020  ← 50x collapse
```

---

### S3. V3 log_prob magnitude varies wildly with launch count, destabilizing PPO ratios

**Files:** `python_version/orbit_env_v3.py:161-169`, `python_version/sb4/ppo/ppo.py:222-226`

**The problem:**
PPO's importance sampling ratio is `exp(new_log_prob - old_log_prob)`. In V3, the
total log_prob magnitude depends on how many planets are launching:

- **All noop (44 planets):** `log_prob ≈ 44 × log(P_noop) ≈ -10` (if P_noop≈0.8)
- **All launch (44 planets):** `log_prob ≈ 44 × (log(P_launch) + log(1/88) + log(1/5)) ≈ -370`

When the policy shifts between noop-heavy and launch-heavy actions, the log_prob *scale*
changes by 30-40x. This means the PPO ratio can be `exp(±300)` for some samples,
which is why the codebase already needed the `clamp(log_ratio, -60, 60)` band-aid
(see `ppo.py:225`). Even with clamping, the variance in ratio magnitude across a
minibatch is enormous, creating noisy gradient estimates.

In V2, every planet always contributes all three distributions to log_prob, so the
total magnitude is consistently in the same range regardless of launch decisions.
The ratio stays well-behaved.

**Diagnostic results:**
```
  V3 current:
    log_prob(all_noop):   -0.7   (0 planets launching)
    log_prob(sampled):    -5.8   (1 planet launching, 8x larger)
    log_prob(mode):       -0.7   (0 planets launching)
  With V2-style: noop vs launch magnitude ratio = 43x (constant, predictable)
  With V3:       noop vs launch magnitude ratio = variable, scales with #launches
```
The scale issue is compounded by masking: when the policy targets an inactive planet
slot, its target log_prob hits the -1e9 mask fill value, creating catastrophic ratio
explosions. This is why the codebase already needed `clamp(log_ratio, -60, 60)` in PPO.

---

## A-TIER — Significant Contributing Factors

### A1. Target-mode (launch=1) silently skips when cost exceeds ships — no penalty, no signal

**Files:** `src/env_v3.rs:2359-2361`

```rust
if launch_mode == 1 && requested.floor() > src.ships {
    continue;  // NOT counted as invalid!
}
```

When the agent uses target-mode and the computed ship cost exceeds available ships, the
launch is silently dropped. It is not counted as an invalid action, so:
- No invalid-action penalty is applied
- The step metrics don't flag it
- The agent receives no feedback distinguishing "chose noop" from "tried to launch but couldn't afford it"

Source-mode (launch=2) never has this issue because `src.ships * pct <= src.ships`.
This makes the learning signal for mode 1 *inconsistent*: sometimes it does something,
sometimes it silently does nothing, depending on game state the agent can't directly
observe through its action outcome.

**Diagnostic:** `tests/test_v3_action_space_diagnostics.py::test_a1_silent_skip_rate`

---

### A2. V3 shaping scale is 100x larger than V2

**Files:** `src/env_v3.rs:41` vs `src/env.rs:142`

| Constant        | V2      | V3    | Ratio |
|-----------------|---------|-------|-------|
| SHAPING_SCALE   | 0.002   | 0.2   | 100x  |
| INVALID_PENALTY | 0.001   | 6e-5  | 0.06x |
| REWARD_CLIP     | 1.05    | 1.2   | 1.14x |

The V3 per-step shaping reward can reach `0.2 × ΔΦ`. If the potential changes by ~5
(e.g., capturing a planet), one step's shaping reward is ~1.0 — matching the magnitude
of the terminal win/loss signal (±1.0).

This likely causes the agent to optimize myopically for immediate potential increases
(capturing nearby planets) rather than learning strategic play that wins games. The
agent may discover that "capture the nearest planet" maximizes shaping reward, plateauing
before learning longer-horizon strategies.

Note: The user mentioned they've looked at the observation space, so the shaping scale
may have already been examined. Flagging here because it directly affects how the
action space is learned.

---

### A3. V3_INVALID_PENALTY source change (0.00006) not yet compiled; current binary uses 0.001

**Files:** `src/env_v3.rs:43`

The source code sets `V3_INVALID_PENALTY = 0.00006` but the installed binary still
has the old value of `0.001` (same as V2). This means your training runs used 0.001.

**If/when you rebuild**, the new value (0.00006) would be 17x smaller than V2. With
~44 planets, even if every source selects an invalid target, the total penalty is
`44 × 0.00006 = 0.0026` — negligible vs shaping (~0.2/step) or terminal (±1.0).

**Current state with 0.001:** same as V2, so not currently a problem. But the pending
source change would make it one after recompiling.

---

## B-TIER — Compounding Factors

### B1. PPO n_epochs=2 undertrains the policy per rollout

**Files:** `python_version/train_v3.py:1529`

```python
n_epochs=2,# CHANGED from 5
```

Standard PPO uses 3-10 epochs. With the gradient signal already weakened by S1-S3,
fewer epochs compound the problem. Each rollout's 65K samples get only 2 passes,
under-utilizing the data and slowing already-impaired learning.

This was likely reduced to work around the log_prob ratio explosion (S3), since more
epochs with bad ratios could cause divergence. But it treats the symptom, not the cause.

---

### B2. Three-way launch choice adds complexity without proportional signal

**Files:** `src/env_v3.rs:31` (`V3_LAUNCH_CHOICES = 3`)

V2 has binary launch: `{0=noop, 1=launch}`.
V3 adds: `{0=noop, 1=target-mode, 2=source-mode}`.

Target-mode computes ship count from the *target's* estimated capture cost.
Source-mode computes ship count from a fraction of the *source's* available ships.

This is a meaningful design improvement, but combined with issues S1 (no gradient on
noop planets) and A1 (silent mode-1 skips), the agent has a harder time learning
when to use each mode. With V2's simpler binary launch, there's one clear decision
boundary. V3's three-way split requires learning two boundaries with weaker signal.

---

### B3. clip_range=0.15 is tighter than standard PPO

**Files:** `python_version/train_v3.py:1532`

Default PPO uses `clip_range=0.2`. The tighter 0.15 clip restricts how much the policy
can change per update. Combined with S3's high variance in PPO ratios, many useful
updates may be clipped away, slowing learning further.

---

## C-TIER — Minor / Contextual Issues

### C1. V2AsV3Opponent always emits launch_mode=2

**Files:** `python_version/orbit_env_v3.py:771`

```python
v3[:, :, 0] = np.where(v2[:, :, 0] >= 0.5, 2.0, 0.0)
```

When training against V2-converted opponents, the learner only observes source-mode
(launch=2) play. If the learner's policy initialization has any prior over modes,
this could bias it away from learning target-mode (launch=1) effectively.

### C2. VecNormalize clips reward at 10.0 on top of V3_REWARD_CLIP=1.2

**Files:** `python_version/train_v3.py:1514`

```python
env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.9975)
```

Double reward processing: the Rust env clips at 1.2, then VecNormalize normalizes and
clips at 10.0. With the shaping scale at 0.2, the effective reward distribution may
have unusual shape properties that interact poorly with advantage normalization.

---

## Recommended Fix Priority

### 1. [S1+S2+S3 combined fix — THE SMOKING GUN]

Change V3 `log_prob` and `entropy` to match V2's unconditional formulation.
This single change addresses all three S-tier issues simultaneously:
- Target/pct networks go from **zero** gradient to **full** gradient on noop planets
- Entropy stays ~270 instead of collapsing to ~5 as noop rate rises
- Log_prob magnitude ratio drops from **variable/unbounded** to **43x** (constant)

**Verified by tests**: gradient improvement from 0.0 to 66.9 (infinite improvement).

```python
# In OrbitWarsActionDistributionV3 (orbit_env_v3.py)

# log_prob fix (line ~161):
def log_prob(self, actions):
    acts = actions.reshape(actions.shape[0], V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS).long()
    return (
        self.launch_dist.log_prob(acts[:, :, 0])
        + self.target_dist.log_prob(acts[:, :, 1])
        + self.pct_dist.log_prob(acts[:, :, 2])
    ).sum(dim=1)

# entropy fix (line ~171):
def entropy(self):
    return (
        self.launch_dist.entropy()
        + self.target_dist.entropy()
        + self.pct_dist.entropy()
    ).sum(dim=1)
```

Also remove `_canonicalize` from `sample()` — with V2-style log_prob, the target/pct
values for noop planets now contribute to the gradient, so they should be left as-is
(just like V2 does):

```python
def sample(self):
    return torch.stack(
        [self.launch_dist.sample(), self.target_dist.sample(), self.pct_dist.sample()],
        dim=-1,
    ).reshape(-1, V3_ACTION_DIM).float()
```

### 2. [A1] Count mode-1 affordability skips as invalid actions

In `src/env_v3.rs:2359`, change:
```rust
// Before:
if launch_mode == 1 && requested.floor() > src.ships {
    continue;
}
// After:
if launch_mode == 1 && requested.floor() > src.ships {
    invalid += 1;
    continue;
}
```

### 3. [A2] Reduce V3_SHAPING_SCALE

Reduce from 0.2 back toward V2's 0.002, or at least 0.02.

### 4. [B1] Restore n_epochs to 4-5

After fixing S1-S3 (which stabilize the ratio), raise `n_epochs` from 2 back to 4-5
for better sample efficiency.

---

## Diagnostic Test

See `tests/run_v3_diagnostics.py` for automated verification of each issue.
The tests run without a full training loop — they use a small V3 env and a fresh
policy to measure gradients, entropy, log_probs, and action compilation behavior
in isolation.

---

## Post-Fix Diagnostic Results (2026-05-14)

**Fixes applied:**
- **S1+S2+S3:** `log_prob` and `entropy` changed to V2-style unconditional formulation
  in `python_version/orbit_env_v3.py`. Removed `_canonicalize` from `sample()` and `mode()`.
- **A1:** Added `invalid += 1` before `continue` in `src/env_v3.rs:2359` so mode-1
  affordability skips are counted as invalid actions.

### S1: Gradient flow — FIXED

```
  Launch net grad  noop: 0.294494   launch: 10.455275
  Target net grad  noop: 65.381981  launch: 65.381981
  Ship net grad    noop: 15.707426  launch: 15.707426
```

| Network    | Before (noop) | After (noop) | Before (launch) | After (launch) |
|------------|---------------|--------------|------------------|----------------|
| Target net | 0.000000      | 65.381981    | 87.853714        | 65.381981      |
| Ship net   | 0.000000      | 15.707426    | 20.404520        | 15.707426      |
| Launch net | (had signal)  | 0.294494     | (had signal)     | 10.455275      |

Target and ship networks now receive **identical gradient** regardless of whether the
planet noops or launches. The noop gradient went from exactly **0.0** to **65.4** — an
infinite improvement. Both networks now train on all 44 planets every step, not just
the ~2% that happen to launch.

### S2: Entropy — FIXED

```
   P(launch) |   V3 entropy |     V2-style |    V3/V2
  -----------+--------------+--------------+---------
        0.67 |        316.2 |        316.2 |    1.000
        0.33 |        305.8 |        305.8 |    1.000
        0.10 |        285.2 |        285.2 |    1.000
        0.01 |        270.6 |        270.6 |    1.000
```

V3 entropy now matches V2 entropy **exactly** at every P(launch) level. The 50x
entropy collapse at P(launch)=0.01 (from 270.6 down to 5.4) is eliminated. PPO's
exploration bonus now remains strong regardless of the agent's noop rate, breaking
the vicious noop→low-entropy→no-exploration→more-noop cycle.

### S3: Log_prob magnitude — FIXED

```
  V3 current:
    log_prob(sampled):    -198.8  (1 planet launching)
    log_prob(mode):       -170.8  (1 planet launching)
    Noop vs launch ratio: 43.0x (constant)
  V2-style comparison:
    Noop vs launch ratio: 43.0x (constant)
```

The log_prob magnitude ratio is now a **constant 43x** regardless of how many planets
launch. Before the fix, this ratio was variable and unbounded, causing PPO importance
sampling ratios to explode (which required the `clamp(log_ratio, -60, 60)` band-aid
in `ppo.py:225`). The ratio is now predictable and well-behaved.

Note: The all-noop log_prob shows -1e9 because forcing target_index=0 on all planets
hits the action mask fill value (-1e9). This is a test artifact — in real rollouts,
sampled/mode actions always select valid targets.

### A1: Mode-1 silent skip — FIXED

`src/env_v3.rs:2359` now increments `invalid += 1` before `continue`, so mode-1
affordability skips are counted as invalid actions. The agent now receives the
`V3_INVALID_PENALTY` signal when it tries to launch via target-mode but can't afford
the ship cost, giving it feedback to learn the distinction between intentional noops
and unaffordable launches.

**Note:** This fix is in the Rust source; the binary must be rebuilt with
`maturin develop --release` for it to take effect in training.

### Overall impact

| Metric                         | Before fix       | After fix        |
|--------------------------------|------------------|------------------|
| Target grad on noop            | 0.000000         | 65.381981        |
| Ship grad on noop              | 0.000000         | 15.707426        |
| Entropy at P(launch)=0.01     | 5.4 (50x collapse) | 270.6 (stable) |
| Log_prob ratio noop/launch     | Variable/unbounded | 43x (constant) |
| Noop planets training signal   | 0% (zeroed out)  | 100% (full grad) |
| Mode-1 skip feedback           | Silent (no signal) | Invalid penalty |
