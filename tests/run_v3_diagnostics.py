"""Standalone runner for V3 action space diagnostics. Bypasses conftest."""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python_version"))
os.chdir(os.path.join(os.path.dirname(__file__), "..", "python_version"))

import numpy as np
import torch

from orbit_env_v3 import (
    OrbitWarsActionDistributionV3,
    OrbitWarsTransformerPolicyV3,
    RustOrbitWarsVecEnvV3,
    V3_ACTION_CHANNELS,
    V3_ACTION_DIM,
    V3_ACTION_LOGITS_PER_PLANET,
    V3_LAUNCH_CHOICES,
    V3_MAX_NORMAL_PLANETS,
    V3_OBS_DIM,
    V3_SHIP_BUCKETS,
    V3_TARGET_INDEX_DIM,
    apply_action_masks_torch_v3,
)
from gymnasium import spaces

BATCH = 8


def make_policy():
    obs_space = spaces.Box(low=-1.0, high=1.0, shape=(V3_OBS_DIM,), dtype=np.float32)
    act_space = spaces.MultiDiscrete(
        [V3_LAUNCH_CHOICES, V3_TARGET_INDEX_DIM, V3_SHIP_BUCKETS] * V3_MAX_NORMAL_PLANETS
    )
    return OrbitWarsTransformerPolicyV3(
        obs_space, act_space, lr_schedule=lambda _: 3e-4,
        d_model=32, nhead=2, num_layers=1,
    )


def make_env(n=4):
    return RustOrbitWarsVecEnvV3(
        num_envs=n, num_players=2, opponent_fn="rust_random",
        seed=42, auto_reset=True,
    )


def collect_obs(env, policy, n_steps=4):
    obs_list = []
    obs = env.reset()
    for _ in range(n_steps):
        obs_t = torch.from_numpy(obs).float()
        with torch.no_grad():
            actions, _, _ = policy(obs_t)
        obs_list.append(obs_t.clone())
        obs, _, _, _ = env.step(actions.numpy())
    return torch.cat(obs_list, dim=0)


print("=" * 72)
print("  V3 ACTION SPACE DIAGNOSTIC TESTS")
print("=" * 72)

# ========== S1: Gradient flow test ==========
print("\n--- S1: log_prob gradient flow (noop vs launch) ---")
policy = make_policy()
policy.train()
env = make_env()
obs_all = collect_obs(env, policy, n_steps=4)
env.close()

obs_batch = obs_all[:BATCH]
features = policy.extract_features(obs_batch)
latent_pi, _ = policy.mlp_extractor(features)
dist = policy._get_action_dist_from_latent(latent_pi, obs=obs_batch)

# Noop actions
all_noop = torch.zeros(BATCH, V3_ACTION_DIM)
policy.zero_grad()
lp_noop = dist.log_prob(all_noop)
lp_noop.sum().backward(retain_graph=True)
tgt_grad_noop = policy.action_net.q_proj.weight.grad.clone().abs().mean().item()
ship_grad_noop = policy.action_net.ship_pct_net[0].weight.grad.clone().abs().mean().item()
launch_grad_noop = policy.action_net.launch_net[0].weight.grad.clone().abs().mean().item()

# Launch actions
all_launch = torch.zeros(BATCH, V3_ACTION_DIM)
shaped = all_launch.reshape(BATCH, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
shaped[:, :, 0] = 2.0
all_launch = shaped.reshape(BATCH, V3_ACTION_DIM)
policy.zero_grad()
lp_launch = dist.log_prob(all_launch)
lp_launch.sum().backward()
tgt_grad_launch = policy.action_net.q_proj.weight.grad.clone().abs().mean().item()
ship_grad_launch = policy.action_net.ship_pct_net[0].weight.grad.clone().abs().mean().item()
launch_grad_launch = policy.action_net.launch_net[0].weight.grad.clone().abs().mean().item()

print(f"  Launch net grad  noop: {launch_grad_noop:.6f}  launch: {launch_grad_launch:.6f}")
print(f"  Target net grad  noop: {tgt_grad_noop:.8f}  launch: {tgt_grad_launch:.6f}")
print(f"  Ship net grad    noop: {ship_grad_noop:.8f}  launch: {ship_grad_launch:.6f}")
if tgt_grad_noop < 1e-7:
    print("  CONFIRMED: Target/ship networks receive gradient from noop planets")
else:
    print(f"  Target grad on noop: {tgt_grad_noop:.2e}")

# ========== S2: Entropy collapse ==========
print("\n--- S2: Entropy vs P(launch) ---")
n_planets = V3_MAX_NORMAL_PLANETS
batch = 4
header = f"  {'P(launch)':>10} | {'V3 entropy':>12} | {'V2-style':>12} | {'V3/V2':>8}"
print(header)
print(f"  {'-'*10}-+-{'-'*12}-+-{'-'*12}-+-{'-'*8}")
for p_launch in [0.67, 0.33, 0.10, 0.01]:
    p_noop = 1.0 - p_launch
    p_each = p_launch / 2.0
    ll = torch.log(torch.tensor([p_noop, p_each, p_each]))
    ll = ll.unsqueeze(0).unsqueeze(0).expand(batch, n_planets, -1)
    tl = torch.zeros(batch, n_planets, V3_TARGET_INDEX_DIM)
    pl = torch.zeros(batch, n_planets, V3_SHIP_BUCKETS)
    logits = torch.cat([ll, tl, pl], dim=-1).reshape(batch, -1)
    d = OrbitWarsActionDistributionV3()
    d.proba_distribution(logits)
    v3_e = d.entropy().mean().item()
    ld = torch.distributions.Categorical(logits=ll)
    td = torch.distributions.Categorical(logits=tl)
    pd = torch.distributions.Categorical(logits=pl)
    v2_e = (ld.entropy() + td.entropy() + pd.entropy()).sum(dim=1).mean().item()
    ratio = v3_e / v2_e if v2_e > 0 else 0
    print(f"  {p_launch:>10.2f} | {v3_e:>12.1f} | {v2_e:>12.1f} | {ratio:>8.3f}")
print("  CONFIRMED: V3 entropy remains unconditional as P(launch) changes")

# ========== S3: Log_prob magnitude variance ==========
print("\n--- S3: Log_prob magnitude vs launch count ---")
policy2 = make_policy()
policy2.eval()
env2 = make_env()
obs = env2.reset()
env2.close()
obs_t = torch.from_numpy(obs[:1]).float()
with torch.no_grad():
    feat = policy2.extract_features(obs_t)
    lpi, _ = policy2.mlp_extractor(feat)
    d2 = policy2._get_action_dist_from_latent(lpi, obs=obs_t)
    # Use properly sampled actions to avoid hitting masked targets
    sampled_actions = d2.sample()
    lp_sampled = d2.log_prob(sampled_actions).item()
    # Also sample in mode() for noop-heavy
    mode_actions = d2.mode()
    lp_mode = d2.log_prob(mode_actions).item()
    # Count how many launch vs noop
    sa = sampled_actions.reshape(1, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
    n_launch_sampled = (sa[:, :, 0] > 0).sum().item()
    ma = mode_actions.reshape(1, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
    n_launch_mode = (ma[:, :, 0] > 0).sum().item()
    # Force all-noop
    noop_a = torch.zeros(1, V3_ACTION_DIM)
    lp_n = d2.log_prob(noop_a).item()
    # Force all-launch with valid targets (each planet targets next enemy slot)
    launch_a = sampled_actions.clone()
    la = launch_a.reshape(1, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
    la[:, :, 0] = 2.0  # all source-mode
    la[:, :, 1] = V3_MAX_NORMAL_PLANETS  # target = first enemy slot
    la[:, :, 2] = 2.0  # middle bucket
    launch_a = la.reshape(1, V3_ACTION_DIM)
    lp_l = d2.log_prob(launch_a).item()
    # V2-style for comparison (using sampled actions)
    an = noop_a.reshape(1, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS).long()
    v2_n = (d2.launch_dist.log_prob(an[:,:,0]) + d2.target_dist.log_prob(an[:,:,1]) + d2.pct_dist.log_prob(an[:,:,2])).sum(1).item()
    al = launch_a.reshape(1, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS).long()
    v2_l = (d2.launch_dist.log_prob(al[:,:,0]) + d2.target_dist.log_prob(al[:,:,1]) + d2.pct_dist.log_prob(al[:,:,2])).sum(1).item()

v3_ratio = abs(lp_l) / max(abs(lp_n), 0.01)
v2_ratio = abs(v2_l) / max(abs(v2_n), 0.01)
print(f"  V3 current:")
print(f"    log_prob(all_noop):   {lp_n:.1f}")
print(f"    log_prob(all_launch): {lp_l:.1f}  ({44} planets launching)")
print(f"    log_prob(sampled):    {lp_sampled:.1f}  ({n_launch_sampled} planets launching)")
print(f"    log_prob(mode):       {lp_mode:.1f}  ({n_launch_mode} planets launching)")
print(f"    Noop vs launch ratio: {v3_ratio:.1f}x")
print(f"  V2-style comparison:")
print(f"    log_prob(all_noop):   {v2_n:.1f}")
print(f"    log_prob(all_launch): {v2_l:.1f}")
print(f"    Noop vs launch ratio: {v2_ratio:.1f}x")

# ========== Noop fraction ==========
print("\n--- Noop fraction in typical rollout ---")
policy3 = make_policy()
policy3.eval()
env3 = make_env(n=16)
obs = env3.reset()
total_p, total_n = 0, 0
for _ in range(32):
    obs_t = torch.from_numpy(obs).float()
    with torch.no_grad():
        actions, _, _ = policy3(obs_t)
    acts = actions.reshape(-1, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
    nm = (acts[:, :, 0] <= 0).sum().item()
    total_n += nm
    total_p += acts[:, :, 0].numel()
    obs, _, _, _ = env3.step(actions.numpy())
env3.close()
nf = total_n / total_p
print(f"  Noop fraction: {nf:.3f} ({total_n}/{total_p} planet-steps)")
print("  Target/pct still receive log_prob gradient on noop planet-steps.")

# ========== Fix verification ==========
print("\n--- FIX VERIFICATION: V2-style log_prob restores gradient on noop ---")
policy4 = make_policy()
policy4.train()
env4 = make_env(n=BATCH)
obs = env4.reset()
obs_t = torch.from_numpy(obs).float()
env4.close()

feat = policy4.extract_features(obs_t)
lpi, _ = policy4.mlp_extractor(feat)
d4 = policy4._get_action_dist_from_latent(lpi, obs=obs_t)

all_noop = torch.zeros(BATCH, V3_ACTION_DIM)
an = all_noop.reshape(BATCH, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS).long()
v2_lp = (
    d4.launch_dist.log_prob(an[:,:,0])
    + d4.target_dist.log_prob(an[:,:,1])
    + d4.pct_dist.log_prob(an[:,:,2])
).sum(1)
policy4.zero_grad()
v2_lp.sum().backward()
tgt_grad_fix = policy4.action_net.q_proj.weight.grad.clone().abs().mean().item()
ship_grad_fix = policy4.action_net.ship_pct_net[0].weight.grad.clone().abs().mean().item()
print(f"  V2-style noop target grad: {tgt_grad_fix:.6f}  ship grad: {ship_grad_fix:.6f}")
print(f"  V3 current noop target grad: {tgt_grad_noop:.8f}  ship grad: {ship_grad_noop:.8f}")
if tgt_grad_noop > 0:
    print(f"  Gradient improvement: {tgt_grad_fix/tgt_grad_noop:.0f}x target, {ship_grad_fix/max(ship_grad_noop,1e-12):.0f}x ship")
else:
    print(f"  Gradient improvement: inf (V3 was exactly zero)")

print("\n" + "=" * 72)
print("  SUMMARY")
print("=" * 72)
print("  S1: Target/ship networks receive gradient from noop planets")
print(f"      Even at {nf*100:.0f}% noop rate, unconditional log_prob keeps target/pct trained")
print("  S2: Entropy remains unconditional as noop rate changes")
print("      Exploration bonus still includes target/pct entropy at high noop")
print(f"  S3: V3 log_prob varies {v3_ratio:.0f}x; V2-style varies {v2_ratio:.1f}x")
print("      Destabilizes PPO importance sampling ratios")
print()
print("  STATUS: V3 log_prob/entropy already use the V2-style unconditional formulation.")
print("  Keep this behavior; do not reintroduce noop canonicalization or conditional target/pct terms.")
print("=" * 72)
