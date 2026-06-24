use crate::env::{OrbitEnv, ACTION_DIM, MAX_ACTIONS, SHIP_SPEED};
use crate::env_v3::{
    action_target_capture_cost, BoardSpec, V3StepCaches, V3_ACTION_DIM,
    V3_ACTION_LOGITS_PER_PLANET, V3_LAUNCH_CHOICES, V3_MAX_NORMAL_PLANETS, V3_OBS_DIM,
    V3_SHIP_BUCKETS, V3_SOURCE_MODE_PCTS, V3_TARGET_INDEX_DIM, V3_TARGET_MODE_PCTS,
};
use crate::eval;
use crate::rule_agents;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

#[derive(Clone)]
pub struct MctsConfig {
    pub num_candidates: usize,
    pub num_rollouts: usize,
    pub rollout_horizon: usize,
    pub rollout_type: u8,
    pub seed: u64,
    pub opponent_agent: String,
    pub rollout_agents: Vec<String>,
    pub rollout_aggregate: String,
    pub candidate_rule_agent: String,
    /// Skip evaluating candidates whose action row is identical to an earlier
    /// one. Only valid when rollouts are deterministic: duplicates would get
    /// different rollout seeds, so stochastic rollouts must keep them.
    pub dedup_candidates: bool,
}

pub struct MctsResult {
    pub best_action: Vec<f32>,
    pub best_value: f32,
    pub best_candidate_idx: usize,
    pub candidate_values: Vec<f32>,
}

pub struct CandidateObservationResult {
    pub candidate_actions: Vec<f32>,
    pub immediate_obs: Vec<f32>,
    pub rollout_obs: Vec<f32>,
    pub immediate_eval: Vec<eval::EvalBreakdown>,
    pub rollout_eval: Vec<eval::EvalBreakdown>,
    pub immediate_terminal: Vec<bool>,
    pub rollout_terminal: Vec<bool>,
    pub immediate_rewards: Vec<f32>,
    pub rollout_rewards: Vec<f32>,
    pub rollout_count: usize,
    pub rollout_agents: Vec<String>,
}

pub struct BudgetedSearchConfig {
    pub num_candidates: usize,
    pub rollout_horizon: usize,
    pub rollout_type: u8,
    pub opponent_agent: String,
    pub seed: u64,
    pub candidate_rule_agent: String,
    pub selection_margin: f32,
    pub immediate_value_weight: f32,
    pub remaining_sec: f64,
    pub opening_active: bool,
    pub opening_factor: f64,
    pub aggressive_opp: bool,
    pub aggressive_2p_only: bool,
    pub aggressive_min_remaining_sec: f64,
    pub aggressive_step_min: usize,
    pub aggressive_step_max: usize,
    pub aggressive_w_quiet_ahead: f32,
    pub aggressive_w_quiet_even: f32,
    pub aggressive_w_quiet_behind: f32,
    pub aggressive_w_attack: f32,
    pub aggressive_w_attack_behind: f32,
    pub budgeted_search: bool,
    pub budgeted_2p_only: bool,
    pub budgeted_step_min: usize,
    pub budgeted_step_max: usize,
    pub budgeted_always_review: bool,
    pub budgeted_review_gap: f32,
    pub budgeted_pressure_lookback: f32,
    pub verify_horizon: usize,
    pub verify_weight: f32,
    pub verify_min_remaining_sec: f64,
    pub extra_candidates: usize,
    pub extra_horizon: usize,
    pub extra_rounds: usize,
    pub extra_max_rounds: usize,
    pub extra_min_remaining_sec: f64,
    pub extra_seed_delta: u64,
    pub extra_use_alt_seed: bool,
    pub extra_aggressive: bool,
    pub extra_accept_margin: f32,
    pub extra_pressure_margin: f32,
    pub extra_conservative_margin: f32,
    pub extra_mode_margin: bool,
    pub bundle_meta: bool,
    pub bundle_arrival_slack: f64,
    pub bundle_bonus_scale: f32,
    pub bundle_exposure_penalty: f32,
    pub underkill_penalty: bool,
    pub underkill_scale_2p: f32,
    pub underkill_scale_4p: f32,
    pub underkill_cap: f32,
    pub underkill_min_margin: f32,
    pub underkill_high_value_relief: f32,
    pub underkill_repair_mutations: bool,
    pub bundle_completion_mutations: bool,
    pub move_audit: bool,
    pub move_audit_horizon: usize,
    pub move_audit_min_remaining_sec: f64,
    pub move_audit_max_candidates: usize,
    pub move_audit_accept_margin: f32,
    pub iterative_budget: bool,
    pub local_mutations: bool,
    pub local_mutation_limit: usize,
    pub opportunity_map: bool,
    pub raw_launch_mutations: bool,
    pub kingmaking_penalty: bool,
    pub kingmaking_scale_4p: f32,
    pub kingmaking_cap: f32,
}

pub struct BudgetedSearchResult {
    pub selected_action: Vec<f32>,
    pub selected_idx: isize,
    pub selected_score: f32,
    pub scores: Vec<f32>,
    pub base_scores: Vec<f32>,
    pub candidate_actions: Vec<f32>,
    pub used_aggressive: bool,
    pub used_verify: bool,
    pub used_extra: bool,
    pub used_local_mutation: bool,
    pub used_move_audit: bool,
    pub budget_rounds: usize,
    pub reviewed: bool,
    pub mode: &'static str,
    pub phase: &'static str,
}

struct CandidateScorePack {
    actions: Vec<Vec<f32>>,
    scores: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TacticalMode {
    Ahead,
    Even,
    Behind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TacticalPhase {
    Opening,
    Mid,
    Late,
    Terminal,
}

#[derive(Clone, Copy, Debug)]
struct ActionMeta {
    hostile: i32,
    neutral: i32,
    pressure: f32,
    bundle_pressure: f32,
    viable_bundles: i32,
    max_bundle_sources: i32,
    source_exposure: f32,
}

#[derive(Clone, Debug)]
struct OpportunityEntry {
    src_slot: usize,
    target_raw: usize,
    bucket: usize,
    score: f32,
    source_safety: f32,
    post_capture: f32,
    pressure_kind: f32,
}

struct OpportunityMap {
    best_by_source: Vec<Option<OpportunityEntry>>,
    ranked: Vec<OpportunityEntry>,
}

#[derive(Clone, Copy, Debug)]
struct LaunchInfo {
    src_slot: usize,
    src_idx: usize,
    target_raw: usize,
    target_idx: usize,
    launch_mode: usize,
    bucket: usize,
    arrival_eta: f64,
    max_speed_eta: f64,
    send: f32,
}

#[derive(Clone, Debug)]
struct UnderkillBundle {
    target_raw: usize,
    target_idx: usize,
    rows: Vec<LaunchInfo>,
    required: f64,
    total_send: f64,
    mean_eta: f64,
    deficit: f64,
}

struct PlanetDistribution {
    launch_probs: [f32; V3_LAUNCH_CHOICES],
    target_probs: Vec<f32>,
    bucket_probs: [f32; V3_SHIP_BUCKETS],
    greedy_launch: usize,
    greedy_target: usize,
    greedy_bucket: usize,
    p_launch: f32,
}

struct CandidateAction {
    action_row: Vec<f32>,
}

fn angle_delta(a: f64, b: f64) -> f64 {
    let two_pi = std::f64::consts::PI * 2.0;
    let mut d = (a - b).rem_euclid(two_pi);
    if d > std::f64::consts::PI {
        d = two_pi - d;
    }
    d
}

fn nearest_source_pct_bucket(ships: f64, source_ships: f64) -> usize {
    if source_ships <= 0.0 {
        return 0;
    }
    let frac = (ships / source_ships).clamp(0.0, 1.0);
    let mut best = 0usize;
    let mut best_delta = f64::INFINITY;
    for (idx, pct) in V3_SOURCE_MODE_PCTS.iter().copied().enumerate() {
        let delta = (frac - pct).abs();
        if delta < best_delta {
            best = idx;
            best_delta = delta;
        }
    }
    best
}

fn rule_agent_candidate(
    env: &OrbitEnv,
    board_spec: &BoardSpec,
    player_id: i32,
    agent_name: &str,
) -> Option<Vec<f32>> {
    if agent_name.is_empty() || player_id < 0 || player_id as usize >= env.num_agents {
        return None;
    }

    let p_idx = player_id as usize;
    let caches = env.compute_v3_step_caches(board_spec);
    let mine = &caches.mine[p_idx];
    let enemy = &caches.enemy[p_idx];
    let mut agent = rule_agents::get_rule_agent(agent_name);
    let moves = agent.act(env, player_id, &caches.base);
    if moves.is_empty() {
        return None;
    }

    let mut out = vec![0.0f32; V3_ACTION_DIM];
    for (src_id, angle, ships) in moves.into_iter().take(V3_MAX_NORMAL_PLANETS) {
        let Some(src_slot) = mine
            .iter()
            .take(V3_MAX_NORMAL_PLANETS)
            .position(|&idx| env.planets[idx].id == src_id)
        else {
            continue;
        };
        let src_idx = mine[src_slot];
        let src = &env.planets[src_idx];
        if src.ships < 1.0 || ships <= 0.0 {
            continue;
        }

        let mut best_target: Option<(usize, f64)> = None;
        for (target_slot, &tgt_idx) in mine.iter().take(V3_MAX_NORMAL_PLANETS).enumerate() {
            if tgt_idx == src_idx {
                continue;
            }
            let (route_angle, _) = rule_agents::lead_target_angle(env, src_idx, tgt_idx, ships);
            let delta = angle_delta(angle, route_angle);
            if best_target.map_or(true, |(_, best)| delta < best) {
                best_target = Some((target_slot, delta));
            }
        }
        for (enemy_slot, &tgt_idx) in enemy.iter().take(V3_MAX_NORMAL_PLANETS).enumerate() {
            let (route_angle, _) = rule_agents::lead_target_angle(env, src_idx, tgt_idx, ships);
            let delta = angle_delta(angle, route_angle);
            let target_slot = V3_MAX_NORMAL_PLANETS + enemy_slot;
            if best_target.map_or(true, |(_, best)| delta < best) {
                best_target = Some((target_slot, delta));
            }
        }

        let Some((target_slot, _)) = best_target else {
            continue;
        };
        out[src_slot * 3] = 2.0;
        out[src_slot * 3 + 1] = target_slot as f32;
        out[src_slot * 3 + 2] = nearest_source_pct_bucket(ships, src.ships) as f32;
    }

    if out.chunks_exact(3).any(|row| row[0] > 0.0) {
        Some(out)
    } else {
        None
    }
}

fn push_candidate_if_new(candidates: &mut Vec<CandidateAction>, action_row: Vec<f32>) {
    if candidates.iter().any(|c| c.action_row == action_row) {
        return;
    }
    candidates.push(CandidateAction { action_row });
}

fn masked_softmax(logits: &[f32], mask: Option<&[f32]>, out: &mut [f32]) {
    let n = logits.len();
    let mut max_val = f32::NEG_INFINITY;
    for i in 0..n {
        let valid = match mask {
            Some(m) => m[i] >= 0.0,
            None => true,
        };
        if valid && logits[i] > max_val {
            max_val = logits[i];
        }
    }
    if max_val == f32::NEG_INFINITY {
        max_val = 0.0;
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        let valid = match mask {
            Some(m) => m[i] >= 0.0,
            None => true,
        };
        if valid {
            let v = (logits[i] - max_val).exp();
            out[i] = v;
            sum += v;
        } else {
            out[i] = 0.0;
        }
    }
    if sum > 0.0 {
        for v in out[..n].iter_mut() {
            *v /= sum;
        }
    }
}

fn argmax(probs: &[f32]) -> usize {
    let mut best_idx = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in probs.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

fn decode_planet_distributions(logits: &[f32], target_mask: &[f32]) -> Vec<PlanetDistribution> {
    let mut dists = Vec::with_capacity(V3_MAX_NORMAL_PLANETS);

    for p in 0..V3_MAX_NORMAL_PLANETS {
        let base = p * V3_ACTION_LOGITS_PER_PLANET;
        let launch_logits = &logits[base..base + V3_LAUNCH_CHOICES];
        let target_logits =
            &logits[base + V3_LAUNCH_CHOICES..base + V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM];
        let bucket_logits = &logits
            [base + V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM..base + V3_ACTION_LOGITS_PER_PLANET];

        let planet_mask = &target_mask[p * V3_TARGET_INDEX_DIM..(p + 1) * V3_TARGET_INDEX_DIM];

        let mut launch_probs = [0.0f32; V3_LAUNCH_CHOICES];
        masked_softmax(launch_logits, None, &mut launch_probs);

        let mut target_probs = vec![0.0f32; V3_TARGET_INDEX_DIM];
        masked_softmax(target_logits, Some(planet_mask), &mut target_probs);

        let mut bucket_probs = [0.0f32; V3_SHIP_BUCKETS];
        masked_softmax(bucket_logits, None, &mut bucket_probs);

        let greedy_launch = argmax(&launch_probs);
        let greedy_target = argmax(&target_probs);
        let greedy_bucket = argmax(&bucket_probs);
        let p_launch = 1.0 - launch_probs[0];

        dists.push(PlanetDistribution {
            launch_probs,
            target_probs,
            bucket_probs,
            greedy_launch,
            greedy_target,
            greedy_bucket,
            p_launch,
        });
    }
    dists
}

fn sample_categorical(probs: &[f32], rng: &mut ChaCha8Rng) -> usize {
    let r: f32 = rng.gen();
    let mut cumsum = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cumsum += p;
        if r < cumsum {
            return i;
        }
    }
    probs.len() - 1
}

fn sample_categorical_tempered(probs: &[f32], rng: &mut ChaCha8Rng, temperature: f32) -> usize {
    let temperature = temperature.max(0.05);
    let mut weights = vec![0.0f32; probs.len()];
    let mut sum = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        let w = p.max(0.0).powf(1.0 / temperature);
        weights[i] = w;
        sum += w;
    }
    if sum <= 0.0 {
        return sample_categorical(probs, rng);
    }
    for w in weights.iter_mut() {
        *w /= sum;
    }
    sample_categorical(&weights, rng)
}

fn sample_tail_categorical(probs: &[f32], rng: &mut ChaCha8Rng) -> usize {
    let mut ranked: Vec<(usize, f32)> = probs
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, p)| *p > 0.0)
        .collect();
    if ranked.is_empty() {
        return 0;
    }
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let start = if ranked.len() >= 4 { 1 } else { 0 };
    let end = ranked.len().min(8).max(start + 1);
    let window = &ranked[start..end];
    let inv_sum: f32 = window.iter().map(|(_, p)| 1.0 / p.max(1.0e-6)).sum();
    let mut r: f32 = rng.gen::<f32>() * inv_sum;
    for &(idx, p) in window {
        r -= 1.0 / p.max(1.0e-6);
        if r <= 0.0 {
            return idx;
        }
    }
    window[window.len() - 1].0
}

fn sampled_candidate(
    dists: &[PlanetDistribution],
    rng: &mut ChaCha8Rng,
    temperature: f32,
    tail: bool,
) -> Vec<f32> {
    let mut sampled = vec![0.0f32; V3_ACTION_DIM];
    for p in 0..V3_MAX_NORMAL_PLANETS {
        let launch = if tail {
            sample_tail_categorical(&dists[p].launch_probs, rng)
        } else {
            sample_categorical_tempered(&dists[p].launch_probs, rng, temperature)
        };
        sampled[p * 3] = launch as f32;
        if launch > 0 {
            sampled[p * 3 + 1] = if tail {
                sample_tail_categorical(&dists[p].target_probs, rng) as f32
            } else {
                sample_categorical_tempered(&dists[p].target_probs, rng, temperature) as f32
            };
            sampled[p * 3 + 2] = if tail {
                sample_tail_categorical(&dists[p].bucket_probs, rng) as f32
            } else {
                sample_categorical_tempered(&dists[p].bucket_probs, rng, temperature) as f32
            };
        }
    }
    sampled
}

fn generate_candidates(
    env: &OrbitEnv,
    board_spec: &BoardSpec,
    player_id: i32,
    dists: &[PlanetDistribution],
    config: &MctsConfig,
    rng: &mut ChaCha8Rng,
) -> Vec<CandidateAction> {
    let mut candidates = Vec::with_capacity(config.num_candidates);

    // Candidate 0: greedy
    let mut greedy = vec![0.0f32; V3_ACTION_DIM];
    for p in 0..V3_MAX_NORMAL_PLANETS {
        greedy[p * 3] = dists[p].greedy_launch as f32;
        greedy[p * 3 + 1] = dists[p].greedy_target as f32;
        greedy[p * 3 + 2] = dists[p].greedy_bucket as f32;
    }
    candidates.push(CandidateAction {
        action_row: greedy.clone(),
    });

    // Rule-agent candidates, in priority order. `candidate_rule_agent` is a
    // comma-separated list (e.g. "producer,penguin"); each name contributes one
    // candidate, inserted right after greedy so list order == candidate rank.
    for rule_name in config.candidate_rule_agent.split(',') {
        let rule_name = rule_name.trim();
        if rule_name.is_empty() {
            continue;
        }
        if candidates.len() >= config.num_candidates {
            break;
        }
        if let Some(rule_row) = rule_agent_candidate(env, board_spec, player_id, rule_name) {
            push_candidate_if_new(&mut candidates, rule_row);
        }
    }

    if candidates.len() < config.num_candidates {
        candidates.push(CandidateAction {
            action_row: vec![0.0f32; V3_ACTION_DIM],
        });
    }

    if candidates.len() < config.num_candidates {
        let mut full_send = vec![0.0f32; V3_ACTION_DIM];
        for p in 0..V3_MAX_NORMAL_PLANETS {
            if dists[p].p_launch > 0.0 {
                full_send[p * 3] = 2.0;
                full_send[p * 3 + 1] = dists[p].greedy_target as f32;
                full_send[p * 3 + 2] = (V3_SHIP_BUCKETS - 1) as f32;
            }
        }
        candidates.push(CandidateAction {
            action_row: full_send,
        });
    }

    if candidates.len() < config.num_candidates {
        candidates.push(CandidateAction {
            action_row: sampled_candidate(dists, rng, 0.7, false),
        });
    }

    if candidates.len() < config.num_candidates {
        candidates.push(CandidateAction {
            action_row: sampled_candidate(dists, rng, 1.5, true),
        });
    }

    // Identify borderline planets sorted by uncertainty
    let mut borderline: Vec<(usize, f32)> = Vec::new();
    for p in 0..V3_MAX_NORMAL_PLANETS {
        let pl = dists[p].p_launch;
        if pl > 0.15 && pl < 0.85 {
            let uncertainty = pl.min(1.0 - pl);
            borderline.push((p, uncertainty));
        }
    }
    borderline.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Generate candidates by flipping borderline launch decisions
    for &(planet_idx, _) in borderline.iter().take(config.num_candidates - 1) {
        let mut variant = greedy.clone();
        if dists[planet_idx].greedy_launch == 0 {
            // Flip to launch: pick best non-zero mode
            let best_mode =
                if dists[planet_idx].launch_probs[1] >= dists[planet_idx].launch_probs[2] {
                    1
                } else {
                    2
                };
            variant[planet_idx * 3] = best_mode as f32;
            variant[planet_idx * 3 + 1] = dists[planet_idx].greedy_target as f32;
            variant[planet_idx * 3 + 2] = dists[planet_idx].greedy_bucket as f32;
        } else {
            // Flip to no-launch
            variant[planet_idx * 3] = 0.0;
        }
        candidates.push(CandidateAction {
            action_row: variant,
        });
    }

    // Fill remaining with samples from the policy distribution
    while candidates.len() < config.num_candidates {
        let mut sampled = vec![0.0f32; V3_ACTION_DIM];
        for p in 0..V3_MAX_NORMAL_PLANETS {
            let launch = sample_categorical(&dists[p].launch_probs, rng);
            sampled[p * 3] = launch as f32;
            if launch > 0 {
                sampled[p * 3 + 1] = sample_categorical(&dists[p].target_probs, rng) as f32;
                sampled[p * 3 + 2] = sample_categorical(&dists[p].bucket_probs, rng) as f32;
            }
        }
        candidates.push(CandidateAction {
            action_row: sampled,
        });
    }

    candidates
}

fn fill_random_actions(
    env: &mut OrbitEnv,
    player_id: i32,
    out: &mut [f32],
    caches: &V3StepCaches,
    rollout_type: u8,
) {
    out.iter_mut().for_each(|v| *v = 0.0);
    let p_idx = player_id as usize;
    if p_idx >= 4 {
        return;
    }
    let mine = &caches.mine[p_idx];
    let enemy = &caches.enemy[p_idx];
    let n_mine = mine.len().min(V3_MAX_NORMAL_PLANETS);
    let n_enemy = enemy.len().min(V3_MAX_NORMAL_PLANETS);
    if n_mine == 0 || n_mine + n_enemy <= 1 {
        return;
    }

    let mut targets = Vec::with_capacity(n_mine + n_enemy);
    for slot in 0..n_mine {
        targets.push(slot);
    }
    for slot in 0..n_enemy {
        targets.push(V3_MAX_NORMAL_PLANETS + slot);
    }

    let launch_prob = match rollout_type {
        1 => 0.8,
        _ => 0.5,
    };

    for src_slot in 0..n_mine {
        if !env.opp_rng.gen_bool(launch_prob) {
            continue;
        }
        let src_idx = mine[src_slot];
        if env.planets[src_idx].ships < 1.0 {
            continue;
        }
        let mut target = targets[env.opp_rng.gen_range(0..targets.len())];
        if target == src_slot && targets.len() > 1 {
            target = targets[(env.opp_rng.gen_range(0..targets.len() - 1) + 1) % targets.len()];
        }
        out[src_slot * 3] = 2.0;
        out[src_slot * 3 + 1] = target as f32;
        out[src_slot * 3 + 2] = env.opp_rng.gen_range(0..V3_SHIP_BUCKETS as u32) as f32;
    }
}

fn score_state(env: &OrbitEnv, board_spec: &BoardSpec, player_id: i32) -> f32 {
    eval::advanced_score_state(env, &board_spec, player_id)
}

fn terminal_reward_to_prob(reward: f32) -> f32 {
    if reward > 0.0 {
        1.0
    } else if reward < 0.0 {
        0.0
    } else {
        0.5
    }
}

fn heuristic_probability(
    row: &eval::EvalBreakdown,
    opening_active: bool,
    opening_factor: f64,
) -> f32 {
    eval::calibrated_value_01_with_opening(row, opening_active, opening_factor)
        .unwrap_or(row.value_01)
        .clamp(0.0, 1.0) as f32
}

fn aggregate_prob_values(values: &[f32], aggregate: &str) -> f32 {
    if values.is_empty() {
        return 0.5;
    }
    match aggregate {
        "mean" | "avg" | "average" => values.iter().sum::<f32>() / values.len() as f32,
        "max" | "maximum" => values.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        "median" => {
            let mut sorted = values.to_vec();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mid = sorted.len() / 2;
            if sorted.len() % 2 == 0 {
                (sorted[mid - 1] + sorted[mid]) * 0.5
            } else {
                sorted[mid]
            }
        }
        _ => values.iter().copied().fold(f32::INFINITY, f32::min),
    }
}

fn score_candidate_pack(
    env: &OrbitEnv,
    board_spec: &BoardSpec,
    player_id: i32,
    logits: &[f32],
    target_mask: &[f32],
    num_candidates: usize,
    rollout_horizon: usize,
    opponent_agent: &str,
    seed: u64,
    cfg: &BudgetedSearchConfig,
    mode: TacticalMode,
    phase: TacticalPhase,
    caches: &V3StepCaches,
) -> CandidateScorePack {
    let mcts_cfg = MctsConfig {
        num_candidates,
        num_rollouts: 1,
        rollout_horizon,
        rollout_type: cfg.rollout_type,
        seed,
        opponent_agent: opponent_agent.to_string(),
        rollout_agents: Vec::new(),
        rollout_aggregate: "min".to_string(),
        candidate_rule_agent: cfg.candidate_rule_agent.clone(),
        dedup_candidates: false,
    };
    let result = candidate_observations(env, board_spec, player_id, logits, target_mask, &mcts_cfg);
    let k = result.immediate_terminal.len();
    let rollout_count = result.rollout_count.max(1);
    let mut actions = Vec::with_capacity(k);
    for row in result.candidate_actions.chunks_exact(V3_ACTION_DIM).take(k) {
        actions.push(row.to_vec());
    }

    let mut scores = Vec::with_capacity(k);
    let w = cfg.immediate_value_weight.clamp(0.0, 1.0);

    for i in 0..k {
        let immediate = if result.immediate_terminal[i] {
            terminal_reward_to_prob(result.immediate_rewards[i])
        } else {
            heuristic_probability(
                &result.immediate_eval[i],
                cfg.opening_active,
                cfg.opening_factor,
            )
        };

        let mut per_rollout = Vec::with_capacity(rollout_count);
        for j in 0..rollout_count {
            let ridx = i * rollout_count + j;
            if ridx >= result.rollout_eval.len() {
                continue;
            }
            let value = if result.rollout_terminal.get(ridx).copied().unwrap_or(false) {
                terminal_reward_to_prob(result.rollout_rewards.get(ridx).copied().unwrap_or(0.0))
            } else {
                heuristic_probability(
                    &result.rollout_eval[ridx],
                    cfg.opening_active,
                    cfg.opening_factor,
                )
            };
            per_rollout.push(value);
        }
        let rollout = aggregate_prob_values(&per_rollout, "min");
        scores.push(w * immediate + (1.0 - w) * rollout);
    }
    apply_underkill_penalties(
        env,
        player_id,
        &actions,
        &mut scores,
        cfg,
        mode,
        phase,
        caches,
    );
    apply_kingmaking_penalties(
        env,
        player_id,
        &actions,
        &mut scores,
        cfg,
        mode,
        phase,
        caches,
    );

    CandidateScorePack { actions, scores }
}

fn score_explicit_actions(
    env: &OrbitEnv,
    board_spec: &BoardSpec,
    player_id: i32,
    actions: &[Vec<f32>],
    rollout_horizon: usize,
    opponent_agent: &str,
    seed: u64,
    cfg: &BudgetedSearchConfig,
    mode: TacticalMode,
    phase: TacticalPhase,
    caches: &V3StepCaches,
) -> Vec<f32> {
    if actions.is_empty() || player_id < 0 || player_id as usize >= env.num_agents {
        return Vec::new();
    }
    let num_agents = env.num_agents;
    let opponent_bufs = build_opponent_buffers(env, board_spec, player_id, opponent_agent);
    let rollout_cfg = MctsConfig {
        num_candidates: actions.len(),
        num_rollouts: 1,
        rollout_horizon,
        rollout_type: cfg.rollout_type,
        seed,
        opponent_agent: opponent_agent.to_string(),
        rollout_agents: Vec::new(),
        rollout_aggregate: "min".to_string(),
        candidate_rule_agent: cfg.candidate_rule_agent.clone(),
        dedup_candidates: false,
    };
    let rollout_agents = effective_rollout_agents(&rollout_cfg);
    let w = cfg.immediate_value_weight.clamp(0.0, 1.0);

    let mut scores: Vec<f32> = actions
        .par_iter()
        .enumerate()
        .map(|(idx, action)| {
            if action.len() != V3_ACTION_DIM {
                return 0.0;
            }
            let mut env_clone = env.clone();
            let pre_caches = env_clone.compute_v3_step_caches_no_expansions(board_spec);
            let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
            for p in 0..num_agents {
                for a in 0..MAX_ACTIONS {
                    action_bufs[p][a * 3] = -1.0;
                }
            }
            env_clone.compile_v3_action_row_with_caches(
                player_id,
                action,
                &mut action_bufs[player_id as usize],
                &pre_caches,
            );
            env_clone.append_v3_comet_evacuations(
                player_id as usize,
                &mut action_bufs[player_id as usize],
            );
            for p in 0..num_agents {
                if p != player_id as usize {
                    action_bufs[p] = opponent_bufs[p];
                }
            }
            let mut action_refs: Vec<&[f64]> = Vec::with_capacity(num_agents);
            for p in 0..num_agents {
                action_refs.push(&action_bufs[p][..]);
            }
            env_clone.step(&action_refs);

            let immediate = if env_clone.done {
                terminal_reward_to_prob(env_clone.rewards[player_id as usize])
            } else {
                let immediate_caches = env_clone.compute_v3_step_caches(board_spec);
                let b = eval::advanced_eval(
                    &env_clone,
                    Some(board_spec),
                    Some(&immediate_caches),
                    player_id as usize,
                    eval::AdvancedEvalConfig::default(),
                );
                heuristic_probability(&b, cfg.opening_active, cfg.opening_factor)
            };

            let mut per_rollout = Vec::with_capacity(rollout_agents.len());
            for (agent_idx, rollout_agent) in rollout_agents.iter().enumerate() {
                let mut rollout_env = env_clone.clone();
                if !rollout_env.done && rollout_horizon > 0 {
                    rollout_env.opp_rng = ChaCha8Rng::seed_from_u64(
                        seed.wrapping_add((idx as u64) * 1000)
                            .wrapping_add((agent_idx as u64) * 100_000),
                    );
                    let one_cfg = MctsConfig {
                        seed: seed
                            .wrapping_add((idx as u64) * 1000)
                            .wrapping_add((agent_idx as u64) * 100_000),
                        ..rollout_cfg.clone()
                    };
                    let _ = rollout(
                        &mut rollout_env,
                        player_id,
                        &one_cfg,
                        board_spec,
                        rollout_agent,
                    );
                }
                let value = if rollout_env.done {
                    terminal_reward_to_prob(rollout_env.rewards[player_id as usize])
                } else {
                    let rollout_caches = rollout_env.compute_v3_step_caches(board_spec);
                    let b = eval::advanced_eval(
                        &rollout_env,
                        Some(board_spec),
                        Some(&rollout_caches),
                        player_id as usize,
                        eval::AdvancedEvalConfig::default(),
                    );
                    heuristic_probability(&b, cfg.opening_active, cfg.opening_factor)
                };
                per_rollout.push(value);
            }
            let rollout_value = aggregate_prob_values(&per_rollout, "min");
            w * immediate + (1.0 - w) * rollout_value
        })
        .collect();
    apply_underkill_penalties(
        env,
        player_id,
        actions,
        &mut scores,
        cfg,
        mode,
        phase,
        caches,
    );
    apply_kingmaking_penalties(
        env,
        player_id,
        actions,
        &mut scores,
        cfg,
        mode,
        phase,
        caches,
    );
    scores
}

fn phase_from_step(step: usize) -> TacticalPhase {
    if step < 80 {
        TacticalPhase::Opening
    } else if step < 320 {
        TacticalPhase::Mid
    } else if step < 430 {
        TacticalPhase::Late
    } else {
        TacticalPhase::Terminal
    }
}

fn phase_name(phase: TacticalPhase) -> &'static str {
    match phase {
        TacticalPhase::Opening => "opening",
        TacticalPhase::Mid => "mid",
        TacticalPhase::Late => "late",
        TacticalPhase::Terminal => "terminal",
    }
}

fn mode_name(mode: TacticalMode) -> &'static str {
    match mode {
        TacticalMode::Ahead => "ahead",
        TacticalMode::Even => "even",
        TacticalMode::Behind => "behind",
    }
}

fn classify_mode(env: &OrbitEnv, player_id: i32) -> TacticalMode {
    if player_id < 0 || player_id as usize >= env.num_agents {
        return TacticalMode::Even;
    }
    let player = player_id as usize;
    let mut ship_totals = vec![0.0f64; env.num_agents];
    let mut prod_totals = vec![0.0f64; env.num_agents];
    let mut planet_counts = vec![0i32; env.num_agents];
    for p in &env.planets {
        if p.owner >= 0 && (p.owner as usize) < env.num_agents {
            let owner = p.owner as usize;
            ship_totals[owner] += p.ships;
            prod_totals[owner] += p.production;
            planet_counts[owner] += 1;
        }
    }
    for f in &env.fleets {
        if f.owner >= 0 && (f.owner as usize) < env.num_agents {
            ship_totals[f.owner as usize] += f.ships;
        }
    }
    let mut best_enemy_ship = 0.0f64;
    let mut best_enemy_prod = 0.0f64;
    let mut best_enemy_planets = 0i32;
    for e in 0..env.num_agents {
        if e == player {
            continue;
        }
        best_enemy_ship = best_enemy_ship.max(ship_totals[e]);
        best_enemy_prod = best_enemy_prod.max(prod_totals[e]);
        best_enemy_planets = best_enemy_planets.max(planet_counts[e]);
    }

    let ship_margin = ship_totals[player] - best_enemy_ship;
    let prod_margin = prod_totals[player] - best_enemy_prod;
    let planet_margin = planet_counts[player] - best_enemy_planets;
    let step = env.step_count;

    if step >= 430 {
        if ship_margin >= 25.0 {
            return TacticalMode::Ahead;
        }
        if ship_margin <= -20.0 {
            return TacticalMode::Behind;
        }
        return TacticalMode::Even;
    }
    if ship_margin <= -30.0 {
        return TacticalMode::Behind;
    }
    if prod_margin <= -1.5 && ship_margin < 15.0 {
        return TacticalMode::Behind;
    }
    if planet_margin <= -2 && prod_margin < 0.0 {
        return TacticalMode::Behind;
    }
    if ship_margin >= 35.0 && prod_margin >= -0.5 {
        return TacticalMode::Ahead;
    }
    if prod_margin >= 1.5 && ship_margin >= -10.0 {
        return TacticalMode::Ahead;
    }
    TacticalMode::Even
}

fn select_sequentially(scores: &[f32], margin: f32) -> usize {
    if scores.is_empty() {
        return 0;
    }
    let mut best_idx = 0usize;
    let mut best_score = scores[0];
    for (idx, &score) in scores.iter().enumerate().skip(1) {
        let improvement = score - best_score;
        if improvement > 0.0 && improvement >= margin {
            best_idx = idx;
            best_score = score;
        }
    }
    best_idx
}

fn top_two_gap(scores: &[f32]) -> f32 {
    if scores.len() < 2 {
        return f32::INFINITY;
    }
    let mut first = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for &v in scores {
        if v > first {
            second = first;
            first = v;
        } else if v > second {
            second = v;
        }
    }
    first - second
}

fn action_target_index(caches: &V3StepCaches, player: usize, target_raw: usize) -> Option<usize> {
    if target_raw < V3_MAX_NORMAL_PLANETS {
        caches.mine[player].get(target_raw).copied()
    } else if target_raw < V3_TARGET_INDEX_DIM {
        caches.enemy[player]
            .get(target_raw - V3_MAX_NORMAL_PLANETS)
            .copied()
    } else {
        None
    }
}

fn action_launch_info(
    env: &OrbitEnv,
    player_id: i32,
    action: &[f32],
    caches: &V3StepCaches,
    src_slot: usize,
) -> Option<LaunchInfo> {
    if player_id < 0 || player_id as usize >= env.num_agents || src_slot >= V3_MAX_NORMAL_PLANETS {
        return None;
    }
    let player = player_id as usize;
    let base = src_slot * 3;
    let launch_mode = action.get(base).copied().unwrap_or(0.0).floor() as i64;
    if launch_mode <= 0 || launch_mode as usize >= V3_LAUNCH_CHOICES {
        return None;
    }

    let Some(&src_idx) = caches.mine[player].get(src_slot) else {
        return None;
    };
    let src = &env.planets[src_idx];
    if src.owner != player_id || src.ships < 1.0 {
        return None;
    }

    let target_raw = action.get(base + 1).copied().unwrap_or(-1.0).floor() as i64;
    if target_raw < 0 || target_raw as usize >= V3_TARGET_INDEX_DIM {
        return None;
    }
    let target_raw = target_raw as usize;
    let tgt_idx = action_target_index(caches, player, target_raw)?;
    if tgt_idx == src_idx {
        return None;
    }
    let target = &env.planets[tgt_idx];

    let bucket_raw = action.get(base + 2).copied().unwrap_or(-1.0).floor() as i64;
    if bucket_raw < 0 || bucket_raw as usize >= V3_SHIP_BUCKETS {
        return None;
    }
    let bucket = bucket_raw as usize;
    let distance = rule_agents::dist(src.x, src.y, target.x, target.y);
    let max_speed_eta = distance / SHIP_SPEED;
    let exact_cost =
        action_target_capture_cost(target.ships, target.production, target.owner, max_speed_eta);
    let requested = if launch_mode == 1 {
        let pct = V3_TARGET_MODE_PCTS[bucket];
        if pct < 0.0 {
            exact_cost
        } else {
            exact_cost * pct
        }
    } else {
        src.ships * V3_SOURCE_MODE_PCTS[bucket]
    };
    if launch_mode == 1 && requested.floor() > src.ships {
        return None;
    }

    let send = requested.floor().clamp(1.0, src.ships);
    let arrival_eta = distance / rule_agents::fleet_speed(send.max(1.0));
    Some(LaunchInfo {
        src_slot,
        src_idx,
        target_raw,
        target_idx: tgt_idx,
        launch_mode: launch_mode as usize,
        bucket,
        arrival_eta,
        max_speed_eta,
        send: send as f32,
    })
}

fn underkill_target_importance(env: &OrbitEnv, target_idx: usize, player_id: i32, eta: f64) -> f32 {
    let target = &env.planets[target_idx];
    if target.owner == player_id {
        return 0.0;
    }
    let remaining = (500.0 - env.step_count as f64).clamp(0.0, 500.0);
    let prod_term = ((target.production * remaining.min(90.0)) / 360.0).clamp(0.0, 0.90) as f32;
    let owner_term = if target.owner >= 0 { 0.30 } else { 0.16 };
    let eta_discount = (eta / 70.0).clamp(0.0, 0.35) as f32;
    let size_discount = (target.ships / 95.0).clamp(0.0, 0.35) as f32;
    (0.15 + owner_term + prod_term - eta_discount - size_discount).clamp(0.0, 1.0)
}

fn underkill_mode_phase_mult(mode: TacticalMode, phase: TacticalPhase) -> f32 {
    let mode_mult = match mode {
        TacticalMode::Ahead => 1.15,
        TacticalMode::Even => 1.00,
        TacticalMode::Behind => 0.55,
    };
    let phase_mult = match phase {
        TacticalPhase::Opening => 0.60,
        TacticalPhase::Mid => 1.00,
        TacticalPhase::Late => 1.05,
        TacticalPhase::Terminal => 1.20,
    };
    mode_mult * phase_mult
}

fn underkill_penalty_for_action(
    env: &OrbitEnv,
    player_id: i32,
    action: &[f32],
    cfg: &BudgetedSearchConfig,
    mode: TacticalMode,
    phase: TacticalPhase,
    caches: &V3StepCaches,
) -> f32 {
    if !cfg.underkill_penalty
        || action.len() != V3_ACTION_DIM
        || player_id < 0
        || player_id as usize >= env.num_agents
    {
        return 0.0;
    }

    let scale = if env.num_agents == 2 {
        cfg.underkill_scale_2p
    } else {
        cfg.underkill_scale_4p
    }
    .max(0.0);
    if scale <= 0.0 {
        return 0.0;
    }

    let mut target_groups: HashMap<usize, Vec<(f64, f64, f32)>> = HashMap::new();
    for src_slot in 0..V3_MAX_NORMAL_PLANETS {
        let Some(info) = action_launch_info(env, player_id, action, caches, src_slot) else {
            continue;
        };
        if env.planets[info.target_idx].owner == player_id {
            continue;
        }
        target_groups.entry(info.target_idx).or_default().push((
            info.arrival_eta,
            info.max_speed_eta,
            info.send,
        ));
    }
    if target_groups.is_empty() {
        return 0.0;
    }

    let slack = cfg.bundle_arrival_slack.max(0.0);
    let min_margin = cfg.underkill_min_margin.max(0.0) as f64;
    let mode_phase = underkill_mode_phase_mult(mode, phase);
    let mut penalty = 0.0f32;

    for (target_idx, rows) in target_groups.iter_mut() {
        rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let target = &env.planets[*target_idx];
        let mut start = 0usize;
        while start < rows.len() {
            let anchor = rows[start].0;
            let mut end = start + 1;
            while end < rows.len() && (rows[end].0 - anchor).abs() <= slack {
                end += 1;
            }
            let bundle = &rows[start..end];
            let total_send = bundle.iter().map(|r| r.2 as f64).sum::<f64>();
            let mean_eta = bundle.iter().map(|r| r.0).sum::<f64>() / bundle.len().max(1) as f64;
            let mean_max_speed_eta =
                bundle.iter().map(|r| r.1).sum::<f64>() / bundle.len().max(1) as f64;
            let required = action_target_capture_cost(
                target.ships,
                target.production,
                target.owner,
                mean_max_speed_eta,
            );
            let post = total_send - required;

            if post < -min_margin {
                let under = (-post - min_margin).max(0.0);
                let importance = underkill_target_importance(env, *target_idx, player_id, mean_eta);
                let relief =
                    (cfg.underkill_high_value_relief.max(0.0) * importance).clamp(0.0, 0.75);
                let value_mult = (1.0 - relief).clamp(0.35, 1.15);
                let eta_mult = (0.85 + (mean_eta / 100.0) as f32).clamp(0.85, 1.45);
                let bundle_mult = if bundle.len() >= 2 { 0.75 } else { 1.0 };
                let under_units = ((under as f32) / 10.0).min(3.0);
                penalty += scale * under_units * value_mult * eta_mult * bundle_mult * mode_phase;
            }
            start = end;
        }
    }

    let cap = cfg.underkill_cap.max(0.0);
    if cap > 0.0 {
        penalty.min(cap)
    } else {
        penalty
    }
}

fn apply_underkill_penalties(
    env: &OrbitEnv,
    player_id: i32,
    actions: &[Vec<f32>],
    scores: &mut [f32],
    cfg: &BudgetedSearchConfig,
    mode: TacticalMode,
    phase: TacticalPhase,
    caches: &V3StepCaches,
) {
    if !cfg.underkill_penalty {
        return;
    }
    for (score, action) in scores.iter_mut().zip(actions.iter()) {
        let penalty =
            underkill_penalty_for_action(env, player_id, action, cfg, mode, phase, caches);
        if penalty > 0.0 {
            *score = (*score - penalty).clamp(0.0, 1.0);
        }
    }
}

fn reachable_power_owner(
    env: &OrbitEnv,
    owner_id: i32,
    target_idx: usize,
    window: f64,
    excluded_sources: &[usize],
) -> f64 {
    if owner_id < 0 {
        return 0.0;
    }
    let target = &env.planets[target_idx];
    let mut power = 0.0;
    for (idx, p) in env.planets.iter().enumerate() {
        if p.owner != owner_id || excluded_sources.iter().any(|&src| src == idx) {
            continue;
        }
        let eta = rule_agents::dist(p.x, p.y, target.x, target.y)
            / rule_agents::fleet_speed(p.ships.max(1.0));
        if eta > window {
            continue;
        }
        let available = (p.ships - 5.0).max(0.0);
        let decay = (1.0 - 0.35 * eta / window.max(1.0)).clamp(0.45, 1.0);
        let growth = (window - eta).max(0.0) * p.production * 0.25;
        power += decay * available + growth;
    }
    power
}

fn kingmaking_mode_phase_mult(mode: TacticalMode, phase: TacticalPhase) -> f32 {
    let mode_mult = match mode {
        TacticalMode::Ahead => 1.20,
        TacticalMode::Even => 1.00,
        // When behind, 4p wins usually require creating pressure and chaos.
        // Penalizing third-party exposure there mostly recreates the old
        // non-aggressive failure mode.
        TacticalMode::Behind => 0.0,
    };
    let phase_mult = match phase {
        TacticalPhase::Opening => 0.55,
        TacticalPhase::Mid => 1.00,
        TacticalPhase::Late => 1.20,
        TacticalPhase::Terminal => 1.35,
    };
    mode_mult * phase_mult
}

fn kingmaking_window(phase: TacticalPhase) -> f64 {
    match phase {
        TacticalPhase::Opening => 24.0,
        TacticalPhase::Mid => 35.0,
        TacticalPhase::Late => 32.0,
        TacticalPhase::Terminal => 22.0,
    }
}

fn player_is_leader_like(caches: &V3StepCaches, owner: i32) -> bool {
    if owner < 0 || owner as usize >= 4 {
        return false;
    }
    let idx = owner as usize;
    caches.rank_by_ships[idx] == 0 || caches.rank_by_prod[idx] == 0
}

fn player_power_rank(caches: &V3StepCaches, owner: i32) -> u8 {
    if owner < 0 || owner as usize >= 4 {
        return 3;
    }
    let idx = owner as usize;
    caches.rank_by_ships[idx].min(caches.rank_by_prod[idx])
}

fn kingmaking_penalty_for_action(
    env: &OrbitEnv,
    player_id: i32,
    action: &[f32],
    cfg: &BudgetedSearchConfig,
    mode: TacticalMode,
    phase: TacticalPhase,
    caches: &V3StepCaches,
) -> f32 {
    if !cfg.kingmaking_penalty
        || env.num_agents < 3
        || action.len() != V3_ACTION_DIM
        || player_id < 0
        || player_id as usize >= env.num_agents
    {
        return 0.0;
    }

    let scale = cfg.kingmaking_scale_4p.max(0.0);
    if scale <= 0.0 {
        return 0.0;
    }
    if mode != TacticalMode::Ahead || !player_is_leader_like(caches, player_id) {
        return 0.0;
    }

    let mut target_groups: HashMap<usize, Vec<LaunchInfo>> = HashMap::new();
    for src_slot in 0..V3_MAX_NORMAL_PLANETS {
        let Some(info) = action_launch_info(env, player_id, action, caches, src_slot) else {
            continue;
        };
        if env.planets[info.target_idx].owner == player_id {
            continue;
        }
        target_groups.entry(info.target_idx).or_default().push(info);
    }
    if target_groups.is_empty() {
        return 0.0;
    }

    let slack = cfg.bundle_arrival_slack.max(0.0);
    let window = kingmaking_window(phase);
    let mode_phase = kingmaking_mode_phase_mult(mode, phase);
    let mut penalty = 0.0f32;

    for (target_idx, rows) in target_groups.iter_mut() {
        rows.sort_by(|a, b| {
            a.arrival_eta
                .partial_cmp(&b.arrival_eta)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let target = &env.planets[*target_idx];
        let target_owner_rank = player_power_rank(caches, target.owner);
        let target_owner_is_leader = player_is_leader_like(caches, target.owner);
        let mut start = 0usize;
        while start < rows.len() {
            let anchor = rows[start].arrival_eta;
            let mut end = start + 1;
            while end < rows.len() && (rows[end].arrival_eta - anchor).abs() <= slack {
                end += 1;
            }
            let bundle = &rows[start..end];
            let total_send = bundle.iter().map(|r| r.send as f64).sum::<f64>();
            let mean_eta =
                bundle.iter().map(|r| r.arrival_eta).sum::<f64>() / bundle.len().max(1) as f64;
            let mean_max_speed_eta =
                bundle.iter().map(|r| r.max_speed_eta).sum::<f64>() / bundle.len().max(1) as f64;
            let required = action_target_capture_cost(
                target.ships,
                target.production,
                target.owner,
                mean_max_speed_eta,
            )
            .max(1.0);
            let post = total_send - required;

            // Tiny pokes do not materially create a third-party freebie.
            let soften_ratio = (total_send / required).clamp(0.0, 1.5);
            if post < 0.0 && soften_ratio < 0.40 {
                start = end;
                continue;
            }
            if post >= 6.0 {
                start = end;
                continue;
            }

            // Attacking the current leader is usually the desired 4p behavior,
            // not kingmaking, even when another opponent can also contest later.
            if target_owner_is_leader {
                start = end;
                continue;
            }

            let excluded_sources: Vec<usize> = bundle.iter().map(|r| r.src_idx).collect();
            let own_reach =
                reachable_power_owner(env, player_id, *target_idx, window, &excluded_sources);
            let owner_reach = if target.owner >= 0 && target.owner != player_id {
                reachable_power_owner(env, target.owner, *target_idx, window, &[])
            } else {
                0.0
            };

            let mut third_reach = 0.0f64;
            let mut third_owner = -1i32;
            for owner in 0..env.num_agents {
                let owner_id = owner as i32;
                if owner_id == player_id || owner_id == target.owner {
                    continue;
                }
                let reach = reachable_power_owner(env, owner_id, *target_idx, window, &[]);
                if reach > third_reach {
                    third_reach = reach;
                    third_owner = owner_id;
                }
            }
            if third_reach <= 0.0 {
                start = end;
                continue;
            }

            let third_rank = player_power_rank(caches, third_owner);
            let third_is_leader = player_is_leader_like(caches, third_owner);
            if !third_is_leader && third_rank > 1 {
                start = end;
                continue;
            }
            if target.owner >= 0 && third_rank >= target_owner_rank {
                start = end;
                continue;
            }

            let local_defense = if post >= 0.0 { post } else { -post };
            let vulnerability = third_reach - local_defense - 0.45 * own_reach - 0.30 * owner_reach;
            if vulnerability <= 0.0 {
                start = end;
                continue;
            }

            let importance = underkill_target_importance(env, *target_idx, player_id, mean_eta);
            let leader_mult = if third_is_leader { 1.0 } else { 0.65 };
            let owner_mult = if target.owner < 0 { 0.45 } else { 1.0 };
            let soften_mult = if post >= 0.0 {
                (1.0 - (post / 24.0).clamp(0.0, 0.65)) as f32
            } else {
                soften_ratio.min(1.0) as f32
            };
            let vulnerability_units = ((vulnerability / 18.0) as f32).clamp(0.0, 3.0);

            penalty += scale
                * vulnerability_units
                * importance.max(0.20)
                * owner_mult
                * leader_mult
                * soften_mult
                * mode_phase;

            start = end;
        }
    }

    let cap = cfg.kingmaking_cap.max(0.0);
    if cap > 0.0 {
        penalty.min(cap)
    } else {
        penalty
    }
}

fn apply_kingmaking_penalties(
    env: &OrbitEnv,
    player_id: i32,
    actions: &[Vec<f32>],
    scores: &mut [f32],
    cfg: &BudgetedSearchConfig,
    mode: TacticalMode,
    phase: TacticalPhase,
    caches: &V3StepCaches,
) {
    if !cfg.kingmaking_penalty || env.num_agents < 3 {
        return;
    }
    for (score, action) in scores.iter_mut().zip(actions.iter()) {
        let penalty =
            kingmaking_penalty_for_action(env, player_id, action, cfg, mode, phase, caches);
        if penalty > 0.0 {
            *score = (*score - penalty).clamp(0.0, 1.0);
        }
    }
}

fn reachable_power(
    env: &OrbitEnv,
    player_id: i32,
    target_idx: usize,
    enemy: bool,
    window: f64,
    exclude_idx: Option<usize>,
) -> f64 {
    let target = &env.planets[target_idx];
    let mut power = 0.0;
    for (idx, p) in env.planets.iter().enumerate() {
        if exclude_idx == Some(idx) {
            continue;
        }
        let owner_matches = if enemy {
            p.owner >= 0 && p.owner != player_id
        } else {
            p.owner == player_id
        };
        if !owner_matches {
            continue;
        }
        let eta = rule_agents::dist(p.x, p.y, target.x, target.y)
            / rule_agents::fleet_speed(p.ships.max(1.0));
        if eta > window {
            continue;
        }
        let available = (p.ships - 5.0).max(0.0);
        let decay = (1.0 - 0.35 * eta / window.max(1.0)).clamp(0.45, 1.0);
        let growth = (window - eta).max(0.0) * p.production * 0.25;
        power += decay * available + growth;
    }
    power
}

fn capture_requirement_for_eta(env: &OrbitEnv, target_idx: usize, player_id: i32, eta: f64) -> f64 {
    let target = &env.planets[target_idx];
    if target.owner == player_id {
        return 0.0;
    }
    let growth = if target.owner >= 0 { 1.0 } else { 0.10 };
    (target.ships + target.production * eta * growth).max(0.0)
}

fn source_reserve_estimate(src_ships: f64, src_prod: f64, mode: TacticalMode) -> f64 {
    let mut reserve = (0.28 * src_ships + 1.5 * src_prod).clamp(3.0, 18.0);
    if mode == TacticalMode::Behind {
        reserve *= 0.55;
    } else if mode == TacticalMode::Ahead {
        reserve *= 1.15;
    }
    reserve
}

fn build_opportunity_map(
    env: &OrbitEnv,
    player_id: i32,
    mode: TacticalMode,
    caches: &V3StepCaches,
    enabled: bool,
    source_filter: Option<&[bool; V3_MAX_NORMAL_PLANETS]>,
) -> Option<OpportunityMap> {
    if !enabled || player_id < 0 || player_id as usize >= env.num_agents {
        return None;
    }
    let player = player_id as usize;
    let mut best_by_source = vec![None; V3_MAX_NORMAL_PLANETS];
    let mut ranked = Vec::new();

    for src_slot in 0..V3_MAX_NORMAL_PLANETS {
        if source_filter.map_or(false, |filter| !filter[src_slot]) {
            continue;
        }
        let Some(&src_idx) = caches.mine[player].get(src_slot) else {
            continue;
        };
        let src = &env.planets[src_idx];
        if src.owner != player_id || src.ships < 2.0 {
            continue;
        }
        let reserve = source_reserve_estimate(src.ships, src.production, mode);
        for (enemy_slot, &target_idx) in caches.enemy[player]
            .iter()
            .take(V3_MAX_NORMAL_PLANETS)
            .enumerate()
        {
            if target_idx == src_idx {
                continue;
            }
            let target = &env.planets[target_idx];
            if target.owner == player_id {
                continue;
            }
            let target_raw = V3_MAX_NORMAL_PLANETS + enemy_slot;
            for bucket in 0..V3_SHIP_BUCKETS {
                let send = src.ships * V3_SOURCE_MODE_PCTS[bucket];
                if send < 1.0 {
                    continue;
                }
                let eta = rule_agents::dist(src.x, src.y, target.x, target.y)
                    / rule_agents::fleet_speed(send.max(1.0));
                if eta > 70.0 {
                    continue;
                }
                let required = capture_requirement_for_eta(env, target_idx, player_id, eta);
                let post = send - required;
                let source_after = src.ships - send;
                let source_safety = source_after - reserve;
                if source_safety < -25.0 && mode != TacticalMode::Behind {
                    continue;
                }

                let pressure_kind = if target.owner < 0 { 0.65 } else { 1.0 };
                let enemy_reach = reachable_power(env, player_id, target_idx, true, 35.0, None);
                let own_reach =
                    reachable_power(env, player_id, target_idx, false, 35.0, Some(src_idx));
                let race_value = if target.owner < 0 {
                    ((enemy_reach - own_reach) * 0.025).max(0.0)
                } else {
                    0.12
                };
                let prod_value = target.production * 0.08;
                let post_term = if post >= -2.0 {
                    0.24 + (post.max(0.0) * 0.01).min(0.18)
                } else {
                    -((required - send) * 0.035).min(0.70)
                };
                let safety_term = (source_safety * 0.015).clamp(-0.35, 0.25);
                let mode_bias = match mode {
                    TacticalMode::Behind => 0.10,
                    TacticalMode::Even => 0.0,
                    TacticalMode::Ahead => -0.06,
                };
                let eta_penalty = eta * 0.010;
                let overkill_penalty = (post.max(0.0) * 0.002).min(0.12);
                let score = pressure_kind
                    + prod_value as f32
                    + race_value as f32
                    + post_term as f32
                    + safety_term as f32
                    + mode_bias
                    - eta_penalty as f32
                    - overkill_penalty as f32;
                if score <= 0.20 {
                    continue;
                }
                let entry = OpportunityEntry {
                    src_slot,
                    target_raw,
                    bucket,
                    score,
                    source_safety: source_safety as f32,
                    post_capture: post as f32,
                    pressure_kind: pressure_kind as f32,
                };
                let replace = best_by_source[src_slot]
                    .as_ref()
                    .map_or(true, |best: &OpportunityEntry| entry.score > best.score);
                if replace {
                    best_by_source[src_slot] = Some(entry.clone());
                }
                ranked.push(entry);
            }
        }
    }

    ranked.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    ranked.truncate(48);
    Some(OpportunityMap {
        best_by_source,
        ranked,
    })
}

fn action_meta(
    env: &OrbitEnv,
    player_id: i32,
    action: &[f32],
    cfg: &BudgetedSearchConfig,
    caches: &V3StepCaches,
) -> ActionMeta {
    if player_id < 0 || player_id as usize >= env.num_agents {
        return ActionMeta {
            hostile: 0,
            neutral: 0,
            pressure: 0.0,
            bundle_pressure: 0.0,
            viable_bundles: 0,
            max_bundle_sources: 0,
            source_exposure: 0.0,
        };
    }
    let mut hostile = 0i32;
    let mut neutral = 0i32;
    let mut own = 0i32;
    let mut source_exposure = 0.0f32;
    let mut target_groups: HashMap<usize, Vec<(f64, f32, i32, f64, f64)>> = HashMap::new();

    for src_slot in 0..V3_MAX_NORMAL_PLANETS {
        let Some(info) = action_launch_info(env, player_id, action, caches, src_slot) else {
            continue;
        };
        let src = &env.planets[info.src_idx];
        let target = &env.planets[info.target_idx];
        if target.owner == player_id {
            own += 1;
        } else if target.owner < 0 {
            neutral += 1;
        } else {
            hostile += 1;
        }

        if cfg.bundle_meta && target.owner != player_id {
            let reserve = (0.28 * src.ships + 1.5 * src.production).clamp(3.0, 18.0);
            source_exposure += (reserve - (src.ships - info.send as f64)).max(0.0) as f32;
            target_groups.entry(info.target_idx).or_default().push((
                info.arrival_eta,
                info.send,
                target.owner,
                target.ships,
                target.production,
            ));
        }
    }

    let mut bundle_pressure = 0.0f32;
    let mut viable_bundles = 0i32;
    let mut max_bundle_sources = 0i32;

    if cfg.bundle_meta {
        let slack = cfg.bundle_arrival_slack.max(0.0);
        for rows in target_groups.values_mut() {
            rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let mut start = 0usize;
            while start < rows.len() {
                let anchor = rows[start].0;
                let mut end = start + 1;
                while end < rows.len() && (rows[end].0 - anchor).abs() <= slack {
                    end += 1;
                }
                let (bonus, viable) = bundle_pressure_meta(&rows[start..end], player_id);
                bundle_pressure += bonus;
                if viable {
                    viable_bundles += 1;
                }
                let n = (end - start) as i32;
                if n >= 2 {
                    max_bundle_sources = max_bundle_sources.max(n);
                }
                start = end;
            }
        }
    }

    let mut pressure = hostile as f32 + 0.65 * neutral as f32 + 0.15 * own as f32;
    pressure += cfg.bundle_bonus_scale * bundle_pressure;
    pressure -= cfg.bundle_exposure_penalty * source_exposure.min(30.0);
    ActionMeta {
        hostile,
        neutral,
        pressure,
        bundle_pressure,
        viable_bundles,
        max_bundle_sources,
        source_exposure,
    }
}

fn bundle_pressure_meta(rows: &[(f64, f32, i32, f64, f64)], player_id: i32) -> (f32, bool) {
    if rows.is_empty() {
        return (0.0, false);
    }
    let owner = rows[0].2;
    let total_send: f32 = rows.iter().map(|r| r.1).sum();
    let mean_eta = rows.iter().map(|r| r.0).sum::<f64>() / rows.len().max(1) as f64;
    let mut required = rows[0].3;
    if owner >= 0 {
        required += rows[0].4 * mean_eta;
    } else {
        required += 0.10 * rows[0].4 * mean_eta;
    }
    let post = total_send as f64 - required;
    let viable = post >= if owner != player_id { -2.0 } else { 0.0 };
    let mut bonus = 0.0f32;
    if rows.len() >= 2 {
        bonus += 0.18 * (rows.len() - 1) as f32;
        bonus += if owner < 0 { 0.10 } else { 0.16 };
    }
    if viable {
        bonus += if owner < 0 { 0.24 } else { 0.34 };
        bonus += (post.max(0.0) as f32 * 0.01).min(0.16);
    } else {
        let under = (required - total_send as f64).max(0.0);
        if under > 8.0_f64.max(0.35 * required) {
            bonus -= 0.12;
        }
    }
    (bonus, viable)
}

fn is_quiet_candidate(meta: ActionMeta) -> bool {
    meta.hostile == 0 && meta.neutral == 0
}

fn budgeted_context_ok(env: &OrbitEnv, cfg: &BudgetedSearchConfig) -> bool {
    if !cfg.budgeted_search {
        return false;
    }
    if cfg.budgeted_2p_only && env.num_agents != 2 {
        return false;
    }
    cfg.budgeted_step_min <= env.step_count && env.step_count < cfg.budgeted_step_max
}

fn remaining_ok(started_at: Instant, remaining_sec: f64, min_remaining_sec: f64) -> bool {
    if !remaining_sec.is_finite() || remaining_sec < 0.0 {
        return true;
    }
    remaining_sec - started_at.elapsed().as_secs_f64() >= min_remaining_sec
}

fn need_aggressive_rollout(
    env: &OrbitEnv,
    player_id: i32,
    actions: &[Vec<f32>],
    cfg: &BudgetedSearchConfig,
    mode: TacticalMode,
    phase: TacticalPhase,
    caches: &V3StepCaches,
) -> bool {
    if cfg.aggressive_2p_only && env.num_agents != 2 {
        return false;
    }
    if env.step_count < cfg.aggressive_step_min || env.step_count >= cfg.aggressive_step_max {
        return false;
    }
    if phase != TacticalPhase::Mid && phase != TacticalPhase::Late {
        return false;
    }
    actions
        .iter()
        .any(|a| is_quiet_candidate(action_meta(env, player_id, a, cfg, caches)))
        || mode == TacticalMode::Behind
}

fn actions_same(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x == y)
}

fn action_duplicate(action: &[f32], existing: &[Vec<f32>]) -> bool {
    existing.iter().any(|other| other == action)
}

fn mix_aggressive_scores(
    env: &OrbitEnv,
    player_id: i32,
    actions: &[Vec<f32>],
    producer_scores: &[f32],
    aggressive_scores: &[f32],
    cfg: &BudgetedSearchConfig,
    mode: TacticalMode,
    caches: &V3StepCaches,
) -> Vec<f32> {
    let mut out = producer_scores.to_vec();
    let n = out.len().min(aggressive_scores.len()).min(actions.len());
    for i in 0..n {
        let meta = action_meta(env, player_id, &actions[i], cfg, caches);
        let w_aggr = if is_quiet_candidate(meta) {
            match mode {
                TacticalMode::Ahead => cfg.aggressive_w_quiet_ahead,
                TacticalMode::Even => cfg.aggressive_w_quiet_even,
                TacticalMode::Behind => cfg.aggressive_w_quiet_behind,
            }
        } else if mode == TacticalMode::Behind {
            cfg.aggressive_w_attack_behind
        } else {
            cfg.aggressive_w_attack
        }
        .clamp(0.0, 1.0);
        out[i] = (1.0 - w_aggr) * out[i] + w_aggr * aggressive_scores[i];
    }
    out
}

fn budgeted_review_needed(
    env: &OrbitEnv,
    player_id: i32,
    actions: &[Vec<f32>],
    scores: &[f32],
    cfg: &BudgetedSearchConfig,
    caches: &V3StepCaches,
) -> bool {
    if scores.len() < 2 {
        return false;
    }
    if cfg.budgeted_always_review {
        return true;
    }
    if top_two_gap(scores) <= cfg.budgeted_review_gap {
        return true;
    }
    let best_idx = select_sequentially(scores, cfg.selection_margin);
    let best_score = scores[best_idx];
    let best_meta = action_meta(env, player_id, &actions[best_idx], cfg, caches);
    if !is_quiet_candidate(best_meta) {
        return false;
    }
    for (idx, action) in actions.iter().enumerate().take(scores.len()) {
        if idx == best_idx {
            continue;
        }
        let meta = action_meta(env, player_id, action, cfg, caches);
        if is_quiet_candidate(meta) {
            continue;
        }
        if scores[idx] >= best_score - cfg.budgeted_pressure_lookback {
            return true;
        }
    }
    false
}

fn action_has_pressure_launch(action: &[f32]) -> bool {
    for src_slot in 0..V3_MAX_NORMAL_PLANETS {
        let base = src_slot * 3;
        if action.get(base).copied().unwrap_or(0.0) > 0.5
            && action.get(base + 1).copied().unwrap_or(0.0) as usize >= V3_MAX_NORMAL_PLANETS
        {
            return true;
        }
    }
    false
}

fn action_launch_count(action: &[f32]) -> usize {
    let mut n = 0usize;
    for src_slot in 0..V3_MAX_NORMAL_PLANETS {
        if action.get(src_slot * 3).copied().unwrap_or(0.0) > 0.5 {
            n += 1;
        }
    }
    n
}

fn push_mutation_if_new(
    out: &mut Vec<Vec<f32>>,
    local_seen: &mut Vec<Vec<f32>>,
    action: Vec<f32>,
    limit: usize,
) {
    if out.len() >= limit {
        return;
    }
    if action_duplicate(&action, local_seen) {
        return;
    }
    local_seen.push(action.clone());
    out.push(action);
}

fn clear_v3_launch(action: &mut [f32], src_slot: usize) {
    let row = src_slot * 3;
    if row + 2 >= action.len() {
        return;
    }
    action[row] = 0.0;
    action[row + 1] = 0.0;
    action[row + 2] = 0.0;
}

fn move_audit_accept_margin(
    env: &OrbitEnv,
    player_id: i32,
    removed_info: LaunchInfo,
    mode: TacticalMode,
    phase: TacticalPhase,
    cfg: &BudgetedSearchConfig,
) -> f32 {
    let target = &env.planets[removed_info.target_idx];
    let mut margin = cfg.move_audit_accept_margin.max(0.001);

    if target.owner != player_id {
        // pressure removal should need clearer evidence than reinforcement removal.
        margin += 0.004;
    }
    match mode {
        TacticalMode::Behind => margin += 0.018,
        TacticalMode::Even => {}
        TacticalMode::Ahead => margin -= 0.004,
    }
    match phase {
        TacticalPhase::Opening => margin += 0.010,
        TacticalPhase::Mid => {}
        TacticalPhase::Late => margin -= 0.002,
        TacticalPhase::Terminal => margin -= 0.006,
    }
    if env.num_agents > 2 {
        margin += 0.004;
    }
    margin.max(0.001)
}

fn generate_move_audit_removals(
    env: &OrbitEnv,
    player_id: i32,
    current_action: &[f32],
    seen_actions: &[Vec<f32>],
    cfg: &BudgetedSearchConfig,
    mode: TacticalMode,
    phase: TacticalPhase,
    caches: &V3StepCaches,
) -> Vec<(Vec<f32>, LaunchInfo)> {
    if !cfg.move_audit
        || current_action.len() != V3_ACTION_DIM
        || cfg.move_audit_max_candidates == 0
        || player_id < 0
        || player_id as usize >= env.num_agents
    {
        return Vec::new();
    }
    let launch_count = action_launch_count(current_action);
    if launch_count == 0 {
        return Vec::new();
    }

    let mut scored: Vec<(f32, LaunchInfo)> = Vec::new();
    for src_slot in 0..V3_MAX_NORMAL_PLANETS {
        let Some(info) = action_launch_info(env, player_id, current_action, caches, src_slot)
        else {
            continue;
        };
        let src = &env.planets[info.src_idx];
        let target = &env.planets[info.target_idx];
        let reserve = source_reserve_estimate(src.ships, src.production, mode);
        let after = src.ships - info.send as f64;
        let exposure = (reserve - after).max(0.0) as f32;
        let importance =
            underkill_target_importance(env, info.target_idx, player_id, info.arrival_eta);
        let arrival_left = 500.0 - env.step_count as f64 - info.arrival_eta;
        let late_risk = if arrival_left < 0.0 {
            1.4
        } else if phase == TacticalPhase::Terminal && arrival_left < 20.0 {
            0.7
        } else {
            0.0
        };
        let pressure = if target.owner == player_id {
            0.0
        } else if target.owner < 0 {
            0.65
        } else {
            1.0
        };
        let required = action_target_capture_cost(
            target.ships,
            target.production,
            target.owner,
            info.max_speed_eta,
        );
        let post = info.send as f64 - required;
        let under = if target.owner == player_id {
            0.0
        } else {
            (-post).max(0.0) as f32
        };
        let low_value = (1.0 - importance).clamp(0.0, 1.0);
        let mode_pressure_guard = if mode == TacticalMode::Behind && pressure > 0.0 {
            -0.55
        } else {
            0.0
        };
        let opening_guard = if phase == TacticalPhase::Opening && pressure > 0.0 {
            -0.35
        } else {
            0.0
        };
        let own_reinforce_bias = if target.owner == player_id { 0.15 } else { 0.0 };
        let score = exposure * 0.050
            + late_risk
            + low_value * 0.55
            + under.min(25.0) * 0.018
            + own_reinforce_bias
            - pressure * 0.10
            + mode_pressure_guard
            + opening_guard;
        if score > 0.10 || phase == TacticalPhase::Terminal {
            scored.push((score, info));
        }
    }

    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = Vec::new();
    let mut local_seen = seen_actions.to_vec();
    local_seen.push(current_action.to_vec());
    for (_score, info) in scored.into_iter().take(cfg.move_audit_max_candidates) {
        let mut action = current_action.to_vec();
        clear_v3_launch(&mut action, info.src_slot);
        if action_duplicate(&action, &local_seen) {
            continue;
        }
        local_seen.push(action.clone());
        out.push((action, info));
    }
    out
}

fn source_bucket_send(src_ships: f64, bucket: usize) -> f64 {
    if src_ships < 1.0 || bucket >= V3_SHIP_BUCKETS {
        return 0.0;
    }
    (src_ships * V3_SOURCE_MODE_PCTS[bucket])
        .floor()
        .clamp(1.0, src_ships)
}

fn target_mode_send_for_bucket(
    env: &OrbitEnv,
    src_idx: usize,
    target_idx: usize,
    bucket: usize,
) -> Option<f64> {
    if bucket >= V3_SHIP_BUCKETS {
        return None;
    }
    let src = &env.planets[src_idx];
    let target = &env.planets[target_idx];
    if src.ships < 1.0 || src_idx == target_idx {
        return None;
    }
    let distance = rule_agents::dist(src.x, src.y, target.x, target.y);
    let max_speed_eta = distance / SHIP_SPEED;
    let exact_cost =
        action_target_capture_cost(target.ships, target.production, target.owner, max_speed_eta);
    let pct = V3_TARGET_MODE_PCTS[bucket];
    let requested = if pct < 0.0 {
        exact_cost
    } else {
        exact_cost * pct
    };
    if requested.floor() > src.ships {
        return None;
    }
    Some(requested.floor().clamp(1.0, src.ships))
}

fn launch_source_safety_ok(env: &OrbitEnv, mode: TacticalMode, src_idx: usize, send: f64) -> bool {
    let src = &env.planets[src_idx];
    let reserve = source_reserve_estimate(src.ships, src.production, mode);
    let after = src.ships - send;
    let max_exposure = if mode == TacticalMode::Behind {
        24.0
    } else if env.num_agents == 2 {
        12.0
    } else if mode == TacticalMode::Ahead {
        6.0
    } else {
        8.0
    };
    after >= reserve - max_exposure
}

fn find_underkill_bundles(
    env: &OrbitEnv,
    player_id: i32,
    action: &[f32],
    cfg: &BudgetedSearchConfig,
    caches: &V3StepCaches,
) -> Vec<UnderkillBundle> {
    if action.len() != V3_ACTION_DIM || player_id < 0 || player_id as usize >= env.num_agents {
        return Vec::new();
    }

    let mut target_groups: HashMap<usize, Vec<LaunchInfo>> = HashMap::new();
    for src_slot in 0..V3_MAX_NORMAL_PLANETS {
        let Some(info) = action_launch_info(env, player_id, action, caches, src_slot) else {
            continue;
        };
        if env.planets[info.target_idx].owner == player_id {
            continue;
        }
        target_groups.entry(info.target_idx).or_default().push(info);
    }

    let slack = cfg.bundle_arrival_slack.max(0.0);
    let min_margin = cfg.underkill_min_margin.max(0.0) as f64;
    let mut bundles = Vec::new();
    for (target_idx, rows) in target_groups.iter_mut() {
        rows.sort_by(|a, b| {
            a.arrival_eta
                .partial_cmp(&b.arrival_eta)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let target = &env.planets[*target_idx];
        let mut start = 0usize;
        while start < rows.len() {
            let anchor = rows[start].arrival_eta;
            let mut end = start + 1;
            while end < rows.len() && (rows[end].arrival_eta - anchor).abs() <= slack {
                end += 1;
            }
            let slice = &rows[start..end];
            let total_send = slice.iter().map(|r| r.send as f64).sum::<f64>();
            let mean_eta =
                slice.iter().map(|r| r.arrival_eta).sum::<f64>() / slice.len().max(1) as f64;
            let mean_max_speed_eta =
                slice.iter().map(|r| r.max_speed_eta).sum::<f64>() / slice.len().max(1) as f64;
            let required = action_target_capture_cost(
                target.ships,
                target.production,
                target.owner,
                mean_max_speed_eta,
            );
            let deficit = required - total_send;
            if deficit > min_margin {
                bundles.push(UnderkillBundle {
                    target_raw: slice[0].target_raw,
                    target_idx: *target_idx,
                    rows: slice.to_vec(),
                    required,
                    total_send,
                    mean_eta,
                    deficit,
                });
            }
            start = end;
        }
    }

    bundles.sort_by(|a, b| {
        let ai = underkill_target_importance(env, a.target_idx, player_id, a.mean_eta);
        let bi = underkill_target_importance(env, b.target_idx, player_id, b.mean_eta);
        let av = a.deficit as f32 * (0.75 + ai);
        let bv = b.deficit as f32 * (0.75 + bi);
        bv.partial_cmp(&av).unwrap_or(std::cmp::Ordering::Equal)
    });
    bundles
}

fn set_v3_launch(
    action: &mut [f32],
    src_slot: usize,
    launch_mode: usize,
    target_raw: usize,
    bucket: usize,
) {
    let row = src_slot * 3;
    if row + 2 >= action.len() {
        return;
    }
    action[row] = launch_mode as f32;
    action[row + 1] = target_raw as f32;
    action[row + 2] = bucket as f32;
}

fn action_source_is_launching(action: &[f32], src_slot: usize) -> bool {
    action.get(src_slot * 3).copied().unwrap_or(0.0) > 0.5
}

fn append_underkill_repair_mutations(
    env: &OrbitEnv,
    player_id: i32,
    base_action: &[f32],
    cfg: &BudgetedSearchConfig,
    mode: TacticalMode,
    caches: &V3StepCaches,
    out: &mut Vec<Vec<f32>>,
    local_seen: &mut Vec<Vec<f32>>,
    limit: usize,
) {
    if !cfg.underkill_repair_mutations || out.len() >= limit {
        return;
    }
    let bundles = find_underkill_bundles(env, player_id, base_action, cfg, caches);
    for bundle in bundles.iter().take(4) {
        if out.len() >= limit {
            break;
        }
        let mut rows = bundle.rows.clone();
        rows.sort_by(|a, b| {
            b.send
                .partial_cmp(&a.send)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for info in rows.iter() {
            if out.len() >= limit {
                break;
            }
            let src = &env.planets[info.src_idx];
            for bucket in (info.bucket + 1)..V3_SHIP_BUCKETS {
                let send = source_bucket_send(src.ships, bucket);
                if send <= info.send as f64 + 0.5 {
                    continue;
                }
                if !launch_source_safety_ok(env, mode, info.src_idx, send) {
                    continue;
                }
                let new_total = bundle.total_send - info.send as f64 + send;
                let relaxed_need = if mode == TacticalMode::Behind {
                    bundle.required - cfg.underkill_min_margin.max(1.0) as f64
                } else {
                    bundle.required
                };
                if new_total + 0.5 < relaxed_need {
                    continue;
                }
                let mut action = base_action.to_vec();
                set_v3_launch(&mut action, info.src_slot, 2, bundle.target_raw, bucket);
                push_mutation_if_new(out, local_seen, action, limit);
                break;
            }

            if out.len() >= limit {
                break;
            }
            if info.launch_mode != 1 || info.bucket != 2 {
                if let Some(send) =
                    target_mode_send_for_bucket(env, info.src_idx, bundle.target_idx, 2)
                {
                    if send > info.send as f64 + 0.5
                        && launch_source_safety_ok(env, mode, info.src_idx, send)
                    {
                        let new_total = bundle.total_send - info.send as f64 + send;
                        let relaxed_need = if mode == TacticalMode::Behind {
                            bundle.required - cfg.underkill_min_margin.max(1.0) as f64
                        } else {
                            bundle.required
                        };
                        if new_total + 0.5 >= relaxed_need {
                            let mut action = base_action.to_vec();
                            set_v3_launch(&mut action, info.src_slot, 1, bundle.target_raw, 2);
                            push_mutation_if_new(out, local_seen, action, limit);
                        }
                    }
                }
            }
        }
    }
}

fn append_bundle_completion_mutations(
    env: &OrbitEnv,
    player_id: i32,
    base_action: &[f32],
    cfg: &BudgetedSearchConfig,
    mode: TacticalMode,
    caches: &V3StepCaches,
    out: &mut Vec<Vec<f32>>,
    local_seen: &mut Vec<Vec<f32>>,
    limit: usize,
) {
    if !cfg.bundle_completion_mutations
        || out.len() >= limit
        || player_id < 0
        || player_id as usize >= env.num_agents
    {
        return;
    }
    let bundles = find_underkill_bundles(env, player_id, base_action, cfg, caches);
    let player = player_id as usize;
    for bundle in bundles.iter().take(4) {
        if out.len() >= limit {
            break;
        }
        let target = &env.planets[bundle.target_idx];
        let importance =
            underkill_target_importance(env, bundle.target_idx, player_id, bundle.mean_eta);
        let mut best: Option<(f32, usize, usize)> = None;

        for src_slot in 0..V3_MAX_NORMAL_PLANETS {
            if action_source_is_launching(base_action, src_slot) {
                continue;
            }
            let Some(&src_idx) = caches.mine[player].get(src_slot) else {
                continue;
            };
            if src_idx == bundle.target_idx {
                continue;
            }
            let src = &env.planets[src_idx];
            if src.owner != player_id || src.ships < 2.0 {
                continue;
            }
            let distance = rule_agents::dist(src.x, src.y, target.x, target.y);
            let eta = distance / rule_agents::fleet_speed(src.ships.max(1.0) * 0.5);
            let eta_limit = if env.num_agents == 2 { 75.0 } else { 62.0 };
            if eta > eta_limit && mode != TacticalMode::Behind {
                continue;
            }

            for bucket in 0..V3_SHIP_BUCKETS {
                let send = source_bucket_send(src.ships, bucket);
                if send < 1.0 {
                    continue;
                }
                if !launch_source_safety_ok(env, mode, src_idx, send) {
                    continue;
                }
                let new_total = bundle.total_send + send;
                let relaxed_need = if mode == TacticalMode::Behind {
                    bundle.required - cfg.underkill_min_margin.max(1.0) as f64
                } else {
                    bundle.required
                };
                if new_total + 0.5 < relaxed_need {
                    continue;
                }
                let post = new_total - bundle.required;
                let overkill = post.max(0.0);
                let source_safety =
                    src.ships - send - source_reserve_estimate(src.ships, src.production, mode);
                let score = importance * 1.4
                    + (bundle.deficit.min(30.0) as f32) * 0.025
                    + (source_safety as f32).clamp(-15.0, 25.0) * 0.010
                    - (eta as f32) * 0.012
                    - (overkill as f32) * 0.006
                    - if env.num_agents == 2 { 0.0 } else { 0.05 };
                if best.map_or(true, |(best_score, _, _)| score > best_score) {
                    best = Some((score, src_slot, bucket));
                }
                break;
            }
        }

        if let Some((_score, src_slot, bucket)) = best {
            let mut action = base_action.to_vec();
            set_v3_launch(&mut action, src_slot, 2, bundle.target_raw, bucket);
            push_mutation_if_new(out, local_seen, action, limit);
        }
    }
}

fn generate_local_mutations(
    env: &OrbitEnv,
    player_id: i32,
    base_actions: &[Vec<f32>],
    current_action: &[f32],
    seen_actions: &[Vec<f32>],
    opportunity: Option<&OpportunityMap>,
    mode: TacticalMode,
    cfg: &BudgetedSearchConfig,
    caches: &V3StepCaches,
    limit: usize,
) -> Vec<Vec<f32>> {
    if limit == 0 {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(limit);
    let mut local_seen = seen_actions.to_vec();
    let mut bases = Vec::with_capacity(4);
    bases.push(current_action.to_vec());
    for action in base_actions.iter().take(3) {
        if !action_duplicate(action, &bases) {
            bases.push(action.clone());
        }
    }

    for base_action in &bases {
        if out.len() >= limit {
            break;
        }
        append_underkill_repair_mutations(
            env,
            player_id,
            base_action,
            cfg,
            mode,
            caches,
            &mut out,
            &mut local_seen,
            limit,
        );
        append_bundle_completion_mutations(
            env,
            player_id,
            base_action,
            cfg,
            mode,
            caches,
            &mut out,
            &mut local_seen,
            limit,
        );
        if out.len() >= limit {
            break;
        }

        let Some(opportunity) = opportunity else {
            continue;
        };
        if opportunity.ranked.is_empty() {
            continue;
        }
        let has_pressure = action_has_pressure_launch(base_action);

        for entry in opportunity.ranked.iter().take(16) {
            if out.len() >= limit {
                break;
            }
            if entry.src_slot >= V3_MAX_NORMAL_PLANETS {
                continue;
            }
            if entry.post_capture < -8.0 && mode != TacticalMode::Behind {
                continue;
            }
            let row = entry.src_slot * 3;
            let already_launching = base_action.get(row).copied().unwrap_or(0.0) > 0.5;
            if !already_launching {
                if !cfg.raw_launch_mutations {
                    continue;
                }
                let mut action = base_action.clone();
                action[row] = 2.0;
                action[row + 1] = entry.target_raw as f32;
                action[row + 2] = entry.bucket as f32;
                push_mutation_if_new(&mut out, &mut local_seen, action, limit);
            } else {
                let old_target = base_action.get(row + 1).copied().unwrap_or(-1.0) as usize;
                let old_bucket = base_action.get(row + 2).copied().unwrap_or(0.0) as usize;
                if old_target != entry.target_raw || old_bucket != entry.bucket {
                    let mut action = base_action.clone();
                    action[row] = 2.0;
                    action[row + 1] = entry.target_raw as f32;
                    action[row + 2] = entry.bucket as f32;
                    push_mutation_if_new(&mut out, &mut local_seen, action, limit);
                }
            }
        }

        if cfg.raw_launch_mutations && !has_pressure && out.len() < limit {
            let mut action = base_action.clone();
            let mut used_sources = [false; V3_MAX_NORMAL_PLANETS];
            let mut added = 0usize;
            for entry in opportunity.ranked.iter().take(10) {
                if entry.src_slot >= V3_MAX_NORMAL_PLANETS || used_sources[entry.src_slot] {
                    continue;
                }
                if entry.source_safety < -10.0 && mode != TacticalMode::Behind {
                    continue;
                }
                let row = entry.src_slot * 3;
                if action.get(row).copied().unwrap_or(0.0) > 0.5 {
                    continue;
                }
                action[row] = 2.0;
                action[row + 1] = entry.target_raw as f32;
                action[row + 2] = entry.bucket as f32;
                used_sources[entry.src_slot] = true;
                added += 1;
                if added >= 2 {
                    break;
                }
            }
            if added > 0 {
                push_mutation_if_new(&mut out, &mut local_seen, action, limit);
            }
        }

        for src_slot in 0..V3_MAX_NORMAL_PLANETS {
            if out.len() >= limit {
                break;
            }
            let row = src_slot * 3;
            if base_action.get(row).copied().unwrap_or(0.0) <= 0.5 {
                continue;
            }
            let target_raw = base_action.get(row + 1).copied().unwrap_or(0.0) as usize;
            if target_raw < V3_MAX_NORMAL_PLANETS {
                continue;
            }
            let bucket = base_action
                .get(row + 2)
                .copied()
                .unwrap_or(0.0)
                .floor()
                .clamp(0.0, (V3_SHIP_BUCKETS - 1) as f32) as usize;
            if bucket + 1 < V3_SHIP_BUCKETS {
                let mut action = base_action.clone();
                action[row + 2] = (bucket + 1) as f32;
                push_mutation_if_new(&mut out, &mut local_seen, action, limit);
            }
            if bucket > 0 && out.len() < limit {
                let mut action = base_action.clone();
                action[row + 2] = (bucket - 1) as f32;
                push_mutation_if_new(&mut out, &mut local_seen, action, limit);
            }
            if let Some(Some(best)) = opportunity.best_by_source.get(src_slot) {
                if best.pressure_kind >= 0.65
                    && (best.target_raw != target_raw || best.bucket != bucket)
                    && out.len() < limit
                {
                    let mut action = base_action.clone();
                    action[row] = 2.0;
                    action[row + 1] = best.target_raw as f32;
                    action[row + 2] = best.bucket as f32;
                    push_mutation_if_new(&mut out, &mut local_seen, action, limit);
                }
            }
        }
    }

    out
}

fn extra_accept_margin(
    candidate_meta: ActionMeta,
    current_meta: ActionMeta,
    num_agents: usize,
    mode: TacticalMode,
    phase: TacticalPhase,
    player_id: i32,
    cfg: &BudgetedSearchConfig,
) -> f32 {
    let pressure_delta = candidate_meta.pressure - current_meta.pressure;
    let (mut margin, kind) = if pressure_delta < -0.50 {
        (cfg.extra_conservative_margin, "conservative")
    } else if pressure_delta > 0.50 {
        (cfg.extra_pressure_margin, "pressure")
    } else {
        (cfg.extra_accept_margin, "neutral")
    };

    if !cfg.extra_mode_margin {
        return margin.max(0.001);
    }

    let bundle_delta = candidate_meta.bundle_pressure - current_meta.bundle_pressure;
    let viable_delta = candidate_meta.viable_bundles - current_meta.viable_bundles;
    let exposure_delta = candidate_meta.source_exposure - current_meta.source_exposure;

    match kind {
        "pressure" => {
            if mode == TacticalMode::Behind {
                margin -= 0.008;
            } else if mode == TacticalMode::Ahead {
                margin += 0.006;
            }
            if bundle_delta > 0.20 || viable_delta > 0 {
                margin -= 0.004;
            }
            if candidate_meta.max_bundle_sources >= 3 {
                margin -= 0.002;
            }
            if exposure_delta > 8.0 && mode != TacticalMode::Behind {
                margin += 0.006;
            }
        }
        "conservative" => {
            if mode == TacticalMode::Behind {
                margin += 0.012;
            } else if mode == TacticalMode::Ahead {
                margin -= 0.008;
            }
            if bundle_delta < -0.20 || viable_delta < 0 {
                margin += 0.008;
            }
            if exposure_delta < -8.0 {
                margin -= 0.004;
            }
        }
        _ => {
            if viable_delta > 0 {
                margin -= 0.004;
            }
            if bundle_delta < -0.20 && mode != TacticalMode::Ahead {
                margin += 0.004;
            }
            if exposure_delta > 10.0 && mode == TacticalMode::Ahead {
                margin += 0.004;
            }
        }
    }

    if phase == TacticalPhase::Opening {
        if kind == "pressure" {
            margin += 0.004;
        }
    } else if phase == TacticalPhase::Terminal {
        if kind == "pressure" {
            margin += 0.010;
        } else {
            margin -= 0.004;
        }
    }

    if num_agents == 2 && player_id == 1 && mode != TacticalMode::Ahead {
        if kind == "pressure" {
            margin -= 0.003;
        } else if kind == "conservative" {
            margin += 0.003;
        }
    }

    margin.max(0.001)
}

pub fn budgeted_select_action(
    env: &OrbitEnv,
    board_spec: &BoardSpec,
    player_id: i32,
    logits: &[f32],
    target_mask: &[f32],
    cfg: &BudgetedSearchConfig,
) -> BudgetedSearchResult {
    let started_at = Instant::now();
    let mode = classify_mode(env, player_id);
    let phase = phase_from_step(env.step_count);
    let meta_caches = env.compute_v3_step_caches_no_expansions(board_spec);

    let pack = score_candidate_pack(
        env,
        board_spec,
        player_id,
        logits,
        target_mask,
        cfg.num_candidates,
        cfg.rollout_horizon,
        &cfg.opponent_agent,
        cfg.seed,
        cfg,
        mode,
        phase,
        &meta_caches,
    );
    if pack.actions.is_empty() {
        return BudgetedSearchResult {
            selected_action: vec![0.0; V3_ACTION_DIM],
            selected_idx: -1,
            selected_score: 0.0,
            scores: Vec::new(),
            base_scores: Vec::new(),
            candidate_actions: Vec::new(),
            used_aggressive: false,
            used_verify: false,
            used_extra: false,
            used_local_mutation: false,
            used_move_audit: false,
            budget_rounds: 0,
            reviewed: false,
            mode: mode_name(mode),
            phase: phase_name(phase),
        };
    }

    let mut used_aggressive = false;
    let mut used_verify = false;
    let mut used_extra = false;
    let mut used_local_mutation = false;
    let mut used_move_audit = false;
    let mut budget_rounds = 0usize;
    let mut scores = pack.scores.clone();
    let base_scores = pack.scores.clone();

    if cfg.aggressive_opp
        && remaining_ok(
            started_at,
            cfg.remaining_sec,
            cfg.aggressive_min_remaining_sec,
        )
        && need_aggressive_rollout(
            env,
            player_id,
            &pack.actions,
            cfg,
            mode,
            phase,
            &meta_caches,
        )
    {
        let aggr_pack = score_candidate_pack(
            env,
            board_spec,
            player_id,
            logits,
            target_mask,
            pack.actions.len(),
            cfg.rollout_horizon,
            "aggressive_producer",
            cfg.seed,
            cfg,
            mode,
            phase,
            &meta_caches,
        );
        if actions_same(&aggr_pack.actions, &pack.actions) {
            scores = mix_aggressive_scores(
                env,
                player_id,
                &pack.actions,
                &scores,
                &aggr_pack.scores,
                cfg,
                mode,
                &meta_caches,
            );
            used_aggressive = true;
        }
    }

    let mut reviewed = budgeted_context_ok(env, cfg)
        && budgeted_review_needed(env, player_id, &pack.actions, &scores, cfg, &meta_caches);

    if reviewed && remaining_ok(started_at, cfg.remaining_sec, cfg.verify_min_remaining_sec) {
        let verify_horizon = cfg.verify_horizon.max(cfg.rollout_horizon + 1);
        let verify_pack = score_candidate_pack(
            env,
            board_spec,
            player_id,
            logits,
            target_mask,
            pack.actions.len(),
            verify_horizon,
            &cfg.opponent_agent,
            cfg.seed,
            cfg,
            mode,
            phase,
            &meta_caches,
        );
        if actions_same(&verify_pack.actions, &pack.actions) {
            let w = cfg.verify_weight.clamp(0.0, 1.0);
            for i in 0..scores.len().min(verify_pack.scores.len()) {
                scores[i] = (1.0 - w) * scores[i] + w * verify_pack.scores[i];
            }
            used_verify = true;
            reviewed = true;
        }
    }

    let current_idx = select_sequentially(&scores, cfg.selection_margin);
    let mut current_action = pack.actions[current_idx].clone();
    let mut current_score = scores[current_idx];
    let mut current_meta = action_meta(env, player_id, &current_action, cfg, &meta_caches);
    let mut selected_idx = current_idx as isize;
    let mut seen_actions = pack.actions.clone();
    let mut full_opportunity: Option<OpportunityMap> = None;

    if budgeted_context_ok(env, cfg)
        && cfg.extra_candidates > pack.actions.len()
        && reviewed
        && remaining_ok(started_at, cfg.remaining_sec, cfg.extra_min_remaining_sec)
    {
        let rounds =
            if cfg.iterative_budget && cfg.remaining_sec.is_finite() && cfg.remaining_sec >= 0.0 {
                cfg.extra_max_rounds.max(1)
            } else {
                cfg.extra_rounds.max(1)
            };
        for round_idx in 0..rounds {
            if !remaining_ok(started_at, cfg.remaining_sec, cfg.extra_min_remaining_sec) {
                break;
            }
            budget_rounds += 1;
            let extra_seed = if cfg.extra_use_alt_seed {
                cfg.seed
                    .wrapping_add(cfg.extra_seed_delta.wrapping_mul((round_idx + 1) as u64))
            } else {
                cfg.seed
            };
            let mut extra_pack = score_candidate_pack(
                env,
                board_spec,
                player_id,
                logits,
                target_mask,
                cfg.extra_candidates,
                cfg.extra_horizon,
                &cfg.opponent_agent,
                extra_seed,
                cfg,
                mode,
                phase,
                &meta_caches,
            );
            if cfg.extra_aggressive
                && remaining_ok(
                    started_at,
                    cfg.remaining_sec,
                    cfg.aggressive_min_remaining_sec,
                )
                && need_aggressive_rollout(
                    env,
                    player_id,
                    &extra_pack.actions,
                    cfg,
                    mode,
                    phase,
                    &meta_caches,
                )
            {
                let aggr_pack = score_candidate_pack(
                    env,
                    board_spec,
                    player_id,
                    logits,
                    target_mask,
                    extra_pack.actions.len(),
                    cfg.extra_horizon,
                    "aggressive_producer",
                    extra_seed,
                    cfg,
                    mode,
                    phase,
                    &meta_caches,
                );
                if actions_same(&aggr_pack.actions, &extra_pack.actions) {
                    extra_pack.scores = mix_aggressive_scores(
                        env,
                        player_id,
                        &extra_pack.actions,
                        &extra_pack.scores,
                        &aggr_pack.scores,
                        cfg,
                        mode,
                        &meta_caches,
                    );
                    used_aggressive = true;
                }
            }

            for (idx, action) in extra_pack.actions.iter().enumerate() {
                if idx >= extra_pack.scores.len() {
                    break;
                }
                if action_duplicate(action, &seen_actions) {
                    continue;
                }
                seen_actions.push(action.clone());
                let candidate_score = extra_pack.scores[idx];
                let candidate_meta = action_meta(env, player_id, action, cfg, &meta_caches);
                let margin = extra_accept_margin(
                    candidate_meta,
                    current_meta,
                    env.num_agents,
                    mode,
                    phase,
                    player_id,
                    cfg,
                );
                if candidate_score - current_score >= margin {
                    current_action = action.clone();
                    current_score = candidate_score;
                    current_meta = candidate_meta;
                    selected_idx = -2;
                    used_extra = true;
                }
            }

            if cfg.local_mutations
                && cfg.local_mutation_limit > 0
                && remaining_ok(started_at, cfg.remaining_sec, cfg.extra_min_remaining_sec)
            {
                let mut source_filter = [false; V3_MAX_NORMAL_PLANETS];
                let mut has_filtered_source = false;
                if !cfg.raw_launch_mutations {
                    for action in
                        std::iter::once(&current_action).chain(pack.actions.iter().take(3))
                    {
                        for src_slot in 0..V3_MAX_NORMAL_PLANETS {
                            let row = src_slot * 3;
                            if action.get(row).copied().unwrap_or(0.0) > 0.5 {
                                source_filter[src_slot] = true;
                                has_filtered_source = true;
                            }
                        }
                    }
                }
                let filtered_opportunity;
                let opportunity_ref = if cfg.opportunity_map && cfg.local_mutations {
                    if cfg.raw_launch_mutations {
                        if full_opportunity.is_none() {
                            full_opportunity = build_opportunity_map(
                                env,
                                player_id,
                                mode,
                                &meta_caches,
                                true,
                                None,
                            );
                        }
                        full_opportunity.as_ref()
                    } else if has_filtered_source {
                        filtered_opportunity = build_opportunity_map(
                            env,
                            player_id,
                            mode,
                            &meta_caches,
                            true,
                            Some(&source_filter),
                        );
                        filtered_opportunity.as_ref()
                    } else {
                        None
                    }
                } else {
                    None
                };
                let local_actions = generate_local_mutations(
                    env,
                    player_id,
                    &pack.actions,
                    &current_action,
                    &seen_actions,
                    opportunity_ref,
                    mode,
                    cfg,
                    &meta_caches,
                    cfg.local_mutation_limit,
                );
                if !local_actions.is_empty() {
                    let local_scores = score_explicit_actions(
                        env,
                        board_spec,
                        player_id,
                        &local_actions,
                        cfg.extra_horizon,
                        &cfg.opponent_agent,
                        cfg.seed
                            .wrapping_add(7_777)
                            .wrapping_add((round_idx as u64) * 13_003),
                        cfg,
                        mode,
                        phase,
                        &meta_caches,
                    );
                    for (idx, action) in local_actions.iter().enumerate() {
                        if idx >= local_scores.len() {
                            break;
                        }
                        if action_duplicate(action, &seen_actions) {
                            continue;
                        }
                        seen_actions.push(action.clone());
                        let candidate_score = local_scores[idx];
                        let candidate_meta = action_meta(env, player_id, action, cfg, &meta_caches);
                        let margin = extra_accept_margin(
                            candidate_meta,
                            current_meta,
                            env.num_agents,
                            mode,
                            phase,
                            player_id,
                            cfg,
                        );
                        if candidate_score - current_score >= margin {
                            current_action = action.clone();
                            current_score = candidate_score;
                            current_meta = candidate_meta;
                            selected_idx = -3;
                            used_extra = true;
                            used_local_mutation = true;
                        }
                    }
                }
            }
        }
    }

    if cfg.move_audit
        && cfg.move_audit_max_candidates > 0
        && remaining_ok(
            started_at,
            cfg.remaining_sec,
            cfg.move_audit_min_remaining_sec,
        )
    {
        let audit_pairs = generate_move_audit_removals(
            env,
            player_id,
            &current_action,
            &seen_actions,
            cfg,
            mode,
            phase,
            &meta_caches,
        );
        if !audit_pairs.is_empty() {
            let mut audit_actions = Vec::with_capacity(audit_pairs.len() + 1);
            audit_actions.push(current_action.clone());
            for (action, _) in &audit_pairs {
                audit_actions.push(action.clone());
            }
            let audit_scores = score_explicit_actions(
                env,
                board_spec,
                player_id,
                &audit_actions,
                cfg.move_audit_horizon,
                &cfg.opponent_agent,
                cfg.seed.wrapping_add(91_337),
                cfg,
                mode,
                phase,
                &meta_caches,
            );
            if !audit_scores.is_empty() {
                let baseline = audit_scores[0];
                let mut best_delta = 0.0f32;
                let mut best_action: Option<Vec<f32>> = None;
                let mut best_score = baseline;
                for (idx, (action, info)) in audit_pairs.iter().enumerate() {
                    let Some(&candidate_score) = audit_scores.get(idx + 1) else {
                        continue;
                    };
                    let margin = move_audit_accept_margin(env, player_id, *info, mode, phase, cfg);
                    let delta = candidate_score - baseline;
                    if delta >= margin && delta > best_delta {
                        best_delta = delta;
                        best_score = candidate_score;
                        best_action = Some(action.clone());
                    }
                }
                if let Some(action) = best_action {
                    current_action = action;
                    current_score = best_score;
                    selected_idx = -4;
                    used_move_audit = true;
                }
            }
        }
    }

    let mut flat_actions = Vec::with_capacity(pack.actions.len() * V3_ACTION_DIM);
    for action in &pack.actions {
        flat_actions.extend_from_slice(action);
    }

    BudgetedSearchResult {
        selected_action: current_action,
        selected_idx,
        selected_score: current_score,
        scores,
        base_scores,
        candidate_actions: flat_actions,
        used_aggressive,
        used_verify,
        used_extra,
        used_local_mutation,
        used_move_audit,
        budget_rounds,
        reviewed,
        mode: mode_name(mode),
        phase: phase_name(phase),
    }
}

fn effective_rollout_agents(config: &MctsConfig) -> Vec<String> {
    let agents: Vec<String> = config
        .rollout_agents
        .iter()
        .map(|name| name.trim())
        .filter(|name| !name.is_empty())
        .take(3)
        .map(str::to_string)
        .collect();
    if agents.is_empty() {
        vec![config.opponent_agent.clone()]
    } else {
        agents
    }
}

fn aggregate_rollout_values(values: &[f32], aggregate: &str) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    match aggregate {
        "mean" | "avg" | "average" => values.iter().sum::<f32>() / values.len() as f32,
        "max" | "maximum" => values.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        "median" => {
            let mut sorted = values.to_vec();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mid = sorted.len() / 2;
            if sorted.len() % 2 == 0 {
                (sorted[mid - 1] + sorted[mid]) * 0.5
            } else {
                sorted[mid]
            }
        }
        _ => values.iter().copied().fold(f32::INFINITY, f32::min),
    }
}

fn rollout(
    env: &mut OrbitEnv,
    player_id: i32,
    config: &MctsConfig,
    board_spec: &BoardSpec,
    rollout_agent: &str,
) -> f32 {
    let horizon = config.rollout_horizon;

    let mut rule_agent = rule_agents::get_rule_agent(rollout_agent);
    let mut moves = Vec::with_capacity(MAX_ACTIONS);

    for _step in 0..horizon {
        if env.done {
            return env.rewards[player_id as usize];
        }

        let caches = env.compute_v3_step_caches_no_expansions(board_spec);
        let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
        for p in 0..env.num_agents {
            for a in 0..MAX_ACTIONS {
                action_bufs[p][a * 3] = -1.0;
            }
        }

        for p in 0..env.num_agents {
            rule_agent.act_into(env, p as i32, &caches.base, &mut moves);
            for (slot, &(src_id, angle, ships)) in moves.iter().take(MAX_ACTIONS).enumerate() {
                action_bufs[p][slot * 3] = src_id as f64;
                action_bufs[p][slot * 3 + 1] = angle;
                action_bufs[p][slot * 3 + 2] = ships;
            }
            env.append_v3_comet_evacuations(p, &mut action_bufs[p]);
        }

        let mut action_refs: Vec<&[f64]> = Vec::with_capacity(env.num_agents);
        for p in 0..env.num_agents {
            action_refs.push(&action_bufs[p][..]);
        }
        env.step(&action_refs);
    }

    if env.done {
        env.rewards[player_id as usize]
    } else {
        score_state(env, board_spec, player_id)
    }
}

fn evaluate_candidate(
    env: &OrbitEnv,
    board_spec: &BoardSpec,
    player_id: i32,
    candidate: &CandidateAction,
    opponent_bufs: &[[f64; ACTION_DIM]; 4],
    config: &MctsConfig,
    num_agents: usize,
) -> f32 {
    let rollout_agents = effective_rollout_agents(config);
    let mut per_agent_totals = vec![0.0f32; rollout_agents.len()];

    for rollout_idx in 0..config.num_rollouts {
        for (agent_idx, rollout_agent) in rollout_agents.iter().enumerate() {
            let mut env_clone = env.clone();

            let pre_caches = env_clone.compute_v3_step_caches_no_expansions(board_spec);
            let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
            for p in 0..num_agents {
                for a in 0..MAX_ACTIONS {
                    action_bufs[p][a * 3] = -1.0;
                }
            }

            env_clone.compile_v3_action_row_with_caches(
                player_id,
                &candidate.action_row,
                &mut action_bufs[player_id as usize],
                &pre_caches,
            );
            env_clone.append_v3_comet_evacuations(
                player_id as usize,
                &mut action_bufs[player_id as usize],
            );

            for p in 0..num_agents {
                if p == player_id as usize {
                    continue;
                }
                action_bufs[p] = opponent_bufs[p];
            }

            let mut action_refs: Vec<&[f64]> = Vec::with_capacity(num_agents);
            for p in 0..num_agents {
                action_refs.push(&action_bufs[p][..]);
            }
            env_clone.step(&action_refs);

            let value = if env_clone.done {
                env_clone.rewards[player_id as usize]
            } else if config.rollout_horizon == 0 {
                score_state(&env_clone, board_spec, player_id)
            } else {
                use rand::SeedableRng;
                env_clone.opp_rng = ChaCha8Rng::seed_from_u64(
                    config
                        .seed
                        .wrapping_add(rollout_idx as u64)
                        .wrapping_add((agent_idx as u64) * 100_000),
                );
                rollout(&mut env_clone, player_id, config, board_spec, rollout_agent)
            };
            per_agent_totals[agent_idx] += value;
        }
    }

    let per_agent_values: Vec<f32> = per_agent_totals
        .into_iter()
        .map(|total| total / config.num_rollouts as f32)
        .collect();
    aggregate_rollout_values(&per_agent_values, &config.rollout_aggregate)
}

fn build_opponent_buffers(
    env: &OrbitEnv,
    board_spec: &BoardSpec,
    player_id: i32,
    opponent_agent: &str,
) -> [[f64; ACTION_DIM]; 4] {
    let num_agents = env.num_agents;
    let pre_caches = env.compute_v3_step_caches_no_expansions(board_spec);
    let mut opponent_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
    for p in 0..num_agents {
        for a in 0..MAX_ACTIONS {
            opponent_bufs[p][a * 3] = -1.0;
        }
    }

    let mut rule_agent = rule_agents::get_rule_agent(opponent_agent);
    let mut moves = Vec::with_capacity(MAX_ACTIONS);
    for p in 0..num_agents {
        if p as i32 == player_id {
            continue;
        }
        rule_agent.act_into(env, p as i32, &pre_caches.base, &mut moves);
        for (slot, &(src_id, angle, ships)) in moves.iter().take(MAX_ACTIONS).enumerate() {
            opponent_bufs[p][slot * 3] = src_id as f64;
            opponent_bufs[p][slot * 3 + 1] = angle;
            opponent_bufs[p][slot * 3 + 2] = ships;
        }
    }
    opponent_bufs
}

pub fn candidate_observations(
    env: &OrbitEnv,
    board_spec: &BoardSpec,
    player_id: i32,
    logits: &[f32],
    target_mask: &[f32],
    config: &MctsConfig,
) -> CandidateObservationResult {
    use rand::SeedableRng;
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let dists = decode_planet_distributions(logits, target_mask);
    let mut candidates = generate_candidates(env, board_spec, player_id, &dists, config, &mut rng);
    if config.dedup_candidates {
        let mut unique: Vec<CandidateAction> = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            push_candidate_if_new(&mut unique, candidate.action_row);
        }
        candidates = unique;
    }
    let k = candidates.len();
    let num_agents = env.num_agents;
    let opponent_bufs = build_opponent_buffers(env, board_spec, player_id, &config.opponent_agent);
    let rollout_agents = effective_rollout_agents(config);
    let rollout_count = rollout_agents.len();

    let rows: Vec<(
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        eval::EvalBreakdown,
        Vec<eval::EvalBreakdown>,
        bool,
        Vec<bool>,
        f32,
        Vec<f32>,
    )> = candidates
        .par_iter()
        .enumerate()
        .map(|(idx, candidate)| {
            let mut env_clone = env.clone();
            let pre_caches = env_clone.compute_v3_step_caches_no_expansions(board_spec);
            let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
            for p in 0..num_agents {
                for a in 0..MAX_ACTIONS {
                    action_bufs[p][a * 3] = -1.0;
                }
            }

            env_clone.compile_v3_action_row_with_caches(
                player_id,
                &candidate.action_row,
                &mut action_bufs[player_id as usize],
                &pre_caches,
            );
            env_clone.append_v3_comet_evacuations(
                player_id as usize,
                &mut action_bufs[player_id as usize],
            );
            for p in 0..num_agents {
                if p != player_id as usize {
                    action_bufs[p] = opponent_bufs[p];
                }
            }

            let mut action_refs: Vec<&[f64]> = Vec::with_capacity(num_agents);
            for p in 0..num_agents {
                action_refs.push(&action_bufs[p][..]);
            }
            env_clone.step(&action_refs);

            let immediate_terminal = env_clone.done;
            let immediate_reward = env_clone.rewards[player_id as usize];
            let mut immediate_obs = vec![0.0f32; V3_OBS_DIM];
            let immediate_caches = env_clone.compute_v3_step_caches(board_spec);
            env_clone.write_v3_observation(player_id, &mut immediate_obs, &immediate_caches);
            let immediate_eval = eval::advanced_eval(
                &env_clone,
                Some(board_spec),
                Some(&immediate_caches),
                player_id as usize,
                eval::AdvancedEvalConfig::default(),
            );

            let immediate_env = env_clone.clone();
            let mut rollout_obs = Vec::with_capacity(rollout_count * V3_OBS_DIM);
            let mut rollout_eval = Vec::with_capacity(rollout_count);
            let mut rollout_terminal = Vec::with_capacity(rollout_count);
            let mut rollout_rewards = Vec::with_capacity(rollout_count);

            for (rollout_idx, rollout_agent) in rollout_agents.iter().enumerate() {
                let mut rollout_env = immediate_env.clone();
                if !rollout_env.done && config.rollout_horizon > 0 {
                    rollout_env.opp_rng = ChaCha8Rng::seed_from_u64(
                        config
                            .seed
                            .wrapping_add((idx as u64) * 1000)
                            .wrapping_add((rollout_idx as u64) * 100_000),
                    );
                    let rollout_config = MctsConfig {
                        num_candidates: config.num_candidates,
                        num_rollouts: 1,
                        rollout_horizon: config.rollout_horizon,
                        rollout_type: config.rollout_type,
                        seed: config
                            .seed
                            .wrapping_add((idx as u64) * 1000)
                            .wrapping_add((rollout_idx as u64) * 100_000),
                        opponent_agent: config.opponent_agent.clone(),
                        rollout_agents: config.rollout_agents.clone(),
                        rollout_aggregate: config.rollout_aggregate.clone(),
                        candidate_rule_agent: config.candidate_rule_agent.clone(),
                        dedup_candidates: config.dedup_candidates,
                    };
                    let _ = rollout(
                        &mut rollout_env,
                        player_id,
                        &rollout_config,
                        board_spec,
                        rollout_agent,
                    );
                }

                rollout_terminal.push(rollout_env.done);
                rollout_rewards.push(rollout_env.rewards[player_id as usize]);
                let mut one_rollout_obs = vec![0.0f32; V3_OBS_DIM];
                let rollout_caches = rollout_env.compute_v3_step_caches(board_spec);
                rollout_env.write_v3_observation(player_id, &mut one_rollout_obs, &rollout_caches);
                rollout_obs.extend(one_rollout_obs);
                rollout_eval.push(eval::advanced_eval(
                    &rollout_env,
                    Some(board_spec),
                    Some(&rollout_caches),
                    player_id as usize,
                    eval::AdvancedEvalConfig::default(),
                ));
            }

            (
                candidate.action_row.clone(),
                immediate_obs,
                rollout_obs,
                immediate_eval,
                rollout_eval,
                immediate_terminal,
                rollout_terminal,
                immediate_reward,
                rollout_rewards,
            )
        })
        .collect();

    let mut candidate_actions = Vec::with_capacity(k * V3_ACTION_DIM);
    let mut immediate_obs = Vec::with_capacity(k * V3_OBS_DIM);
    let mut rollout_obs = Vec::with_capacity(k * rollout_count * V3_OBS_DIM);
    let mut immediate_eval = Vec::with_capacity(k);
    let mut rollout_eval = Vec::with_capacity(k * rollout_count);
    let mut immediate_terminal = Vec::with_capacity(k);
    let mut rollout_terminal = Vec::with_capacity(k * rollout_count);
    let mut immediate_rewards = Vec::with_capacity(k);
    let mut rollout_rewards = Vec::with_capacity(k * rollout_count);
    for (
        action,
        imm_obs,
        roll_obs,
        imm_eval,
        roll_eval,
        imm_done,
        roll_done,
        imm_reward,
        roll_reward,
    ) in rows
    {
        candidate_actions.extend(action);
        immediate_obs.extend(imm_obs);
        rollout_obs.extend(roll_obs);
        immediate_eval.push(imm_eval);
        rollout_eval.extend(roll_eval);
        immediate_terminal.push(imm_done);
        rollout_terminal.extend(roll_done);
        immediate_rewards.push(imm_reward);
        rollout_rewards.extend(roll_reward);
    }

    CandidateObservationResult {
        candidate_actions,
        immediate_obs,
        rollout_obs,
        immediate_eval,
        rollout_eval,
        immediate_terminal,
        rollout_terminal,
        immediate_rewards,
        rollout_rewards,
        rollout_count,
        rollout_agents,
    }
}

pub fn mcts_lookahead(
    env: &OrbitEnv,
    board_spec: &BoardSpec,
    player_id: i32,
    logits: &[f32],
    target_mask: &[f32],
    config: &MctsConfig,
) -> MctsResult {
    use rand::SeedableRng;
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);

    // 1. Decode logits into per-planet probability distributions
    let dists = decode_planet_distributions(logits, target_mask);

    // 2. Generate K candidate actions
    let candidates = generate_candidates(env, board_spec, player_id, &dists, config, &mut rng);

    // 3. Compute opponent actions (rule agent)
    let num_agents = env.num_agents;
    let opponent_bufs = build_opponent_buffers(env, board_spec, player_id, &config.opponent_agent);

    // 4. Evaluate each candidate in parallel
    let candidate_values: Vec<f32> = candidates
        .par_iter()
        .enumerate()
        .map(|(idx, candidate)| {
            evaluate_candidate(
                env,
                board_spec,
                player_id,
                candidate,
                &opponent_bufs,
                &MctsConfig {
                    num_candidates: config.num_candidates,
                    num_rollouts: config.num_rollouts,
                    rollout_horizon: config.rollout_horizon,
                    rollout_type: config.rollout_type,
                    seed: config.seed.wrapping_add((idx as u64) * 1000),
                    opponent_agent: config.opponent_agent.clone(),
                    rollout_agents: config.rollout_agents.clone(),
                    rollout_aggregate: config.rollout_aggregate.clone(),
                    candidate_rule_agent: config.candidate_rule_agent.clone(),
                    dedup_candidates: config.dedup_candidates,
                },
                num_agents,
            )
        })
        .collect();

    // 5. Select the best candidate
    let mut best_idx = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in candidate_values.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }

    MctsResult {
        best_action: candidates[best_idx].action_row.clone(),
        best_value: best_val,
        best_candidate_idx: best_idx,
        candidate_values,
    }
}
