use crate::env::{OrbitEnv, ACTION_DIM, MAX_ACTIONS};
use crate::env_v3::{
    BoardSpec, V3StepCaches, V3_ACTION_DIM, V3_ACTION_LOGITS_PER_PLANET, V3_LAUNCH_CHOICES,
    V3_MAX_NORMAL_PLANETS, V3_OBS_DIM, V3_SHIP_BUCKETS, V3_SOURCE_MODE_PCTS, V3_TARGET_INDEX_DIM,
};
use crate::eval;
use crate::rule_agents;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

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
    pub initial_candidate_actions: Vec<Vec<f32>>,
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

    // Primary policy greedy row. This remains the fallback/template for
    // policy-derived variants even when explicit initial candidates are passed.
    let mut greedy = vec![0.0f32; V3_ACTION_DIM];
    for p in 0..V3_MAX_NORMAL_PLANETS {
        greedy[p * 3] = dists[p].greedy_launch as f32;
        greedy[p * 3 + 1] = dists[p].greedy_target as f32;
        greedy[p * 3 + 2] = dists[p].greedy_bucket as f32;
    }

    // Explicit first candidates, in caller-provided priority order. Python uses
    // this for multi-policy v32search candidates.
    for action_row in &config.initial_candidate_actions {
        if candidates.len() >= config.num_candidates {
            break;
        }
        candidates.push(CandidateAction {
            action_row: action_row.clone(),
        });
    }

    if candidates.is_empty() && config.num_candidates > 0 {
        // Candidate 0: greedy
        candidates.push(CandidateAction {
            action_row: greedy.clone(),
        });
    }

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
                        initial_candidate_actions: Vec::new(),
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
                    initial_candidate_actions: Vec::new(),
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
