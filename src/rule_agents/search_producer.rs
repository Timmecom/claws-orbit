//! SearchProducer — a slow, search-based rule agent (no NN).
//!
//! Idea: producer is a strong but *greedy* 1-ply planner. We wrap it in
//! rollout-based policy improvement. Each (periodic) decision we consider a
//! small toolbox of producer policies, and for each we roll the game forward
//! from the LIVE state — our seat playing that policy, opponents modelled by a
//! reference policy — to a lookahead horizon, then score the resulting position
//! (ships + weighted production, with elimination heavily penalised). We commit
//! to the policy with the best projected position and play its move.
//!
//! Re-selecting from the *live* state each cadence is the key: by mid-game the
//! real opponents' behaviour is baked into the state, so the rollout estimate is
//! far better than a pre-game board-only pick. Searching is expensive (many full
//! rollouts per turn) so this is a "slow" agent — its role is to (a) prove the
//! 4p game can be dominated and (b) be a teacher we distil a fast policy from.
//!
//! Knobs (env vars, for tuning without rebuilds):
//!   SEARCH_CADENCE  re-search every N steps (default 4)
//!   SEARCH_LOOK     rollout lookahead in steps (default 90)
//!   SEARCH_CUTOFF   stop searching after this step; then play the last pick (default 120)
//!   SEARCH_KPROD    production weight in the position score (default 30)
//!   SEARCH_OPP      opponent model policy in rollouts (default "producer")
use crate::env::{OrbitEnv, StepCaches, ACTION_DIM, EPISODE_STEPS, MAX_ACTIONS};
use crate::eval::{advanced_eval, AdvancedEvalConfig};
use crate::rule_agents::{canonicalize_action_angle, get_rule_agent, RuleAgent};

/// Toolbox of policies the search selects among (diverse, all strong-ish).
const CANDIDATES: &[&str] = &[
    "producer_coordinated",
    "producer_swarm",
    "producer_conservative",
    "producer_landgrab",
    "producer_aggressive_economist",
    "producer_fortress",
];

/// Lite candidate base set: producer + the strongest 4p economy variants PLUS
/// the board-merchant styles (swarm/landgrab/fortress). The merchants each
/// dominate a board axis the economy plans misplay — adding their plans as
/// candidates lets the search switch styles per board (e.g. swarm/landgrab on
/// many-planet boards), which fixed the bulk of lite's measured blind-spot
/// losses for a modest per-turn cost (paired with the shorter look-40 horizon).
const LITE_CANDIDATES: &[&str] = &[
    // `producer_coordinated` is a strict superset of `producer`: identical plan
    // plus, when available, coordinated multi-source strikes that crack a
    // heavily-defended target no single planet could take alone (combined waves
    // timed to co-arrive). Against takeable targets it is byte-for-byte producer,
    // so this is a pure capability add — it only differs when a defended target
    // makes a combined strike both possible and safe (margin-checked, re-timed).
    "producer_coordinated",
    "producer_conservative",
    "producer_aggressive_economist",
    "producer_swarm",
    "producer_landgrab",
    "producer_fortress",
];

/// Phalanx preset candidate set: identical to LITE_CANDIDATES but with
/// `producer_phalanx` (coordinated combined strikes) as the base candidate.
const PHALANX_CANDIDATES: &[&str] = &[
    "producer_phalanx",
    "producer_conservative",
    "producer_aggressive_economist",
    "producer_swarm",
    "producer_landgrab",
    "producer_fortress",
];

/// Lite preset plus the 4p don't-lose doctrine (`producer_warden`) as an extra
/// candidate the rollout may adopt when it projects best.
const LITE_WARDEN_CANDIDATES: &[&str] = &[
    "producer_coordinated",
    "producer_conservative",
    "producer_aggressive_economist",
    "producer_swarm",
    "producer_landgrab",
    "producer_fortress",
    "producer_warden",
];

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}
fn env_f64(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

pub struct SearchProducer {
    cached: Option<usize>, // index into CANDIDATES
    last_search: i64,
    last_step: Option<usize>,
    mode: SearchMode,
}

/// Baked deployment presets (env vars still override for tuning).
///   Full = strong slow teacher: action search, all candidates, horizon 90.
///   Lite = fast deployable:      action search, lite candidates, horizon 40.
#[derive(Clone, Copy, PartialEq)]
pub enum SearchMode {
    Full,
    Lite,
    /// Like Lite, but the base candidate is `producer_phalanx` (coordinated
    /// multi-source combined strikes). The search's rollout vets each plan, so a
    /// combined strike is only played when it actually projects better.
    Phalanx,
    /// Lite plus `producer_warden` (the 4p don't-lose-a-planet doctrine) as an
    /// extra candidate, so the rollout can adopt the warden plan when it projects
    /// best (expected mainly in 4-player). 2p falls back to the same lite plans.
    LiteWarden,
}

impl SearchProducer {
    pub fn new(mode: SearchMode) -> Self {
        Self {
            cached: None,
            last_search: -1,
            last_step: None,
            mode,
        }
    }
    fn def_look(&self) -> usize {
        match self.mode {
            SearchMode::Full => 90,
            SearchMode::Lite | SearchMode::Phalanx | SearchMode::LiteWarden => 40,
        }
    }
    fn def_lite(&self) -> bool {
        matches!(
            self.mode,
            SearchMode::Lite | SearchMode::Phalanx | SearchMode::LiteWarden
        )
    }
}

impl Default for SearchProducer {
    fn default() -> Self {
        // Plain "search_producer" defaults to the fast deployable preset.
        Self::new(SearchMode::Lite)
    }
}

/// One full rollout from a cloned state; returns my_seat's position margin.
fn rollout_margin(
    env: &OrbitEnv,
    my_seat: usize,
    policy: &str,
    opp: &str,
    cap_step: usize,
    kprod: f64,
) -> f64 {
    let n = env.num_agents;
    let mut sim = env.clone();
    let mut agents: Vec<Box<dyn RuleAgent>> = (0..n)
        .map(|s| {
            if s == my_seat {
                get_rule_agent(policy)
            } else {
                get_rule_agent(opp)
            }
        })
        .collect();
    let cap = cap_step.min(EPISODE_STEPS);
    let mut moves: Vec<(usize, f64, f64)> = Vec::with_capacity(MAX_ACTIONS);
    let mut bufs: Vec<[f64; ACTION_DIM]> = vec![[0.0; ACTION_DIM]; n];
    while !sim.done && sim.step_count < cap {
        let base = sim.compute_step_caches();
        for buf in bufs.iter_mut() {
            for a in 0..MAX_ACTIONS {
                buf[a * 3] = -1.0;
                buf[a * 3 + 1] = 0.0;
                buf[a * 3 + 2] = 0.0;
            }
        }
        for p in 0..n {
            agents[p].act_into(&sim, p as i32, &base, &mut moves);
            for (slot, (src, ang, sh)) in moves.iter().copied().take(MAX_ACTIONS).enumerate() {
                bufs[p][slot * 3] = src as f64;
                bufs[p][slot * 3 + 1] = canonicalize_action_angle(&sim, p, ang);
                bufs[p][slot * 3 + 2] = sh;
            }
            sim.append_v3_comet_evacuations(p, &mut bufs[p]);
        }
        let refs: Vec<&[f64]> = bufs.iter().map(|b| b.as_slice()).collect();
        sim.step(&refs);
    }
    // Position score: ships (planets + fleets) + kprod * owned production.
    let mut strength = vec![0.0f64; n];
    let mut alive = vec![false; n];
    for p in &sim.planets {
        if p.owner >= 0 && (p.owner as usize) < n {
            let o = p.owner as usize;
            strength[o] += p.ships + kprod * p.production;
            alive[o] = true;
        }
    }
    for f in &sim.fleets {
        if f.owner >= 0 && (f.owner as usize) < n {
            strength[f.owner as usize] += f.ships;
            alive[f.owner as usize] = true;
        }
    }
    let mine = strength[my_seat] + if alive[my_seat] { 0.0 } else { -1.0e9 };
    let best_opp = (0..n)
        .filter(|&s| s != my_seat)
        .map(|s| strength[s])
        .fold(f64::MIN, f64::max);
    mine - best_opp
}

fn fill_buf(env: &OrbitEnv, p: usize, moves: &[(usize, f64, f64)], buf: &mut [f64; ACTION_DIM]) {
    for a in 0..MAX_ACTIONS {
        buf[a * 3] = -1.0;
        buf[a * 3 + 1] = 0.0;
        buf[a * 3 + 2] = 0.0;
    }
    for (slot, (src, ang, sh)) in moves.iter().copied().take(MAX_ACTIONS).enumerate() {
        buf[slot * 3] = src as f64;
        buf[slot * 3 + 1] = canonicalize_action_angle(env, p, ang);
        buf[slot * 3 + 2] = sh;
    }
    env.append_v3_comet_evacuations(p, buf);
}

fn position_margin(sim: &OrbitEnv, my_seat: usize, kprod: f64) -> f64 {
    let n = sim.num_agents;
    let mut strength = vec![0.0f64; n];
    let mut alive = vec![false; n];
    for p in &sim.planets {
        if p.owner >= 0 && (p.owner as usize) < n {
            let o = p.owner as usize;
            strength[o] += p.ships + kprod * p.production;
            alive[o] = true;
        }
    }
    for f in &sim.fleets {
        if f.owner >= 0 && (f.owner as usize) < n {
            strength[f.owner as usize] += f.ships;
            alive[f.owner as usize] = true;
        }
    }
    let mine = strength[my_seat] + if alive[my_seat] { 0.0 } else { -1.0e9 };
    let best_opp = (0..n)
        .filter(|&s| s != my_seat)
        .map(|s| strength[s])
        .fold(f64::MIN, f64::max);
    mine - best_opp
}

/// Leaf score using the rich heuristic position evaluator (`advanced_eval`).
///
/// `advanced_eval` returns a per-seat `value_01` in [0,1] (how good the position
/// is for that seat, already measured *relative* to the others via its internal
/// margin terms). We mirror `position_margin`'s "my advantage" shape but with the
/// richer signal: leaf = my_value - max(other seats' value). The `value_01` is a
/// monotone sigmoid of the underlying linear score; for ranking candidate moves a
/// monotone transform is fine. Works for 2p and 4p (advanced_eval caps n at 4).
///
/// `advanced_eval(env, None, None, ..)` is fully self-contained: it ignores the
/// `board_spec` arg and falls back to `env.compute_step_caches()` when no v3 cache
/// is supplied, so no BoardSpec plumbing is needed here.
fn advanced_eval_margin(sim: &OrbitEnv, my_seat: usize) -> f64 {
    let n = sim.num_agents.min(4);
    if my_seat >= n {
        return 0.0;
    }
    let cfg = AdvancedEvalConfig::default();
    let mine = advanced_eval(sim, None, None, my_seat, cfg).value_01;
    let best_opp = (0..n)
        .filter(|&s| s != my_seat)
        .map(|s| advanced_eval(sim, None, None, s, cfg).value_01)
        .fold(f64::MIN, f64::max);
    let best_opp = if best_opp == f64::MIN { 0.0 } else { best_opp };
    mine - best_opp
}

/// Which leaf evaluator the action-mode rollout scores the horizon state with.
#[derive(Clone, Copy, PartialEq)]
enum LeafEval {
    /// Crude my-vs-best-opponent ships + weighted production (the default).
    Margin,
    /// Rich heuristic `advanced_eval` value, my-vs-best-opponent.
    Heu,
}

fn leaf_score(sim: &OrbitEnv, my_seat: usize, kprod: f64, leaf: LeafEval) -> f64 {
    match leaf {
        LeafEval::Margin => position_margin(sim, my_seat, kprod),
        LeafEval::Heu => advanced_eval_margin(sim, my_seat),
    }
}

/// Action-level rollout: play `first_moves` for my seat THIS step, then base
/// policy (producer) for everyone afterwards; opponents use `opp` throughout.
/// Returns my position margin at the horizon. This evaluates a concrete move
/// assuming producer-quality continuation — the rollout-improvement objective.
fn rollout_action_margin(
    env: &OrbitEnv,
    my_seat: usize,
    first_moves: &[(usize, f64, f64)],
    opp: &str,
    base: &str,
    cap_step: usize,
    kprod: f64,
    leaf: LeafEval,
) -> f64 {
    let n = env.num_agents;
    let mut sim = env.clone();
    let mut agents: Vec<Box<dyn RuleAgent>> = (0..n)
        .map(|s| {
            if s == my_seat {
                get_rule_agent(base)
            } else {
                get_rule_agent(opp)
            }
        })
        .collect();
    let cap = cap_step.min(EPISODE_STEPS);
    let mut moves: Vec<(usize, f64, f64)> = Vec::with_capacity(MAX_ACTIONS);
    let mut bufs: Vec<[f64; ACTION_DIM]> = vec![[0.0; ACTION_DIM]; n];
    let mut first = true;
    while !sim.done && sim.step_count < cap {
        let base_caches = sim.compute_step_caches();
        for p in 0..n {
            if first && p == my_seat {
                fill_buf(&sim, p, first_moves, &mut bufs[p]);
            } else {
                agents[p].act_into(&sim, p as i32, &base_caches, &mut moves);
                fill_buf(&sim, p, &moves, &mut bufs[p]);
            }
        }
        let refs: Vec<&[f64]> = bufs.iter().map(|b| b.as_slice()).collect();
        sim.step(&refs);
        first = false;
    }
    leaf_score(&sim, my_seat, kprod, leaf)
}

impl RuleAgent for SearchProducer {
    fn act(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
    ) -> Vec<(usize, f64, f64)> {
        if player_id < 0 || player_id as usize >= env.num_agents {
            return Vec::new();
        }
        if env.step_count == 0 || self.last_step.is_some_and(|l| env.step_count < l) {
            self.cached = None;
            self.last_search = -1;
        }
        self.last_step = Some(env.step_count);
        let player = player_id as usize;
        let step = env.step_count;

        let cadence = env_usize("SEARCH_CADENCE", 4).max(1);
        // Leaf evaluator for action-mode rollouts. `margin` (default) keeps the
        // crude ships+production margin at the horizon; `heu` scores the leaf with
        // the rich `advanced_eval` heuristic, which lets the rollout be MUCH
        // shorter (a few steps) for the same/stronger signal.
        let leaf = match std::env::var("SEARCH_LEAF").ok().as_deref() {
            Some("heu") => LeafEval::Heu,
            _ => LeafEval::Margin,
        };
        // The heuristic leaf is informative after only a few producer steps, so it
        // uses a short default lookahead; the margin leaf needs a long rollout.
        let def_look = match leaf {
            LeafEval::Heu => 6,
            LeafEval::Margin => self.def_look(),
        };
        let look = env_usize("SEARCH_LOOK", def_look).max(1);
        let cutoff = env_usize("SEARCH_CUTOFF", 120);
        let kprod = env_f64("SEARCH_KPROD", 30.0);
        let opp = std::env::var("SEARCH_OPP").unwrap_or_else(|_| "producer".to_string());
        // Both presets use action search; env can force "policy".
        let action_mode = match std::env::var("SEARCH_MODE").ok().as_deref() {
            Some("policy") => false,
            Some("action") => true,
            _ => true,
        };

        // ---- action-level rollout: pick the best concrete move this turn ----
        if action_mode {
            if step >= cutoff {
                return get_rule_agent("producer").act(env, player_id, caches);
            }
            // Speed: only search every SEARCH_ACADENCE turns; play producer (the
            // assumed rollout continuation) on the turns in between.
            let acad = env_usize("SEARCH_ACADENCE", 1).max(1);
            if self.last_search >= 0 && (step as i64 - self.last_search) < acad as i64 {
                return get_rule_agent("producer").act(env, player_id, caches);
            }
            self.last_search = step as i64;
            let lite = match std::env::var("SEARCH_ACAND").ok().as_deref() {
                Some("lite") => true,
                Some("full") => false,
                _ => self.def_lite(),
            };
            let cap = step + look;
            // Candidate move-sets. "lite" keeps only producer + commitment-level
            // perturbations + no-op (fast); "full" also adds the other variants'
            // plans. The teacher's edge is mostly *how much* to commit, captured
            // by the perturbations, so lite is much faster for little quality loss.
            let set: &[&str] = match self.mode {
                SearchMode::Phalanx => PHALANX_CANDIDATES,
                // Warden helps the search only in 2p; as a one-move candidate in
                // 4p it makes the search adopt warden's cautious opening without
                // its full-game phase-switch payoff, which regresses 4p (where
                // the base lite is already strong). So the deployed Lite preset
                // (and LiteWarden) add the warden candidate ONLY at 2 players.
                // Validated: 2p lite+warden beats plain lite 14-2 head-to-head,
                // while 4p is byte-identical (75% vs 3x Apex either way).
                SearchMode::Lite | SearchMode::LiteWarden if env.num_agents == 2 => {
                    LITE_WARDEN_CANDIDATES
                }
                SearchMode::Lite | SearchMode::LiteWarden => LITE_CANDIDATES,
                _ if lite => LITE_CANDIDATES,
                _ => CANDIDATES,
            };
            let mut cands: Vec<Vec<(usize, f64, f64)>> = set
                .iter()
                .map(|&c| get_rule_agent(c).act(env, player_id, caches))
                .collect();
            // `labels[j]` names the style of `cands[j]` (for SEARCH_LOG distillation
            // targets); kept in lockstep with every push below.
            let mut labels: Vec<String> = set.iter().map(|s| s.to_string()).collect();
            // SEARCH_XCAND="a,b,c": append extra candidate styles' plans (additive,
            // default empty). Lets the search adopt a board-merchant style (e.g.
            // swarm/landgrab on many-planet boards) it would otherwise never consider.
            if let Ok(extra) = std::env::var("SEARCH_XCAND") {
                for name in extra.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    cands.push(get_rule_agent(name).act(env, player_id, caches));
                    labels.push(name.to_string());
                }
            }
            let base = cands[0].clone(); // producer's plan
            if !base.is_empty() {
                // NOTE: we deliberately do NOT offer a "half commitment" candidate
                // (every wave scaled to 0.5x ships). producer only ever emits waves
                // that meet `capture_floor` (defenders-at-arrival + 1); halving the
                // ships drops each wave BELOW that floor, so the fleet arrives too
                // weak to capture and is simply absorbed — the classic "drooling"
                // failure (send 7 at a planet that needs 13, then dribble more later).
                // It is doubly bad because fleet speed grows with size, so the
                // half-wave is also slower. The legitimate "commit less" options are
                // to send FEWER whole waves (top_wave / drop_big) or to bank (noop),
                // none of which create sub-capture fleets.
                // top wave only (focus)
                cands.push(vec![base[0]]);
                labels.push("top_wave".to_string());
                // drop the largest wave (hold back the biggest commitment)
                if base.len() > 1 {
                    let big = base
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1 .2.total_cmp(&b.1 .2))
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    cands.push(
                        base.iter()
                            .enumerate()
                            .filter(|(i, _)| *i != big)
                            .map(|(_, &m)| m)
                            .collect(),
                    );
                    labels.push("drop_big".to_string());
                }
            }
            cands.push(Vec::new()); // bank / no-op
            labels.push("noop".to_string());
            let mut best_j = 0usize;
            let mut best_v = f64::MIN;
            for (j, mv) in cands.iter().enumerate() {
                let v = rollout_action_margin(env, player, mv, &opp, "producer", cap, kprod, leaf);
                if v > best_v {
                    best_v = v;
                    best_j = j;
                }
            }
            if std::env::var("SEARCH_LOG").is_ok() {
                let n = env.num_agents;
                let mut strength = vec![0.0f64; n];
                let mut myp = 0u32;
                let mut neutrals = 0u32;
                let mut total_prod = 0.0f64;
                let mut my_ships = 0.0f64;
                let mut my_prod = 0.0f64;
                for p in &env.planets {
                    total_prod += p.production;
                    if p.owner < 0 {
                        neutrals += 1;
                    } else if (p.owner as usize) < n {
                        strength[p.owner as usize] += p.ships + 8.0 * p.production;
                        if p.owner as usize == player {
                            myp += 1;
                            my_ships += p.ships;
                            my_prod += p.production;
                        }
                    }
                }
                let me = strength[player];
                let best_opp = (0..n)
                    .filter(|&s| s != player)
                    .map(|s| strength[s])
                    .fold(0.0, f64::max);
                let rel = (me - best_opp) / (me + best_opp + 1.0);
                let name = labels.get(best_j).map(|s| s.as_str()).unwrap_or("?");
                let nlaunch = cands.get(best_j).map(|m| m.len()).unwrap_or(0);
                // One training row per decision: cheap state features -> chosen style.
                // num_planets/total_prod are the board-type axes that drive the
                // teacher's style switching (see merchant-gauntlet analysis).
                eprintln!(
                    "[apick] step={} seat={} nplayers={} chosen={} nlaunch={} rel_lead={:.3} \
                     my_planets={} neutrals={} num_planets={} total_prod={:.0} \
                     my_ships={:.0} my_prod={:.0} my_str={:.0}",
                    step,
                    player,
                    n,
                    name,
                    nlaunch,
                    rel,
                    myp,
                    neutrals,
                    env.planets.len(),
                    total_prod,
                    my_ships,
                    my_prod,
                    me
                );
            }
            return cands.swap_remove(best_j);
        }

        let need_search = step < cutoff
            && (self.cached.is_none() || (step as i64 - self.last_search) >= cadence as i64);
        if need_search {
            let cap = step + look;
            let mut best_i = 0usize;
            let mut best_v = f64::MIN;
            for (i, &c) in CANDIDATES.iter().enumerate() {
                let v = rollout_margin(env, player, c, &opp, cap, kprod);
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            self.cached = Some(best_i);
            self.last_search = step as i64;
            // Distillation diagnostics: log (step, seat, chosen, cheap state
            // features) so we can learn what the teacher's switching depends on.
            if std::env::var("SEARCH_LOG").is_ok() {
                let n = env.num_agents;
                let mut ships = vec![0.0f64; n];
                let mut prod = vec![0.0f64; n];
                let mut planets = vec![0u32; n];
                for p in &env.planets {
                    if p.owner >= 0 && (p.owner as usize) < n {
                        let o = p.owner as usize;
                        ships[o] += p.ships;
                        prod[o] += p.production;
                        planets[o] += 1;
                    }
                }
                let opp_best_ships = (0..n)
                    .filter(|&s| s != player)
                    .map(|s| ships[s])
                    .fold(0.0, f64::max);
                eprintln!(
                    "[pick] step={} seat={} chosen={} my_ships={:.0} my_prod={:.0} \
                     my_planets={} opp_best_ships={:.0} lead={:.0}",
                    step,
                    player,
                    CANDIDATES[best_i],
                    ships[player],
                    prod[player],
                    planets[player],
                    opp_best_ships,
                    ships[player] - opp_best_ships
                );
            }
        }
        let chosen = CANDIDATES[self.cached.unwrap_or(0)];
        // Play the chosen policy's actual move for this turn.
        get_rule_agent(chosen).act(env, player_id, caches)
    }

    fn reset(&mut self) {
        self.cached = None;
        self.last_search = -1;
        self.last_step = None;
    }
}
