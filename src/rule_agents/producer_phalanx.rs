//! ProducerPhalanx — `producer` that RESERVES sources for a coordinated
//! combined strike BEFORE planning everything else.
//!
//! `producer_coordinated` only combined the ships left over *after* producer's
//! greedy plan, so producer routinely spent the sources first (a solo wave or a
//! regroup) and the combine had nothing left to work with — it almost never
//! fired. This variant flips the order:
//!   1. Find enemy/neutral targets that NO single owned planet can capture, and
//!      commit a coordinated multi-source wave (>= 2 sources arriving on the
//!      SAME tick, combined ships >= capture_floor * SAFETY, sized/capped, and
//!      ABANDONED if re-timing any share slips it off the shared tick).
//!   2. RESERVE those sources by zeroing their garrison in a cloned env, then
//!      let the normal producer plan the remaining planets on that clone.
//! Reserving first is what makes the combined strike actually fire, while the
//! clone keeps producer from re-using the dedicated ships. With no eligible
//! target it is byte-for-byte `producer`.

use std::collections::HashMap;

use crate::env::{OrbitEnv, StepCaches};
use crate::rule_agents::producer::{
    adaptive_config, build_garrison_status, build_positions, build_target_shortlist, capture_floor,
    cheap_enemy_pressure, estimate_existing_arrivals, intercept_angle, safe_drain, Producer,
    ProducerConfig, ProducerVariant,
};
use crate::rule_agents::{fleet_speed, RuleAgent};

/// Combined spare must clear the floor by this factor before committing.
const SAFETY: f64 = 1.15;
/// Never commit more than this multiple of the floor (no pointless overkill).
const MAX_COMMIT: f64 = 1.30;
const MIN_SOURCES: usize = 2;
const MAX_SOURCES: usize = 3;
/// A strike is abandoned if any attacking planet, after sending its share, would
/// be left with fewer ships than this fraction of the enemy pressure that can
/// reach it — i.e. it would be too weak to survive the counter-attack. This is
/// what keeps the (otherwise net-negative) combined strike from trading an
/// enemy capture for the loss of the now-stripped attackers.
const GUARD_FACTOR: f64 = 0.85;

pub struct ProducerPhalanx {
    variant: ProducerVariant,
    inner: Producer,
}

impl ProducerPhalanx {
    pub fn new(variant: ProducerVariant) -> Self {
        Self {
            variant,
            inner: Producer::new(variant),
        }
    }
}

impl RuleAgent for ProducerPhalanx {
    fn act(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
    ) -> Vec<(usize, f64, f64)> {
        if player_id < 0 || player_id as usize >= env.num_agents {
            return Vec::new();
        }
        let player = player_id as usize;
        let p_count = env.planets.len();
        if p_count == 0 || player >= caches.mine.len() || caches.mine[player].is_empty() {
            return self.inner.act(env, player_id, caches);
        }

        // Planning context on the real state (mirrors Producer::act).
        let config = if matches!(self.variant, ProducerVariant::Adaptive) {
            adaptive_config(env, player)
        } else {
            ProducerConfig::for_variant_players(self.variant, env.num_agents)
        };
        let h = config.horizon;
        let positions = build_positions(env, h);
        let alive = vec![vec![true; p_count]; h + 1];
        let arrivals = estimate_existing_arrivals(env, player, &positions, h);
        let status = build_garrison_status(env, &alive, &arrivals, h);
        let max_tick = status.owner.first().map(|v| v.len()).unwrap_or(0);

        let sources: Vec<usize> = (0..p_count)
            .filter(|&i| {
                env.planets[i].owner == player as i32
                    && env.planets[i].ships >= config.min_ships_to_launch
            })
            .collect();

        let mut combined_moves: Vec<(usize, f64, f64)> = Vec::new();
        let mut reserved = vec![false; p_count];

        if sources.len() >= MIN_SOURCES {
            let targets =
                build_target_shortlist(env, player, caches, &config, &positions, &status, &sources);
            // Spare per source = safe_drain (keeps each planet's defensive reserve).
            let mut spare = vec![0.0f64; p_count];
            for &s in &sources {
                spare[s] = safe_drain(&status, s, env.planets[s].ships, h, player).max(0.0);
            }
            // Per-planet enemy pressure (force that can reach it within horizon),
            // used to veto strikes that would strip an attacker below survivable.
            let pressure = cheap_enemy_pressure(env, player, &positions, h as f64);

            for &t in &targets {
                if t >= status.owner.len() || env.planets[t].owner == player as i32 {
                    continue;
                }
                // Group reachable, not-yet-reserved sources by arrival tick; skip
                // the target if any single source can already capture it solo
                // (that is producer's job — only combine the un-takeable ones).
                let mut by_tick: HashMap<usize, Vec<(usize, f64, f64)>> = HashMap::new();
                let mut single_capable = false;
                for &s in &sources {
                    if reserved[s] || spare[s] < 1.0 {
                        continue;
                    }
                    if let Some((angle, eta)) =
                        intercept_angle(env, player, s, t, spare[s], &positions, h)
                    {
                        let k = eta.ceil().max(1.0) as usize;
                        if k >= max_tick {
                            continue;
                        }
                        if spare[s] >= capture_floor(&status, t, k, player) {
                            single_capable = true;
                            break;
                        }
                        by_tick.entry(k).or_default().push((s, angle, spare[s]));
                    }
                }
                if single_capable {
                    continue;
                }

                // Earliest tick whose combined spare clears floor * SAFETY.
                let mut chosen: Option<(usize, f64, Vec<(usize, f64, f64)>)> = None;
                for (&k, group) in by_tick.iter() {
                    if group.len() < MIN_SOURCES {
                        continue;
                    }
                    let floor_k = capture_floor(&status, t, k, player);
                    let total: f64 = group.iter().map(|g| g.2).sum();
                    if total >= floor_k * SAFETY && chosen.as_ref().map(|c| k < c.0).unwrap_or(true)
                    {
                        chosen = Some((k, floor_k, group.clone()));
                    }
                }
                let Some((k, floor_k, mut group)) = chosen else {
                    continue;
                };

                // Size the strike: aim for floor * SAFETY (capped at MAX_COMMIT),
                // drawing from the largest sources. Round each share UP so flooring
                // never drops the combined total below the capture floor, then
                // require the committed total to actually clear `floor_k`.
                let need = (floor_k * SAFETY).min(floor_k * MAX_COMMIT + 1.0);
                group.sort_by(|a, b| b.2.total_cmp(&a.2));
                let mut committed = 0.0;
                let mut strike: Vec<(usize, f64)> = Vec::new();
                for &(s, _angle, sp) in group.iter().take(MAX_SOURCES) {
                    if committed >= need {
                        break;
                    }
                    let give = (need - committed).min(sp).ceil().min(sp).max(1.0);
                    strike.push((s, give));
                    committed += give;
                }
                if strike.len() < MIN_SOURCES || committed < floor_k {
                    continue;
                }

                // Re-verify each share STILL lands on tick k at its actual size
                // (fleet speed depends on ship count, shifting the lead angle/eta).
                let mut verified: Vec<(usize, f64, f64)> = Vec::new();
                let mut ok = true;
                for &(s, give) in &strike {
                    match intercept_angle(env, player, s, t, give, &positions, h) {
                        Some((angle, eta)) if eta.ceil().max(1.0) as usize == k => {
                            verified.push((s, angle, give));
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok || verified.len() < MIN_SOURCES {
                    continue;
                }

                // Vulnerability guard: abandon the strike if any attacker would be
                // left too weak to survive the enemy pressure that can reach it.
                // Without this the strike trades an enemy capture for losing the
                // stripped attackers against a strong opponent (the measured 0-6-4
                // regression vs lite). The struck target `t` is being captured, so
                // it won't counter-attack — subtract its own contribution to each
                // attacker's pressure before testing.
                let tp = &env.planets[t];
                let t_reach = (fleet_speed(tp.ships.max(1.0)) * h as f64).max(1e-6);
                let unsafe_strike = verified.iter().any(|&(s, _angle, give)| {
                    let sp = &env.planets[s];
                    let dts = ((tp.x - sp.x).powi(2) + (tp.y - sp.y).powi(2)).sqrt();
                    let t_contrib = tp.ships * (1.0 - dts / t_reach).max(0.0);
                    let adj_pressure = (pressure[s] - t_contrib).max(0.0);
                    let remaining = (sp.ships - give).max(0.0);
                    remaining < GUARD_FACTOR * adj_pressure
                });
                if unsafe_strike {
                    continue;
                }

                if std::env::var("PHALANX_LOG").is_ok() {
                    let total: f64 = verified.iter().map(|v| v.2).sum();
                    eprintln!(
                        "[phalanx] step={} target={} tick={} floor={:.0} sources={} total={:.0}",
                        env.step_count,
                        t,
                        k,
                        floor_k,
                        verified.len(),
                        total
                    );
                }
                for &(s, angle, give) in &verified {
                    combined_moves.push((env.planets[s].id, angle, give));
                    reserved[s] = true; // dedicate this source to the strike this turn
                }
            }
        }

        // Plan the rest with normal producer. If we reserved sources, run it on a
        // clone whose reserved garrisons are emptied so it never re-uses the
        // ships dedicated to the combined strike.
        let producer_moves = if combined_moves.is_empty() {
            self.inner.act(env, player_id, caches)
        } else {
            let mut clone = env.clone();
            for (s, &is_res) in reserved.iter().enumerate() {
                if is_res {
                    clone.planets[s].ships = 0.0;
                }
            }
            let caches2 = clone.compute_step_caches();
            self.inner.act(&clone, player_id, &caches2)
        };

        let mut moves = combined_moves;
        moves.extend(producer_moves);
        moves
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}
