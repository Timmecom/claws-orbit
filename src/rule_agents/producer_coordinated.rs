//! ProducerCoordinated — `producer` plus coordinated multi-source strikes.
//!
//! Base `producer` only ever launches a wave that ALONE meets a target's
//! capture floor (defenders-at-arrival + 1); it never splits a capture across
//! planets. Strong play does: send e.g. 25 from one planet and 17 from another
//! so they ARRIVE ON THE SAME TICK and the combined 42 cracks a planet defended
//! by ~40 that neither could take alone.
//!
//! This variant runs the normal producer plan first, then ADDITIVELY appends
//! combined strikes for enemy/neutral targets that no single owned planet can
//! capture. To avoid recreating the "drooling" (insufficient fleets that arrive
//! piecemeal and are simply absorbed), a combined strike fires only when:
//!   * >= 2 sources reach the target on the SAME arrival tick k, AND
//!   * their combined spare ships clear `capture_floor(k) * SAFETY` (timing and
//!     production slack), AND
//!   * after sizing each source's share, every share STILL independently
//!     intercepts the target on tick k (otherwise the strike is abandoned).
//! It never alters producer's own waves and only spends ships left over after
//! the base plan, so the worst case is ~producer — it can only convert
//! captures producer would otherwise have skipped.

use std::collections::HashMap;

use crate::env::{OrbitEnv, StepCaches};
use crate::rule_agents::producer::{
    adaptive_config, build_garrison_status, build_positions, build_target_shortlist, capture_floor,
    estimate_existing_arrivals, intercept_angle, safe_drain, Producer, ProducerConfig,
    ProducerVariant,
};
use crate::rule_agents::RuleAgent;

/// Combined spare must exceed the floor by this factor before we commit (covers
/// arrival-tick rounding and defense growth between planning and impact).
const SAFETY: f64 = 1.15;
/// Never commit more than this multiple of the floor (no pointless overkill).
const MAX_COMMIT: f64 = 1.30;
const MIN_SOURCES: usize = 2;
const MAX_SOURCES: usize = 3;

pub struct ProducerCoordinated {
    variant: ProducerVariant,
    inner: Producer,
}

impl ProducerCoordinated {
    pub fn new(variant: ProducerVariant) -> Self {
        Self {
            variant,
            inner: Producer::new(variant),
        }
    }
}

impl RuleAgent for ProducerCoordinated {
    fn act(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
    ) -> Vec<(usize, f64, f64)> {
        if player_id < 0 || player_id as usize >= env.num_agents {
            return Vec::new();
        }
        // 1) Normal producer plan — unchanged behaviour.
        let mut moves = self.inner.act(env, player_id, caches);
        let player = player_id as usize;
        let p_count = env.planets.len();
        if p_count == 0 || player >= caches.mine.len() || caches.mine[player].is_empty() {
            return moves;
        }

        // 2) Rebuild the planning context (mirrors Producer::act).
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

        // Ships already committed by the base plan, keyed by planet id.
        let mut committed: HashMap<usize, f64> = HashMap::new();
        for &(sid, _angle, ships) in &moves {
            *committed.entry(sid).or_insert(0.0) += ships;
        }

        // Owned sources with launchable garrison.
        let sources: Vec<usize> = (0..p_count)
            .filter(|&i| {
                env.planets[i].owner == player as i32
                    && env.planets[i].ships >= config.min_ships_to_launch
            })
            .collect();
        if sources.len() < MIN_SOURCES {
            return moves;
        }

        let targets =
            build_target_shortlist(env, player, caches, &config, &positions, &status, &sources);

        // Spare ships per source idx after the base plan (respects safe_drain's
        // defensive reserve, so combined strikes never strip a planet's guard).
        let mut spare = vec![0.0f64; p_count];
        for &s in &sources {
            let used = *committed.get(&env.planets[s].id).unwrap_or(&0.0);
            spare[s] = (safe_drain(&status, s, env.planets[s].ships, h, player) - used).max(0.0);
        }

        // Valid arrival ticks index the garrison-status timeline [0, horizon].
        let max_tick = status.owner.first().map(|v| v.len()).unwrap_or(0);
        for &t in &targets {
            if t >= status.owner.len() {
                continue;
            }
            if env.planets[t].owner == player as i32 {
                continue; // only enemy/neutral targets are combine candidates
            }
            // Group reachable sources by arrival tick; bail if any single source
            // can already take the target (producer's job, not ours).
            let mut by_tick: HashMap<usize, Vec<(usize, f64, f64)>> = HashMap::new();
            let mut single_capable = false;
            for &s in &sources {
                if spare[s] < 1.0 {
                    continue;
                }
                if let Some((angle, eta)) =
                    intercept_angle(env, player, s, t, spare[s], &positions, h)
                {
                    let k = eta.ceil().max(1.0) as usize;
                    if k >= max_tick {
                        continue; // arrives past the planning horizon — ignore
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

            // Pick the earliest tick whose combined spare clears floor * SAFETY.
            let mut chosen: Option<(usize, f64, Vec<(usize, f64, f64)>)> = None;
            for (&k, group) in by_tick.iter() {
                if group.len() < MIN_SOURCES {
                    continue;
                }
                let floor_k = capture_floor(&status, t, k, player);
                let total: f64 = group.iter().map(|g| g.2).sum();
                if total >= floor_k * SAFETY && chosen.as_ref().map(|c| k < c.0).unwrap_or(true) {
                    chosen = Some((k, floor_k, group.clone()));
                }
            }
            let Some((k, floor_k, mut group)) = chosen else {
                continue;
            };

            // Size the strike (floor * SAFETY, capped) across the largest sources.
            let need = (floor_k * SAFETY).min(floor_k * MAX_COMMIT + 1.0);
            group.sort_by(|a, b| b.2.total_cmp(&a.2));
            let mut remaining = need;
            let mut strike: Vec<(usize, f64)> = Vec::new();
            for &(s, _angle, sp) in group.iter().take(MAX_SOURCES) {
                if remaining <= 0.0 {
                    break;
                }
                let give = sp.min(remaining).floor().max(1.0);
                strike.push((s, give));
                remaining -= give;
            }
            if remaining > 0.0 || strike.len() < MIN_SOURCES {
                continue; // couldn't raise a decisive combined wave within the cap
            }

            // Re-verify each share STILL lands on tick k at its actual size
            // (fleet speed depends on ship count, so the lead angle/eta shift).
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

            // Commit: append the co-arriving waves and consume spare.
            if std::env::var("COORD_LOG").is_ok() {
                let total: f64 = verified.iter().map(|v| v.2).sum();
                eprintln!(
                    "[coord-strike] step={} target={} tick={} floor={:.0} sources={} total={:.0}",
                    env.step_count,
                    t,
                    k,
                    floor_k,
                    verified.len(),
                    total
                );
            }
            for &(s, angle, give) in &verified {
                moves.push((env.planets[s].id, angle, give));
                spare[s] = (spare[s] - give).max(0.0);
            }
        }

        moves
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}
