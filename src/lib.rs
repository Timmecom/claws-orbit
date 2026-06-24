mod env;
mod env_v3;
mod eval;
mod gen;
mod mcts;
mod rule_agents;

use env::{
    CometGroup, Fleet, OrbitEnv, Planet, StepCaches, ACTION_DIM, ENEMY_PLANET_BLOCK, GLOBAL_FEATS,
    INVALID_PENALTY, MAX_ACTIONS, MAX_PLANETS, MY_PLANET_BLOCK, OBS_DIM, PLANET_FEATS, REWARD_CLIP,
    SHAPING_GAMMA, SHAPING_SCALE, TARGET_INDEX_DIM,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList, PyTuple};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use env_v3::{
    zero_v3_non_core_observation, BoardSpec, V3CacheProfile, V3_ACTION_CHANNELS, V3_ACTION_DIM,
    V3_ACTION_LOGITS_PER_PLANET, V3_BOARDSPEC_FEATS, V3_ENEMY_PLANET_BLOCK, V3_EXPANSION_FEATS,
    V3_GLOBAL_FEATS, V3_INVALID_PENALTY, V3_LAUNCH_CHOICES, V3_MAX_EXPANSION_CANDIDATES,
    V3_MAX_NORMAL_PLANETS, V3_MY_PLANET_BLOCK, V3_OBS_DIM, V3_PLANET_FEATS, V3_PLAYER_FEATS,
    V3_QUADRANT_FEATS, V3_REWARD_CLIP, V3_SHAPING_GAMMA, V3_SHAPING_SCALE, V3_SHIP_BUCKETS,
    V3_TARGET_INDEX_DIM, V3_TARGET_MASK_BLOCK, V3_USE_START_AWARE_BOARD_SPEC,
};

/// Soft-cap scale `K` for the Option 1 anti-drizzle penalty. The penalty is
/// `λ·tanh(Σw / K)`, so a single step's penalty is bounded by `λ` regardless of
/// how many tiny fleets are airborne — it cannot saturate `V3_REWARD_CLIP` and
/// swamp the terminal/shaping signal.
const V3_ANTI_DRIZZLE_SOFTCAP_K: f32 = 8.0;

fn parse_rollout_agents(text: &str) -> PyResult<Vec<String>> {
    let agents: Vec<String> = text
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .collect();
    if agents.len() > 3 {
        return Err(PyValueError::new_err(
            "rollout_agent accepts at most 3 comma-separated rule agents",
        ));
    }
    Ok(agents)
}

fn parse_rollout_aggregate(text: &str) -> PyResult<String> {
    let normalized = text.trim().to_ascii_lowercase();
    let aggregate = if normalized.is_empty() {
        "min".to_string()
    } else {
        normalized
    };
    match aggregate.as_str() {
        "min" | "minimum" | "mean" | "avg" | "average" | "median" | "max" | "maximum" => {
            Ok(aggregate)
        }
        _ => Err(PyValueError::new_err(
            "rollout_aggregate must be one of: min, mean, median, max",
        )),
    }
}
const V3_SNAPSHOT_SCHEMA_VERSION: u32 = 1;

fn mirror_rule_action_buffer_2p(
    env: &OrbitEnv,
    source: &[f64; ACTION_DIM],
    destination: &mut [f64; ACTION_DIM],
) {
    for slot in 0..MAX_ACTIONS {
        let base = slot * 3;
        destination[base] = -1.0;
        destination[base + 1] = 0.0;
        destination[base + 2] = 0.0;
        if source[base] < 0.0 || source[base + 2] < 1.0 {
            continue;
        }
        let Some(source_id) = crate::rule_agents::mirrored_source_id_2p(env, source[base] as usize)
        else {
            continue;
        };
        destination[base] = source_id as f64;
        destination[base + 1] = crate::rule_agents::canonicalize_action_angle(
            env,
            1,
            source[base + 1] + std::f64::consts::PI,
        );
        destination[base + 2] = source[base + 2];
    }
}

/// Per-step "survival" reward paid to the learner on every alive (non-terminal)
/// step (`c·(1−γ^T)/(1−γ)` accumulated; a length incentive that, unlike a
/// terminal bonus, is not cancelled by discounting). Disabled (0.0) for the
/// clean-baseline run — re-enable to incentivize longer games; ~0.001–0.003 is
/// the useful band (above ~0.0015 a winning agent starts stalling to farm it).
const V3_SURVIVAL_REWARD: f32 = 0.0;
const V3_4P_PLANET_EVENT_REWARD_ENABLED: bool = true;
const V3_4P_PLANET_EVENT_USE_PRODUCTION_WEIGHTING: bool = true;
const V3_4P_CAPTURE_REWARD: f32 = 0.0008;
const V3_4P_LOSS_PENALTY: f32 = 0.004;

/// Assemble one V3 learner reward:
/// `terminal + β(γΦ′−Φ) − invalid − λ·tanh(Σw/K) + 4p_events + survival`,
/// clamped to `±V3_REWARD_CLIP`. `drizzle_weight` is the learner seat's
/// `drizzle_weight_per` from the post-step caches. With `anti_drizzle_lambda == 0.0`
/// (the default) the drizzle term vanishes. The 4p event term can be raw
/// capture/loss counts or production-weighted, controlled by
/// `V3_4P_PLANET_EVENT_USE_PRODUCTION_WEIGHTING`. `survival` is
/// `V3_SURVIVAL_REWARD` on alive steps and 0 on the terminal step (detected via
/// `terminal == 0.0`, which holds because the done step always carries a
/// nonzero ±win/loss value).
#[inline]
fn assemble_v3_reward(
    num_agents: usize,
    terminal: f32,
    phi_prev: f64,
    phi_next: f64,
    invalid_count: u32,
    captures: u32,
    losses: u32,
    captured_production: f32,
    lost_production: f32,
    shaping_scale: f32,
    anti_drizzle_lambda: f32,
    drizzle_weight: f64,
) -> f32 {
    let dense = shaping_scale * ((V3_SHAPING_GAMMA as f32) * (phi_next as f32) - (phi_prev as f32));
    let invalid = V3_INVALID_PENALTY * invalid_count as f32;
    let drizzle = if anti_drizzle_lambda > 0.0 {
        anti_drizzle_lambda * (drizzle_weight as f32 / V3_ANTI_DRIZZLE_SOFTCAP_K).tanh()
    } else {
        0.0
    };
    let planet_events = if V3_4P_PLANET_EVENT_REWARD_ENABLED && num_agents == 4 {
        let (capture_value, loss_value) = if V3_4P_PLANET_EVENT_USE_PRODUCTION_WEIGHTING {
            (captured_production, lost_production)
        } else {
            (captures as f32, losses as f32)
        };
        V3_4P_CAPTURE_REWARD * capture_value - V3_4P_LOSS_PENALTY * loss_value
    } else {
        0.0
    };
    // Per-step survival reward, paid only on alive (non-terminal) steps. The
    // call sites pass `terminal == 0.0` for every non-terminal step and a
    // strictly nonzero win/loss value (±1 ± bonus) on the done step, so this
    // branch selects living steps without threading a `done` flag through every
    // stepping path.
    let survival = if terminal == 0.0 {
        V3_SURVIVAL_REWARD
    } else {
        0.0
    };
    (terminal + dense - invalid - drizzle + planet_events + survival)
        .clamp(-V3_REWARD_CLIP, V3_REWARD_CLIP)
}

/// Free-standing point-to-segment distance function mirroring
/// orbit_wars.py::point_to_segment_distance (returns the *distance*, not squared).
#[pyfunction]
fn point_to_segment_distance(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let l2 = dx * dx + dy * dy;
    if l2 == 0.0 {
        let ex = px - ax;
        let ey = py - ay;
        return (ex * ex + ey * ey).sqrt();
    }
    let mut t = ((px - ax) * dx + (py - ay) * dy) / l2;
    if t < 0.0 {
        t = 0.0;
    } else if t > 1.0 {
        t = 1.0;
    }
    let proj_x = ax + t * dx;
    let proj_y = ay + t * dy;
    let ex = px - proj_x;
    let ey = py - proj_y;
    (ex * ex + ey * ey).sqrt()
}

fn reward_breakdown_to_py(py: Python<'_>, env: &OrbitEnv) -> PyResult<PyObject> {
    let caches = env.compute_step_caches();
    let n = env.num_agents;
    let ships = &caches.ships_per;
    let prod = &caches.prod_per;
    let planets = &caches.planet_count_per;
    let drizzle = &caches.drizzle_weight_per;

    let total_s: f64 = ships[..n].iter().sum();
    let total_p: f64 = prod[..n].iter().sum();
    let total_pl: f64 = planets[..n].iter().map(|&c| c as f64).sum();
    let total_drizzle: f64 = drizzle[..n].iter().sum();
    let planets_f: [f64; 4] = [
        planets[0] as f64,
        planets[1] as f64,
        planets[2] as f64,
        planets[3] as f64,
    ];

    let soft_other = |v: &[f64; 4], total: f64, me: usize| -> f64 {
        let scale = env::POTENTIAL_SOFT_TAU / (1.0 + total);
        let mut wsum = 0.0_f64;
        let mut acc = 0.0_f64;
        for i in 0..n {
            if i == me {
                continue;
            }
            let w = (scale * v[i]).exp();
            wsum += w;
            acc += w * v[i];
        }
        if wsum > 0.0 {
            acc / wsum
        } else {
            0.0
        }
    };

    let rows = PyList::empty(py);
    for me in 0..n {
        let en_s = soft_other(ships, total_s, me);
        let en_p = soft_other(prod, total_p, me);
        let en_pl = soft_other(&planets_f, total_pl, me);
        let ship_margin = (ships[me] - en_s) / (1.0 + total_s);
        let prod_margin = (prod[me] - en_p) / (1.0 + total_p);
        let planet_margin = (planets[me] as f64 - en_pl) / (1.0 + total_pl);
        let frag_margin = drizzle[me] / (1.0 + total_drizzle);
        let weighted_sum = 0.55 * ship_margin + 0.30 * prod_margin + 0.15 * planet_margin;
        let raw_potential = weighted_sum - env.drizzle_phi_coef * frag_margin;

        let item = PyDict::new(py);
        item.set_item("player", me)?;
        item.set_item("shipMargin", ship_margin)?;
        item.set_item("prodMargin", prod_margin)?;
        item.set_item("planetMargin", planet_margin)?;
        item.set_item("fragMargin", frag_margin)?;
        item.set_item("weightedMargin", weighted_sum)?;
        item.set_item("rawPotential", raw_potential)?;
        item.set_item("potential", caches.potential_per[me])?;
        item.set_item("phiPrev", env.phi_prev.get(me).copied().unwrap_or(0.0))?;
        item.set_item("reward", env.rewards.get(me).copied().unwrap_or(0.0))?;
        rows.append(item)?;
    }
    Ok(rows.into())
}

/// Batched Orbit Wars environment.
///
/// All environments step in parallel across CPU cores, released from the GIL.
/// Actions shape: (num_envs, num_agents, MAX_ACTIONS, 3) float64.
/// Observations shape: (num_envs, num_agents, OBS_DIM) float32.
/// Rewards shape: (num_envs, num_agents) float32.
/// Dones shape: (num_envs,) bool.
/// Action masks shape: (num_envs, num_agents, MAX_PLANETS) float32.
#[pyclass]
pub struct VectorizedOrbitWars {
    envs: Vec<OrbitEnv>,
    num_envs: usize,
    num_agents: usize,
    auto_reset: bool,
    next_seed: u64,
    initial_episode_pending: bool,
    shaping_scale: f32,
    /// No-op placeholder so the per-step `let _anti_drizzle_lambda =
    /// self.anti_drizzle_lambda;` capture compiles uniformly across the V2 and
    /// V3 step functions. The V2 reward path never applies the anti-drizzle
    /// penalty (only `VectorizedOrbitWarsV3` exposes a setter); this stays 0.0.
    anti_drizzle_lambda: f32,
}

impl VectorizedOrbitWars {
    fn clear_initial_episode_pending(&mut self) {
        self.initial_episode_pending = false;
    }

    fn maybe_reset_all(&mut self, py: Python<'_>) {
        if self.initial_episode_pending {
            self.initial_episode_pending = false;
            return;
        }
        py.allow_threads(|| {
            self.envs.par_iter_mut().for_each(|env| env.reset());
        });
    }

    fn fill_current_all_obs(&self, py: Python<'_>, obs: &mut [f32]) {
        let num_agents = self.num_agents;
        py.allow_threads(|| {
            self.envs
                .par_iter()
                .zip(obs.par_chunks_mut(num_agents * OBS_DIM))
                .for_each(|(env, out)| {
                    let caches = env.compute_step_caches();
                    for p in 0..num_agents {
                        let base = p * OBS_DIM;
                        env.write_normalized_observation_with_caches(
                            p as i32,
                            &mut out[base..base + OBS_DIM],
                            &caches,
                        );
                    }
                });
        });
    }

    fn fill_current_reset_view_fixed(
        &self,
        py: Python<'_>,
        learner_idx: usize,
        obs: &mut [f32],
        opp_obs: &mut [f32],
    ) {
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;
        py.allow_threads(|| {
            self.envs
                .par_iter()
                .zip(obs.par_chunks_mut(OBS_DIM))
                .zip(opp_obs.par_chunks_mut(num_opps * OBS_DIM))
                .for_each(|((env, obs_out), opp_out)| {
                    let caches = env.compute_step_caches();
                    env.write_normalized_observation_with_caches(
                        learner_idx as i32,
                        obs_out,
                        &caches,
                    );
                    let mut opi = 0usize;
                    for p in 0..num_agents {
                        if p == learner_idx {
                            continue;
                        }
                        let base = opi * OBS_DIM;
                        env.write_normalized_observation_with_caches(
                            p as i32,
                            &mut opp_out[base..base + OBS_DIM],
                            &caches,
                        );
                        opi += 1;
                    }
                });
        });
    }

    fn fill_current_reset_view_seated(
        &self,
        py: Python<'_>,
        learner_slice: &[i64],
        obs: &mut [f32],
        opp_obs: &mut [f32],
    ) {
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;
        py.allow_threads(|| {
            self.envs
                .par_iter()
                .enumerate()
                .zip(obs.par_chunks_mut(OBS_DIM))
                .zip(opp_obs.par_chunks_mut(num_opps * OBS_DIM))
                .for_each(|(((env_idx, env), obs_out), opp_out)| {
                    let learner_idx = learner_slice[env_idx] as usize;
                    let caches = env.compute_step_caches();
                    env.write_normalized_observation_with_caches(
                        learner_idx as i32,
                        obs_out,
                        &caches,
                    );
                    let mut opi = 0usize;
                    for p in 0..num_agents {
                        if p == learner_idx {
                            continue;
                        }
                        let base = opi * OBS_DIM;
                        env.write_normalized_observation_with_caches(
                            p as i32,
                            &mut opp_out[base..base + OBS_DIM],
                            &caches,
                        );
                        opi += 1;
                    }
                });
        });
    }
}

#[pymethods]
impl VectorizedOrbitWars {
    #[new]
    #[pyo3(signature = (num_envs, num_agents=2, seed=42, auto_reset=true))]
    pub fn new(
        py: Python<'_>,
        num_envs: usize,
        num_agents: usize,
        seed: u64,
        auto_reset: bool,
    ) -> PyResult<Self> {
        if num_agents != 2 && num_agents != 4 {
            return Err(PyValueError::new_err("num_agents must be 2 or 4"));
        }
        // OrbitEnv::new -> reset_internal -> Python::with_gil. If we ran the
        // parallel constructor with the GIL still held by the calling thread,
        // rayon workers would block forever in PyGILState_Ensure while we
        // block in collect() waiting for them. Release the GIL for the
        // duration so workers can serialize on it.
        let envs: Vec<OrbitEnv> = py.allow_threads(|| {
            (0..num_envs)
                .into_par_iter()
                .map(|i| OrbitEnv::new(seed.wrapping_add(i as u64), num_agents))
                .collect()
        });
        Ok(Self {
            envs,
            num_envs,
            num_agents,
            auto_reset,
            next_seed: seed.wrapping_add(num_envs as u64),
            initial_episode_pending: true,
            shaping_scale: SHAPING_SCALE,
            anti_drizzle_lambda: 0.0,
        })
    }

    #[getter]
    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[getter]
    pub fn num_agents(&self) -> usize {
        self.num_agents
    }

    #[getter]
    pub fn shaping_scale(&self) -> f32 {
        self.shaping_scale
    }

    pub fn set_shaping_scale(&mut self, beta: f32) {
        self.shaping_scale = beta.clamp(0.0, 1.0);
    }

    #[getter]
    pub fn obs_dim(&self) -> usize {
        OBS_DIM
    }

    #[getter]
    pub fn action_dim(&self) -> usize {
        ACTION_DIM
    }

    #[getter]
    pub fn max_planets(&self) -> usize {
        MAX_PLANETS
    }

    #[getter]
    pub fn max_actions(&self) -> usize {
        MAX_ACTIONS
    }

    #[getter]
    pub fn target_index_dim(&self) -> usize {
        TARGET_INDEX_DIM
    }

    #[getter]
    pub fn planet_feats(&self) -> usize {
        PLANET_FEATS
    }

    #[getter]
    pub fn global_feats(&self) -> usize {
        GLOBAL_FEATS
    }

    #[getter]
    pub fn my_planet_block(&self) -> usize {
        MY_PLANET_BLOCK
    }

    #[getter]
    pub fn enemy_planet_block(&self) -> usize {
        ENEMY_PLANET_BLOCK
    }

    /// Reset all envs. Returns observations (num_envs, num_agents, OBS_DIM).
    pub fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<pyo3::Bound<'py, PyArray3<f32>>> {
        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        self.maybe_reset_all(py);
        let mut obs = vec![0.0f32; num_envs * num_agents * OBS_DIM];
        self.fill_current_all_obs(py, &mut obs);
        Ok(obs
            .into_pyarray(py)
            .reshape([num_envs, num_agents, OBS_DIM])
            .unwrap())
    }

    /// Step the batch.
    ///
    /// actions: (num_envs, num_agents, MAX_ACTIONS, 3) float64, C-contiguous
    /// Returns dict with keys: obs, reward, done, action_mask.
    pub fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray3<f64>,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        // Accept (num_envs, num_agents, MAX_ACTIONS*3) as a flat inner dim.
        let shape = actions.shape();
        if shape.len() != 3 {
            return Err(PyValueError::new_err(
                "actions must have shape (num_envs, num_agents, MAX_ACTIONS*3)",
            ));
        }
        if shape[0] != self.num_envs || shape[1] != self.num_agents || shape[2] != ACTION_DIM {
            return Err(PyValueError::new_err(format!(
                "expected actions shape ({}, {}, {}), got ({}, {}, {})",
                self.num_envs, self.num_agents, ACTION_DIM, shape[0], shape[1], shape[2]
            )));
        }
        let actions_slice = match actions.as_slice() {
            Ok(s) => s,
            Err(_) => {
                return Err(PyValueError::new_err(
                    "actions must be C-contiguous float64 array",
                ));
            }
        };

        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let auto_reset = self.auto_reset;

        let mut obs = vec![0.0f32; num_envs * num_agents * OBS_DIM];
        let mut reward = vec![0.0f32; num_envs * num_agents];
        let mut done = vec![false; num_envs];
        let mut mask = vec![0.0f32; num_envs * num_agents * MAX_PLANETS];
        let mut terminated = vec![false; num_envs];
        let mut is_success = vec![false; num_envs];

        let per_env_action_len = num_agents * ACTION_DIM;
        let per_env_obs_len = num_agents * OBS_DIM;
        let per_env_mask_len = num_agents * MAX_PLANETS;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .zip(actions_slice.par_chunks(per_env_action_len))
                .zip(obs.par_chunks_mut(per_env_obs_len))
                .zip(reward.par_chunks_mut(num_agents))
                .zip(done.par_iter_mut())
                .zip(mask.par_chunks_mut(per_env_mask_len))
                .zip(terminated.par_iter_mut())
                .zip(is_success.par_iter_mut())
                .for_each(
                    |(
                        (
                            (
                                ((((env_idx_and_env, act_chunk), obs_out), rew_out), done_out),
                                mask_out,
                            ),
                            term_out,
                        ),
                        succ_out,
                    )| {
                        let (_idx, env) = env_idx_and_env;

                        // Build per-player action slice references
                        let mut per_player: Vec<&[f64]> = Vec::with_capacity(num_agents);
                        for p in 0..num_agents {
                            let s = p * ACTION_DIM;
                            per_player.push(&act_chunk[s..s + ACTION_DIM]);
                        }

                        env.step(&per_player);

                        // reward
                        for p in 0..num_agents {
                            rew_out[p] = env.rewards[p];
                        }
                        *done_out = env.done;
                        *term_out = env.done;
                        *succ_out = env.rewards.iter().any(|&r| r > 0.0);

                        // auto reset
                        if auto_reset && env.done {
                            env.reset();
                        }

                        // obs + masks share one per-step cache across all agents
                        let caches = env.compute_step_caches();
                        for p in 0..num_agents {
                            let base = p * OBS_DIM;
                            env.write_normalized_observation_with_caches(
                                p as i32,
                                &mut obs_out[base..base + OBS_DIM],
                                &caches,
                            );
                        }
                        for p in 0..num_agents {
                            let base = p * MAX_PLANETS;
                            env.write_action_mask_with_caches(
                                p as i32,
                                &mut mask_out[base..base + MAX_PLANETS],
                                &caches,
                            );
                        }
                    },
                );
        });

        let obs_arr = obs
            .into_pyarray(py)
            .reshape([num_envs, num_agents, OBS_DIM])
            .unwrap();
        let rew_arr = reward
            .into_pyarray(py)
            .reshape([num_envs, num_agents])
            .unwrap();
        let done_arr = done.into_pyarray(py);
        let mask_arr = mask
            .into_pyarray(py)
            .reshape([num_envs, num_agents, MAX_PLANETS])
            .unwrap();
        let term_arr = terminated.into_pyarray(py);
        let succ_arr = is_success.into_pyarray(py);

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("obs", obs_arr)?;
        dict.set_item("reward", rew_arr)?;
        dict.set_item("done", done_arr)?;
        dict.set_item("action_mask", mask_arr)?;
        dict.set_item("terminated", term_arr)?;
        dict.set_item("is_success", succ_arr)?;
        // bump next_seed for forward use
        self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
        Ok(dict.into())
    }

    /// Explicitly reset a subset of environments by index.
    pub fn reset_indices<'py>(
        &mut self,
        py: Python<'py>,
        indices: Vec<usize>,
    ) -> PyResult<pyo3::Bound<'py, PyArray3<f32>>> {
        py.allow_threads(|| {
            for i in &indices {
                if let Some(e) = self.envs.get_mut(*i) {
                    e.reset();
                }
            }
        });
        self.clear_initial_episode_pending();
        let mut obs = vec![0.0f32; self.num_envs * self.num_agents * OBS_DIM];
        self.fill_current_all_obs(py, &mut obs);
        Ok(obs
            .into_pyarray(py)
            .reshape([self.num_envs, self.num_agents, OBS_DIM])
            .unwrap())
    }

    // ----- Debug / test helpers -----

    /// Returns list of (id, owner, x, y, radius, ships, production, init_x, init_y, is_comet).
    pub fn debug_get_planets(&self, py: Python<'_>, idx: usize) -> PyResult<PyObject> {
        let env = self.get_env(idx)?;
        let list = PyList::empty(py);
        for p in &env.planets {
            let tup = PyTuple::new(
                py,
                &[
                    p.id.into_py(py),
                    p.owner.into_py(py),
                    p.x.into_py(py),
                    p.y.into_py(py),
                    p.radius.into_py(py),
                    p.ships.into_py(py),
                    p.production.into_py(py),
                    p.init_x.into_py(py),
                    p.init_y.into_py(py),
                    p.is_comet.into_py(py),
                ],
            )?;
            list.append(tup)?;
        }
        Ok(list.into())
    }

    /// Returns the frozen Kaggle-style initial planet snapshot:
    /// (id, owner, x, y, radius, ships, production).
    pub fn debug_get_initial_planets(&self, py: Python<'_>, idx: usize) -> PyResult<PyObject> {
        let env = self.get_env(idx)?;
        let list = PyList::empty(py);
        for p in &env.initial_planets {
            let tup = PyTuple::new(
                py,
                &[
                    p.0.into_py(py),
                    p.1.into_py(py),
                    p.2.into_py(py),
                    p.3.into_py(py),
                    p.4.into_py(py),
                    p.5.into_py(py),
                    p.6.into_py(py),
                ],
            )?;
            list.append(tup)?;
        }
        Ok(list.into())
    }

    /// Returns list of (id, owner, x, y, angle, from_planet_id, ships).
    pub fn debug_get_fleets(&self, py: Python<'_>, idx: usize) -> PyResult<PyObject> {
        let env = self.get_env(idx)?;
        let list = PyList::empty(py);
        for f in &env.fleets {
            let tup = PyTuple::new(
                py,
                &[
                    f.id.into_py(py),
                    f.owner.into_py(py),
                    f.x.into_py(py),
                    f.y.into_py(py),
                    f.angle.into_py(py),
                    f.from_planet_id.into_py(py),
                    f.ships.into_py(py),
                ],
            )?;
            list.append(tup)?;
        }
        Ok(list.into())
    }

    /// Returns list of (planet_ids, paths, path_index).
    pub fn debug_get_comets(&self, py: Python<'_>, idx: usize) -> PyResult<PyObject> {
        let env = self.get_env(idx)?;
        let list = PyList::empty(py);
        for g in &env.comets {
            let paths = PyList::empty(py);
            for p in &g.paths {
                let path = PyList::empty(py);
                for (x, y) in p {
                    path.append(PyTuple::new(py, &[x.into_py(py), y.into_py(py)])?)?;
                }
                paths.append(path)?;
            }
            let ids = PyList::new(py, g.planet_ids.iter().map(|i| i.into_py(py)))?;
            let tup = PyTuple::new(py, &[ids.into(), paths.into(), g.path_index.into_py(py)])?;
            list.append(tup)?;
        }
        Ok(list.into())
    }

    pub fn debug_step_count(&self, idx: usize) -> PyResult<usize> {
        Ok(self.get_env(idx)?.step_count)
    }

    pub fn debug_angular_velocity(&self, idx: usize) -> PyResult<f64> {
        Ok(self.get_env(idx)?.angular_velocity)
    }

    pub fn debug_done(&self, idx: usize) -> PyResult<bool> {
        Ok(self.get_env(idx)?.done)
    }

    pub fn debug_rewards(&self, idx: usize) -> PyResult<Vec<f32>> {
        Ok(self.get_env(idx)?.rewards.clone())
    }

    pub fn debug_reward_breakdown(&self, py: Python<'_>, idx: usize) -> PyResult<PyObject> {
        reward_breakdown_to_py(py, self.get_env(idx)?)
    }

    pub fn debug_next_fleet_id(&self, idx: usize) -> PyResult<usize> {
        Ok(self.get_env(idx)?.next_fleet_id)
    }

    pub fn debug_episode_seed(&self, idx: usize) -> PyResult<u64> {
        Ok(self.get_env(idx)?.episode_seed)
    }

    pub fn debug_observation(
        &self,
        py: Python<'_>,
        idx: usize,
        player_id: usize,
    ) -> PyResult<Py<PyArray1<f32>>> {
        let env = self.get_env(idx)?;
        if player_id >= env.num_agents {
            return Err(PyValueError::new_err("player_id out of range"));
        }
        let caches = env.compute_step_caches();
        let mut obs = vec![0.0f32; OBS_DIM];
        env.write_normalized_observation_with_caches(player_id as i32, &mut obs, &caches);
        Ok(obs.into_pyarray(py).to_owned().into())
    }

    /// Compile one dense NN action row `(MAX_PLANETS, 3)` to Kaggle-format moves.
    pub fn debug_compile_nn_action_row(
        &self,
        py: Python<'_>,
        idx: usize,
        player_id: usize,
        nn_row: PyReadonlyArray2<f32>,
    ) -> PyResult<PyObject> {
        let env = self.get_env(idx)?;
        if player_id >= env.num_agents {
            return Err(PyValueError::new_err("player_id out of range"));
        }
        let shape = nn_row.shape();
        if shape.len() != 2 || shape[0] != MAX_PLANETS || shape[1] != 3 {
            return Err(PyValueError::new_err(format!(
                "nn_row must be ({}, 3) float32, got {:?}",
                MAX_PLANETS, shape
            )));
        }
        let nn_row = match nn_row.as_slice() {
            Ok(s) => s,
            Err(_) => {
                return Err(PyValueError::new_err(
                    "nn_row must be a C-contiguous float32 array",
                ));
            }
        };

        let caches = env.compute_step_caches();
        let mut out_buf = [0.0f64; ACTION_DIM];
        env.compile_nn_action_row_with_caches(player_id as i32, nn_row, &mut out_buf, &caches);

        let moves = PyList::empty(py);
        for chunk in out_buf.chunks_exact(3) {
            if chunk[0] < 0.0 || chunk[2] <= 0.0 {
                continue;
            }
            moves.append(PyTuple::new(
                py,
                &[
                    (chunk[0] as usize).into_py(py),
                    chunk[1].into_py(py),
                    (chunk[2] as i64).into_py(py),
                ],
            )?)?;
        }
        Ok(moves.into())
    }

    /// Replace the full state of a single env. Each planet tuple:
    /// (id, owner, x, y, radius, ships, production, init_x, init_y, is_comet).
    /// Each fleet tuple: (id, owner, x, y, angle, from_planet_id, ships).
    /// Each comet tuple: (planet_ids_list, paths_list, path_index).
    #[allow(clippy::too_many_arguments)]
    pub fn debug_set_state(
        &mut self,
        idx: usize,
        planets: Vec<(usize, i32, f64, f64, f64, f64, f64, f64, f64, bool)>,
        fleets: Vec<(usize, i32, f64, f64, f64, usize, f64)>,
        comets: Vec<(Vec<usize>, Vec<Vec<(f64, f64)>>, i64)>,
        angular_velocity: f64,
        step_count: usize,
        next_fleet_id: usize,
        next_planet_id: usize,
    ) -> PyResult<()> {
        let env = self.get_env_mut(idx)?;
        env.planets = planets
            .into_iter()
            .map(|t| Planet {
                id: t.0,
                owner: t.1,
                x: t.2,
                y: t.3,
                radius: t.4,
                ships: t.5,
                production: t.6,
                init_x: t.7,
                init_y: t.8,
                is_comet: t.9,
                vx: 0.0,
                vy: 0.0,
            })
            .collect();
        env.fleets = fleets
            .into_iter()
            .map(|t| Fleet {
                id: t.0,
                owner: t.1,
                x: t.2,
                y: t.3,
                angle: t.4,
                from_planet_id: t.5,
                ships: t.6,
            })
            .collect();
        env.comets = comets
            .into_iter()
            .map(|(pids, paths, idx)| CometGroup {
                planet_ids: pids,
                paths,
                path_index: idx,
            })
            .collect();
        env.initial_planets = env
            .planets
            .iter()
            .map(|p| (p.id, p.owner, p.x, p.y, p.radius, p.ships, p.production))
            .collect();
        env.angular_velocity = angular_velocity;
        env.step_count = step_count;
        env.next_fleet_id = next_fleet_id;
        env.next_planet_id = next_planet_id;
        env.prod_per_planet_initial = if env.planets.is_empty() {
            0.0
        } else {
            env.planets.iter().map(|p| p.production).sum::<f64>() / env.planets.len() as f64
        };
        env.done = false;
        for r in env.rewards.iter_mut() {
            *r = 0.0;
        }
        self.clear_initial_episode_pending();
        Ok(())
    }

    // ================================================================
    //  Hot-path integrated API used by RustOrbitWarsVecEnv
    // ================================================================
    //
    //  `step_compile` takes dense NN-format actions for ALL players at once,
    //  internally compiles them to Rust-format, steps the batch in parallel,
    //  then writes normalized observations (one for the learner, one per
    //  opponent) and a scalar learner reward — all GIL-released. This
    //  collapses _normalize_view × 2 + _compile_actions × N + _extract_ships_prod
    //  from the Python hot loop into a single Rayon-parallel Rust call.

    /// Reset all envs and emit per-seat normalized obs.
    ///
    /// Returns a dict: `{ "obs": (num_envs, OBS_DIM) f32,
    ///                    "opp_obs": (num_envs, num_agents-1, OBS_DIM) f32 }`.
    /// `obs` is for `learner_idx`; `opp_obs` contains the other seats in order.
    pub fn reset_learner<'py>(
        &mut self,
        py: Python<'py>,
        learner_idx: usize,
    ) -> PyResult<PyObject> {
        if learner_idx >= self.num_agents {
            return Err(PyValueError::new_err("learner_idx out of range"));
        }
        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;

        self.maybe_reset_all(py);

        let mut obs = vec![0.0f32; num_envs * OBS_DIM];
        let mut opp_obs = vec![0.0f32; num_envs * num_opps * OBS_DIM];
        self.fill_current_reset_view_fixed(py, learner_idx, &mut obs, &mut opp_obs);

        let obs_arr = obs.into_pyarray(py).reshape([num_envs, OBS_DIM]).unwrap();
        let opp_arr = opp_obs
            .into_pyarray(py)
            .reshape([num_envs, num_opps, OBS_DIM])
            .unwrap();
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("obs", obs_arr)?;
        dict.set_item("opp_obs", opp_arr)?;
        Ok(dict.into())
    }

    /// Reset all envs and emit per-env learner-relative normalized obs.
    ///
    /// `learner_indices` must have shape `(num_envs,)`. Entry `i` selects the
    /// learner seat whose obs/reward contract should be used for env `i`.
    pub fn reset_learners<'py>(
        &mut self,
        py: Python<'py>,
        learner_indices: PyReadonlyArray1<i64>,
    ) -> PyResult<PyObject> {
        let learner_slice = match learner_indices.as_slice() {
            Ok(s) => s,
            Err(_) => {
                return Err(PyValueError::new_err(
                    "learner_indices must be a C-contiguous int64 array",
                ));
            }
        };
        if learner_slice.len() != self.num_envs {
            return Err(PyValueError::new_err(format!(
                "learner_indices must have length {}, got {}",
                self.num_envs,
                learner_slice.len()
            )));
        }
        if learner_slice
            .iter()
            .any(|&idx| idx < 0 || (idx as usize) >= self.num_agents)
        {
            return Err(PyValueError::new_err("learner_idx out of range"));
        }

        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;

        self.maybe_reset_all(py);

        let mut obs = vec![0.0f32; num_envs * OBS_DIM];
        let mut opp_obs = vec![0.0f32; num_envs * num_opps * OBS_DIM];
        self.fill_current_reset_view_seated(py, learner_slice, &mut obs, &mut opp_obs);

        let obs_arr = obs.into_pyarray(py).reshape([num_envs, OBS_DIM]).unwrap();
        let opp_arr = opp_obs
            .into_pyarray(py)
            .reshape([num_envs, num_opps, OBS_DIM])
            .unwrap();
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("obs", obs_arr)?;
        dict.set_item("opp_obs", opp_arr)?;
        Ok(dict.into())
    }

    /// Integrated one-shot step used by RustOrbitWarsVecEnv.
    ///
    /// nn_actions: (num_envs, num_agents, MAX_PLANETS, 3) float32, C-contiguous.
    /// learner_idx: seat to compute reward for and whose obs is returned as "obs".
    ///
    /// Returns a dict with:
    ///   - "obs": (num_envs, OBS_DIM) f32, normalized for learner
    ///   - "opp_obs": (num_envs, num_agents-1, OBS_DIM) f32, normalized per opponent seat
    ///   - "reward": (num_envs,) f32, `(Δmy_ships - max Δenemy_ships)*0.01 +
    ///               (Δmy_prod - max Δenemy_prod)*0.02`
    ///   - "done": (num_envs,) bool
    pub fn step_compile<'py>(
        &mut self,
        py: Python<'py>,
        nn_actions: PyReadonlyArray4<f32>,
        learner_idx: usize,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let auto_reset = self.auto_reset;
        let shaping_scale = self.shaping_scale;
        let _anti_drizzle_lambda = self.anti_drizzle_lambda;
        let num_opps = num_agents - 1;

        if learner_idx >= num_agents {
            return Err(PyValueError::new_err("learner_idx out of range"));
        }
        let shape = nn_actions.shape();
        if shape.len() != 4
            || shape[0] != num_envs
            || shape[1] != num_agents
            || shape[2] != MAX_PLANETS
            || shape[3] != 3
        {
            return Err(PyValueError::new_err(format!(
                "nn_actions must be ({}, {}, {}, 3) float32, got {:?}",
                num_envs, num_agents, MAX_PLANETS, shape
            )));
        }
        let nn_slice = match nn_actions.as_slice() {
            Ok(s) => s,
            Err(_) => {
                return Err(PyValueError::new_err(
                    "nn_actions must be C-contiguous float32 array",
                ));
            }
        };

        let mut obs_out = vec![0.0f32; num_envs * OBS_DIM];
        let mut opp_obs_out = vec![0.0f32; num_envs * num_opps * OBS_DIM];
        let mut reward_out = vec![0.0f32; num_envs];
        let mut done_out = vec![false; num_envs];
        let mut terminated_out = vec![false; num_envs];
        let mut is_success_out = vec![false; num_envs];
        let mut src_mask_out = vec![0.0f32; num_envs * MAX_PLANETS];
        let mut tgt_mask_out = vec![0.0f32; num_envs * TARGET_INDEX_DIM];

        let per_env_nn = num_agents * MAX_PLANETS * 3;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(nn_slice.par_chunks(per_env_nn))
                .zip(obs_out.par_chunks_mut(OBS_DIM))
                .zip(opp_obs_out.par_chunks_mut(num_opps * OBS_DIM))
                .zip(reward_out.par_iter_mut())
                .zip(done_out.par_iter_mut())
                .zip(terminated_out.par_iter_mut())
                .zip(is_success_out.par_iter_mut())
                .zip(src_mask_out.par_chunks_mut(MAX_PLANETS))
                .zip(tgt_mask_out.par_chunks_mut(TARGET_INDEX_DIM))
                .for_each(
                    |(
                        (
                            (
                                (
                                    (
                                        ((((env, nn_chunk), obs_slot), opp_slot), rew_slot),
                                        done_slot,
                                    ),
                                    term_slot,
                                ),
                                succ_slot,
                            ),
                            src_mask_slot,
                        ),
                        tgt_mask_slot,
                    )| {
                        // --- 1. Compile per-player dense actions; track invalid count for the LEARNER ---
                        // Build the pre-step partition cache once for action compilation.
                        let pre_caches = env.compute_step_caches();
                        let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                        let mut learner_invalid: u32 = 0;
                        for p in 0..num_agents {
                            let base = p * MAX_PLANETS * 3;
                            let inv = env.compile_nn_action_row_with_caches(
                                p as i32,
                                &nn_chunk[base..base + MAX_PLANETS * 3],
                                &mut action_bufs[p],
                                &pre_caches,
                            );
                            if p == learner_idx {
                                learner_invalid = inv;
                            }
                        }
                        let mut action_refs: [&[f64]; 4] = [&[]; 4];
                        for p in 0..num_agents {
                            action_refs[p] = &action_bufs[p][..];
                        }
                        drop(pre_caches);

                        // --- 2. Snapshot phi_prev for the learner BEFORE stepping ---
                        // (env.phi_prev was set at end of previous step / reset.)
                        let phi_prev = env.phi_prev[learner_idx];

                        // --- 3. Step the env ---
                        env.step(&action_refs[..num_agents]);

                        // --- 4. Build POST-step caches once for Φ + reward maths ---
                        // (caches MUST be rebuilt after the auto-reset block
                        // below if a reset happens — see step 7's rebuild.)
                        let post_caches = env.compute_step_caches();

                        // Compute Φ at the new state and update phi_prev for ALL agents.
                        let mut phi_next_arr = [0.0_f64; 4];
                        for p in 0..num_agents {
                            phi_next_arr[p] = env.potential_with_caches(p as i32, &post_caches);
                        }
                        let phi_next = phi_next_arr[learner_idx];

                        // --- 5. Reward = terminal + 0.20*(γΦ' − Φ) − 0.01*invalid, clipped ---
                        let terminal = if env.done {
                            env.rewards[learner_idx]
                        } else {
                            0.0
                        };
                        let dense = shaping_scale
                            * ((SHAPING_GAMMA as f32) * (phi_next as f32) - (phi_prev as f32));
                        let invalid = if learner_invalid > 0 {
                            INVALID_PENALTY
                        } else {
                            0.0
                        };
                        *rew_slot = (terminal + dense - invalid).clamp(-REWARD_CLIP, REWARD_CLIP);

                        if env.done {
                            *term_slot = true;
                            *succ_slot = env.unique_score_winner() == Some(learner_idx);
                        } else {
                            *term_slot = false;
                            *succ_slot = false;
                        }

                        // --- 6. Done + auto-reset (reset re-initializes phi_prev internally) ---
                        *done_slot = env.done;
                        if auto_reset && env.done {
                            env.reset();
                        } else {
                            // Persist the post-step potentials for next call.
                            for p in 0..num_agents {
                                env.phi_prev[p] = phi_next_arr[p];
                            }
                        }

                        // --- 7. Write normalized obs (learner + each opponent) ---
                        // Build caches NOW — must be after any auto-reset
                        // above, or planet indices in the cache would point
                        // into a stale `self.planets` and panic on access.
                        if auto_reset && *done_slot {
                            let caches = env.compute_step_caches();
                            env.write_normalized_observation_with_caches(
                                learner_idx as i32,
                                obs_slot,
                                &caches,
                            );
                            let mut opi = 0usize;
                            for p in 0..num_agents {
                                if p == learner_idx {
                                    continue;
                                }
                                let base = opi * OBS_DIM;
                                env.write_normalized_observation_with_caches(
                                    p as i32,
                                    &mut opp_slot[base..base + OBS_DIM],
                                    &caches,
                                );
                                opi += 1;
                            }
                            env.write_action_mask_with_caches(
                                learner_idx as i32,
                                src_mask_slot,
                                &caches,
                            );
                            env.write_target_mask_with_caches(
                                learner_idx as i32,
                                tgt_mask_slot,
                                &caches,
                            );
                        } else {
                            env.write_normalized_observation_with_caches(
                                learner_idx as i32,
                                obs_slot,
                                &post_caches,
                            );
                            let mut opi = 0usize;
                            for p in 0..num_agents {
                                if p == learner_idx {
                                    continue;
                                }
                                let base = opi * OBS_DIM;
                                env.write_normalized_observation_with_caches(
                                    p as i32,
                                    &mut opp_slot[base..base + OBS_DIM],
                                    &post_caches,
                                );
                                opi += 1;
                            }
                            env.write_action_mask_with_caches(
                                learner_idx as i32,
                                src_mask_slot,
                                &post_caches,
                            );
                            env.write_target_mask_with_caches(
                                learner_idx as i32,
                                tgt_mask_slot,
                                &post_caches,
                            );
                        }
                    },
                );
        });

        let obs_arr = obs_out
            .into_pyarray(py)
            .reshape([num_envs, OBS_DIM])
            .unwrap();
        let opp_arr = opp_obs_out
            .into_pyarray(py)
            .reshape([num_envs, num_opps, OBS_DIM])
            .unwrap();
        let rew_arr = reward_out.into_pyarray(py);
        let done_arr = done_out.into_pyarray(py);
        let term_arr = terminated_out.into_pyarray(py);
        let succ_arr = is_success_out.into_pyarray(py);
        let src_mask_arr = src_mask_out
            .into_pyarray(py)
            .reshape([num_envs, MAX_PLANETS])
            .unwrap();
        let tgt_mask_arr = tgt_mask_out
            .into_pyarray(py)
            .reshape([num_envs, TARGET_INDEX_DIM])
            .unwrap();

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("obs", obs_arr)?;
        dict.set_item("opp_obs", opp_arr)?;
        dict.set_item("reward", rew_arr)?;
        dict.set_item("done", done_arr)?;
        dict.set_item("terminated", term_arr)?;
        dict.set_item("is_success", succ_arr)?;
        dict.set_item("source_mask", src_mask_arr)?;
        dict.set_item("target_mask", tgt_mask_arr)?;
        self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
        Ok(dict.into())
    }

    /// Training-oriented step path used by the Python VecEnv bridge.
    ///
    /// This skips source/target mask materialization entirely and can also
    /// skip opponent observation materialization when the caller does not need
    /// it for a Python-side opponent policy.
    #[pyo3(signature = (nn_actions, learner_idx, include_opp_obs=false))]
    pub fn step_compile_train<'py>(
        &mut self,
        py: Python<'py>,
        nn_actions: PyReadonlyArray4<f32>,
        learner_idx: usize,
        include_opp_obs: bool,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let auto_reset = self.auto_reset;
        let shaping_scale = self.shaping_scale;
        let _anti_drizzle_lambda = self.anti_drizzle_lambda;
        let num_opps = num_agents - 1;

        if learner_idx >= num_agents {
            return Err(PyValueError::new_err("learner_idx out of range"));
        }
        let shape = nn_actions.shape();
        if shape.len() != 4
            || shape[0] != num_envs
            || shape[1] != num_agents
            || shape[2] != MAX_PLANETS
            || shape[3] != 3
        {
            return Err(PyValueError::new_err(format!(
                "nn_actions must be ({}, {}, {}, 3) float32, got {:?}",
                num_envs, num_agents, MAX_PLANETS, shape
            )));
        }
        let nn_slice = match nn_actions.as_slice() {
            Ok(s) => s,
            Err(_) => {
                return Err(PyValueError::new_err(
                    "nn_actions must be C-contiguous float32 array",
                ));
            }
        };

        let mut obs_out = vec![0.0f32; num_envs * OBS_DIM];
        let mut reward_out = vec![0.0f32; num_envs];
        let mut done_out = vec![false; num_envs];
        let mut terminated_out = vec![false; num_envs];
        let mut is_success_out = vec![false; num_envs];
        let per_env_nn = num_agents * MAX_PLANETS * 3;

        if include_opp_obs {
            let mut opp_obs_out = vec![0.0f32; num_envs * num_opps * OBS_DIM];
            py.allow_threads(|| {
                self.envs
                    .par_iter_mut()
                    .zip(nn_slice.par_chunks(per_env_nn))
                    .zip(obs_out.par_chunks_mut(OBS_DIM))
                    .zip(opp_obs_out.par_chunks_mut(num_opps * OBS_DIM))
                    .zip(reward_out.par_iter_mut())
                    .zip(done_out.par_iter_mut())
                    .zip(terminated_out.par_iter_mut())
                    .zip(is_success_out.par_iter_mut())
                    .for_each(
                        |(
                            (
                                (((((env, nn_chunk), obs_slot), opp_slot), rew_slot), done_slot),
                                term_slot,
                            ),
                            succ_slot,
                        )| {
                            let pre_caches = env.compute_step_caches();
                            let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                            let mut learner_invalid: u32 = 0;
                            for p in 0..num_agents {
                                let base = p * MAX_PLANETS * 3;
                                let inv = env.compile_nn_action_row_with_caches(
                                    p as i32,
                                    &nn_chunk[base..base + MAX_PLANETS * 3],
                                    &mut action_bufs[p],
                                    &pre_caches,
                                );
                                if p == learner_idx {
                                    learner_invalid = inv;
                                }
                            }
                            let mut action_refs: [&[f64]; 4] = [&[]; 4];
                            for p in 0..num_agents {
                                action_refs[p] = &action_bufs[p][..];
                            }

                            let phi_prev = env.phi_prev[learner_idx];
                            env.step(&action_refs[..num_agents]);
                            let post_caches = env.compute_step_caches();

                            let mut phi_next_arr = [0.0_f64; 4];
                            for p in 0..num_agents {
                                phi_next_arr[p] = env.potential_with_caches(p as i32, &post_caches);
                            }
                            let phi_next = phi_next_arr[learner_idx];
                            let terminal = if env.done {
                                env.rewards[learner_idx]
                            } else {
                                0.0
                            };
                            let dense = shaping_scale
                                * ((SHAPING_GAMMA as f32) * (phi_next as f32) - (phi_prev as f32));
                            let invalid = if learner_invalid > 0 {
                                INVALID_PENALTY
                            } else {
                                0.0
                            };
                            *rew_slot =
                                (terminal + dense - invalid).clamp(-REWARD_CLIP, REWARD_CLIP);
                            *done_slot = env.done;
                            *term_slot = env.done;
                            *succ_slot = env.done && env.unique_score_winner() == Some(learner_idx);

                            if auto_reset && env.done {
                                env.reset();
                                let caches = env.compute_step_caches();
                                env.write_normalized_observation_with_caches(
                                    learner_idx as i32,
                                    obs_slot,
                                    &caches,
                                );
                                let mut opi = 0usize;
                                for p in 0..num_agents {
                                    if p == learner_idx {
                                        continue;
                                    }
                                    let base = opi * OBS_DIM;
                                    env.write_normalized_observation_with_caches(
                                        p as i32,
                                        &mut opp_slot[base..base + OBS_DIM],
                                        &caches,
                                    );
                                    opi += 1;
                                }
                            } else {
                                for p in 0..num_agents {
                                    env.phi_prev[p] = phi_next_arr[p];
                                }
                                env.write_normalized_observation_with_caches(
                                    learner_idx as i32,
                                    obs_slot,
                                    &post_caches,
                                );
                                let mut opi = 0usize;
                                for p in 0..num_agents {
                                    if p == learner_idx {
                                        continue;
                                    }
                                    let base = opi * OBS_DIM;
                                    env.write_normalized_observation_with_caches(
                                        p as i32,
                                        &mut opp_slot[base..base + OBS_DIM],
                                        &post_caches,
                                    );
                                    opi += 1;
                                }
                            }
                        },
                    );
            });

            let obs_arr = obs_out
                .into_pyarray(py)
                .reshape([num_envs, OBS_DIM])
                .unwrap();
            let opp_arr = opp_obs_out
                .into_pyarray(py)
                .reshape([num_envs, num_opps, OBS_DIM])
                .unwrap();
            let rew_arr = reward_out.into_pyarray(py);
            let done_arr = done_out.into_pyarray(py);
            let term_arr = terminated_out.into_pyarray(py);
            let succ_arr = is_success_out.into_pyarray(py);
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("obs", obs_arr)?;
            dict.set_item("opp_obs", opp_arr)?;
            dict.set_item("reward", rew_arr)?;
            dict.set_item("done", done_arr)?;
            dict.set_item("terminated", term_arr)?;
            dict.set_item("is_success", succ_arr)?;
            self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
            Ok(dict.into())
        } else {
            py.allow_threads(|| {
                self.envs
                    .par_iter_mut()
                    .zip(nn_slice.par_chunks(per_env_nn))
                    .zip(obs_out.par_chunks_mut(OBS_DIM))
                    .zip(reward_out.par_iter_mut())
                    .zip(done_out.par_iter_mut())
                    .zip(terminated_out.par_iter_mut())
                    .zip(is_success_out.par_iter_mut())
                    .for_each(
                        |(
                            (((((env, nn_chunk), obs_slot), rew_slot), done_slot), term_slot),
                            succ_slot,
                        )| {
                            let pre_caches = env.compute_step_caches();
                            let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                            let mut learner_invalid: u32 = 0;
                            for p in 0..num_agents {
                                let base = p * MAX_PLANETS * 3;
                                let inv = env.compile_nn_action_row_with_caches(
                                    p as i32,
                                    &nn_chunk[base..base + MAX_PLANETS * 3],
                                    &mut action_bufs[p],
                                    &pre_caches,
                                );
                                if p == learner_idx {
                                    learner_invalid = inv;
                                }
                            }
                            let mut action_refs: [&[f64]; 4] = [&[]; 4];
                            for p in 0..num_agents {
                                action_refs[p] = &action_bufs[p][..];
                            }

                            let phi_prev = env.phi_prev[learner_idx];
                            env.step(&action_refs[..num_agents]);
                            let post_caches = env.compute_step_caches();

                            let mut phi_next_arr = [0.0_f64; 4];
                            for p in 0..num_agents {
                                phi_next_arr[p] = env.potential_with_caches(p as i32, &post_caches);
                            }
                            let phi_next = phi_next_arr[learner_idx];
                            let terminal = if env.done {
                                env.rewards[learner_idx]
                            } else {
                                0.0
                            };
                            let dense = shaping_scale
                                * ((SHAPING_GAMMA as f32) * (phi_next as f32) - (phi_prev as f32));
                            let invalid = if learner_invalid > 0 {
                                INVALID_PENALTY
                            } else {
                                0.0
                            };
                            *rew_slot =
                                (terminal + dense - invalid).clamp(-REWARD_CLIP, REWARD_CLIP);
                            *done_slot = env.done;
                            *term_slot = env.done;
                            *succ_slot = env.done && env.unique_score_winner() == Some(learner_idx);

                            if auto_reset && env.done {
                                env.reset();
                                let caches = env.compute_step_caches();
                                env.write_normalized_observation_with_caches(
                                    learner_idx as i32,
                                    obs_slot,
                                    &caches,
                                );
                            } else {
                                for p in 0..num_agents {
                                    env.phi_prev[p] = phi_next_arr[p];
                                }
                                env.write_normalized_observation_with_caches(
                                    learner_idx as i32,
                                    obs_slot,
                                    &post_caches,
                                );
                            }
                        },
                    );
            });

            let obs_arr = obs_out
                .into_pyarray(py)
                .reshape([num_envs, OBS_DIM])
                .unwrap();
            let rew_arr = reward_out.into_pyarray(py);
            let done_arr = done_out.into_pyarray(py);
            let term_arr = terminated_out.into_pyarray(py);
            let succ_arr = is_success_out.into_pyarray(py);
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("obs", obs_arr)?;
            dict.set_item("reward", rew_arr)?;
            dict.set_item("done", done_arr)?;
            dict.set_item("terminated", term_arr)?;
            dict.set_item("is_success", succ_arr)?;
            self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
            Ok(dict.into())
        }
    }

    #[pyo3(signature = (nn_actions, learner_indices, reset_learner_indices, include_opp_obs=false))]
    pub fn step_compile_train_seated<'py>(
        &mut self,
        py: Python<'py>,
        nn_actions: PyReadonlyArray4<f32>,
        learner_indices: PyReadonlyArray1<i64>,
        reset_learner_indices: PyReadonlyArray1<i64>,
        include_opp_obs: bool,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        let learner_slice = match learner_indices.as_slice() {
            Ok(s) => s,
            Err(_) => {
                return Err(PyValueError::new_err(
                    "learner_indices must be a C-contiguous int64 array",
                ));
            }
        };
        let reset_slice = match reset_learner_indices.as_slice() {
            Ok(s) => s,
            Err(_) => {
                return Err(PyValueError::new_err(
                    "reset_learner_indices must be a C-contiguous int64 array",
                ));
            }
        };

        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let auto_reset = self.auto_reset;
        let shaping_scale = self.shaping_scale;
        let _anti_drizzle_lambda = self.anti_drizzle_lambda;
        let num_opps = num_agents - 1;

        if learner_slice.len() != num_envs {
            return Err(PyValueError::new_err(format!(
                "learner_indices must have length {}, got {}",
                num_envs,
                learner_slice.len()
            )));
        }
        if reset_slice.len() != num_envs {
            return Err(PyValueError::new_err(format!(
                "reset_learner_indices must have length {}, got {}",
                num_envs,
                reset_slice.len()
            )));
        }
        if learner_slice
            .iter()
            .any(|&idx| idx < 0 || (idx as usize) >= num_agents)
        {
            return Err(PyValueError::new_err("learner_idx out of range"));
        }
        if reset_slice
            .iter()
            .any(|&idx| idx < 0 || (idx as usize) >= num_agents)
        {
            return Err(PyValueError::new_err("reset learner_idx out of range"));
        }

        let shape = nn_actions.shape();
        if shape.len() != 4
            || shape[0] != num_envs
            || shape[1] != num_agents
            || shape[2] != MAX_PLANETS
            || shape[3] != 3
        {
            return Err(PyValueError::new_err(format!(
                "nn_actions must be ({}, {}, {}, 3) float32, got {:?}",
                num_envs, num_agents, MAX_PLANETS, shape
            )));
        }
        let nn_slice = match nn_actions.as_slice() {
            Ok(s) => s,
            Err(_) => {
                return Err(PyValueError::new_err(
                    "nn_actions must be C-contiguous float32 array",
                ));
            }
        };

        let mut obs_out = vec![0.0f32; num_envs * OBS_DIM];
        let mut reward_out = vec![0.0f32; num_envs];
        let mut done_out = vec![false; num_envs];
        let mut terminated_out = vec![false; num_envs];
        let mut is_success_out = vec![false; num_envs];
        // Per-step learner metrics, packed [invalid, no_op, launches, captures, losses].
        let mut metrics_out = vec![0u32; num_envs * 5];
        let per_env_nn = num_agents * MAX_PLANETS * 3;

        if include_opp_obs {
            let mut opp_obs_out = vec![0.0f32; num_envs * num_opps * OBS_DIM];
            py.allow_threads(|| {
                self.envs
                    .par_iter_mut()
                    .enumerate()
                    .zip(nn_slice.par_chunks(per_env_nn))
                    .zip(obs_out.par_chunks_mut(OBS_DIM))
                    .zip(opp_obs_out.par_chunks_mut(num_opps * OBS_DIM))
                    .zip(reward_out.par_iter_mut())
                    .zip(done_out.par_iter_mut())
                    .zip(terminated_out.par_iter_mut())
                    .zip(is_success_out.par_iter_mut())
                    .zip(metrics_out.par_chunks_mut(5))
                    .for_each(
                        |(
                            (
                                (
                                    (
                                        ((((env_i, nn_chunk), obs_slot), opp_slot), rew_slot),
                                        done_slot,
                                    ),
                                    term_slot,
                                ),
                                succ_slot,
                            ),
                            metrics_slot,
                        )| {
                            let (env_idx, env) = env_i;
                            let learner_idx = learner_slice[env_idx] as usize;
                            let reset_learner_idx = reset_slice[env_idx] as usize;
                            let pre_caches = env.compute_step_caches();
                            let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                            let mut learner_invalid: u32 = 0;
                            for p in 0..num_agents {
                                let base = p * MAX_PLANETS * 3;
                                let inv = env.compile_nn_action_row_with_caches(
                                    p as i32,
                                    &nn_chunk[base..base + MAX_PLANETS * 3],
                                    &mut action_bufs[p],
                                    &pre_caches,
                                );
                                if p == learner_idx {
                                    learner_invalid = inv;
                                }
                            }
                            let mut action_refs: [&[f64]; 4] = [&[]; 4];
                            for p in 0..num_agents {
                                action_refs[p] = &action_bufs[p][..];
                            }

                            // Count learner launches from raw nn_chunk row.
                            let mut learner_launches: u32 = 0;
                            let lbase = learner_idx * MAX_PLANETS * 3;
                            for src_slot in 0..MAX_PLANETS {
                                if nn_chunk[lbase + src_slot * 3] >= 0.5 {
                                    learner_launches += 1;
                                }
                            }
                            let learner_no_op: u32 = if learner_launches == 0 { 1 } else { 0 };

                            // Snapshot pre-step planet ownership for capture/loss tally.
                            let mut pre_owners: Vec<(usize, i32)> =
                                env.planets.iter().map(|p| (p.id, p.owner)).collect();

                            let phi_prev = env.phi_prev[learner_idx];
                            env.step(&action_refs[..num_agents]);
                            let post_caches = env.compute_step_caches();

                            // Tally captures/losses for the learner.
                            let learner_id_i = learner_idx as i32;
                            let mut captures: u32 = 0;
                            let mut losses: u32 = 0;
                            for (id, prev_owner) in pre_owners.drain(..) {
                                let post_owner =
                                    env.planets.iter().find(|p| p.id == id).map(|p| p.owner);
                                match post_owner {
                                    Some(po) if po != prev_owner => {
                                        if po == learner_id_i {
                                            captures += 1;
                                        }
                                        if prev_owner == learner_id_i {
                                            losses += 1;
                                        }
                                    }
                                    None => {
                                        if prev_owner == learner_id_i {
                                            losses += 1;
                                        }
                                    }
                                    _ => {}
                                }
                            }

                            metrics_slot[0] = learner_invalid;
                            metrics_slot[1] = learner_no_op;
                            metrics_slot[2] = learner_launches;
                            metrics_slot[3] = captures;
                            metrics_slot[4] = losses;

                            let mut phi_next_arr = [0.0_f64; 4];
                            for p in 0..num_agents {
                                phi_next_arr[p] = env.potential_with_caches(p as i32, &post_caches);
                            }
                            let phi_next = phi_next_arr[learner_idx];
                            let terminal = if env.done {
                                env.rewards[learner_idx]
                            } else {
                                0.0
                            };
                            let dense = shaping_scale
                                * ((SHAPING_GAMMA as f32) * (phi_next as f32) - (phi_prev as f32));
                            let invalid = if learner_invalid > 0 {
                                INVALID_PENALTY
                            } else {
                                0.0
                            };
                            *rew_slot =
                                (terminal + dense - invalid).clamp(-REWARD_CLIP, REWARD_CLIP);
                            *done_slot = env.done;
                            *term_slot = env.done;
                            *succ_slot = env.done && env.unique_score_winner() == Some(learner_idx);

                            if auto_reset && env.done {
                                env.reset();
                                let caches = env.compute_step_caches();
                                env.write_normalized_observation_with_caches(
                                    reset_learner_idx as i32,
                                    obs_slot,
                                    &caches,
                                );
                                let mut opi = 0usize;
                                for p in 0..num_agents {
                                    if p == reset_learner_idx {
                                        continue;
                                    }
                                    let base = opi * OBS_DIM;
                                    env.write_normalized_observation_with_caches(
                                        p as i32,
                                        &mut opp_slot[base..base + OBS_DIM],
                                        &caches,
                                    );
                                    opi += 1;
                                }
                            } else {
                                for p in 0..num_agents {
                                    env.phi_prev[p] = phi_next_arr[p];
                                }
                                env.write_normalized_observation_with_caches(
                                    learner_idx as i32,
                                    obs_slot,
                                    &post_caches,
                                );
                                let mut opi = 0usize;
                                for p in 0..num_agents {
                                    if p == learner_idx {
                                        continue;
                                    }
                                    let base = opi * OBS_DIM;
                                    env.write_normalized_observation_with_caches(
                                        p as i32,
                                        &mut opp_slot[base..base + OBS_DIM],
                                        &post_caches,
                                    );
                                    opi += 1;
                                }
                            }
                        },
                    );
            });

            let obs_arr = obs_out
                .into_pyarray(py)
                .reshape([num_envs, OBS_DIM])
                .unwrap();
            let opp_arr = opp_obs_out
                .into_pyarray(py)
                .reshape([num_envs, num_opps, OBS_DIM])
                .unwrap();
            let rew_arr = reward_out.into_pyarray(py);
            let done_arr = done_out.into_pyarray(py);
            let term_arr = terminated_out.into_pyarray(py);
            let succ_arr = is_success_out.into_pyarray(py);
            let metrics_arr = metrics_out.into_pyarray(py).reshape([num_envs, 5]).unwrap();
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("obs", obs_arr)?;
            dict.set_item("opp_obs", opp_arr)?;
            dict.set_item("reward", rew_arr)?;
            dict.set_item("done", done_arr)?;
            dict.set_item("terminated", term_arr)?;
            dict.set_item("is_success", succ_arr)?;
            dict.set_item("learner_metrics", metrics_arr)?;
            self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
            Ok(dict.into())
        } else {
            py.allow_threads(|| {
                self.envs
                    .par_iter_mut()
                    .enumerate()
                    .zip(nn_slice.par_chunks(per_env_nn))
                    .zip(obs_out.par_chunks_mut(OBS_DIM))
                    .zip(reward_out.par_iter_mut())
                    .zip(done_out.par_iter_mut())
                    .zip(terminated_out.par_iter_mut())
                    .zip(is_success_out.par_iter_mut())
                    .zip(metrics_out.par_chunks_mut(5))
                    .for_each(
                        |(
                            (
                                (((((env_i, nn_chunk), obs_slot), rew_slot), done_slot), term_slot),
                                succ_slot,
                            ),
                            metrics_slot,
                        )| {
                            let (env_idx, env) = env_i;
                            let learner_idx = learner_slice[env_idx] as usize;
                            let reset_learner_idx = reset_slice[env_idx] as usize;
                            let pre_caches = env.compute_step_caches();
                            let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                            let mut learner_invalid: u32 = 0;
                            for p in 0..num_agents {
                                let base = p * MAX_PLANETS * 3;
                                let inv = env.compile_nn_action_row_with_caches(
                                    p as i32,
                                    &nn_chunk[base..base + MAX_PLANETS * 3],
                                    &mut action_bufs[p],
                                    &pre_caches,
                                );
                                if p == learner_idx {
                                    learner_invalid = inv;
                                }
                            }
                            let mut action_refs: [&[f64]; 4] = [&[]; 4];
                            for p in 0..num_agents {
                                action_refs[p] = &action_bufs[p][..];
                            }

                            let mut learner_launches: u32 = 0;
                            let lbase = learner_idx * MAX_PLANETS * 3;
                            for src_slot in 0..MAX_PLANETS {
                                if nn_chunk[lbase + src_slot * 3] >= 0.5 {
                                    learner_launches += 1;
                                }
                            }
                            let learner_no_op: u32 = if learner_launches == 0 { 1 } else { 0 };

                            let mut pre_owners: Vec<(usize, i32)> =
                                env.planets.iter().map(|p| (p.id, p.owner)).collect();

                            let phi_prev = env.phi_prev[learner_idx];
                            env.step(&action_refs[..num_agents]);
                            let post_caches = env.compute_step_caches();

                            let learner_id_i = learner_idx as i32;
                            let mut captures: u32 = 0;
                            let mut losses: u32 = 0;
                            for (id, prev_owner) in pre_owners.drain(..) {
                                let post_owner =
                                    env.planets.iter().find(|p| p.id == id).map(|p| p.owner);
                                match post_owner {
                                    Some(po) if po != prev_owner => {
                                        if po == learner_id_i {
                                            captures += 1;
                                        }
                                        if prev_owner == learner_id_i {
                                            losses += 1;
                                        }
                                    }
                                    None => {
                                        if prev_owner == learner_id_i {
                                            losses += 1;
                                        }
                                    }
                                    _ => {}
                                }
                            }

                            metrics_slot[0] = learner_invalid;
                            metrics_slot[1] = learner_no_op;
                            metrics_slot[2] = learner_launches;
                            metrics_slot[3] = captures;
                            metrics_slot[4] = losses;

                            let mut phi_next_arr = [0.0_f64; 4];
                            for p in 0..num_agents {
                                phi_next_arr[p] = env.potential_with_caches(p as i32, &post_caches);
                            }
                            let phi_next = phi_next_arr[learner_idx];
                            let terminal = if env.done {
                                env.rewards[learner_idx]
                            } else {
                                0.0
                            };
                            let dense = shaping_scale
                                * ((SHAPING_GAMMA as f32) * (phi_next as f32) - (phi_prev as f32));
                            let invalid = if learner_invalid > 0 {
                                INVALID_PENALTY
                            } else {
                                0.0
                            };
                            *rew_slot =
                                (terminal + dense - invalid).clamp(-REWARD_CLIP, REWARD_CLIP);
                            *done_slot = env.done;
                            *term_slot = env.done;
                            *succ_slot = env.done && env.unique_score_winner() == Some(learner_idx);

                            if auto_reset && env.done {
                                env.reset();
                                let caches = env.compute_step_caches();
                                env.write_normalized_observation_with_caches(
                                    reset_learner_idx as i32,
                                    obs_slot,
                                    &caches,
                                );
                            } else {
                                for p in 0..num_agents {
                                    env.phi_prev[p] = phi_next_arr[p];
                                }
                                env.write_normalized_observation_with_caches(
                                    learner_idx as i32,
                                    obs_slot,
                                    &post_caches,
                                );
                            }
                        },
                    );
            });

            let obs_arr = obs_out
                .into_pyarray(py)
                .reshape([num_envs, OBS_DIM])
                .unwrap();
            let rew_arr = reward_out.into_pyarray(py);
            let done_arr = done_out.into_pyarray(py);
            let term_arr = terminated_out.into_pyarray(py);
            let succ_arr = is_success_out.into_pyarray(py);
            let metrics_arr = metrics_out.into_pyarray(py).reshape([num_envs, 5]).unwrap();
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("obs", obs_arr)?;
            dict.set_item("reward", rew_arr)?;
            dict.set_item("done", done_arr)?;
            dict.set_item("terminated", term_arr)?;
            dict.set_item("is_success", succ_arr)?;
            dict.set_item("learner_metrics", metrics_arr)?;
            self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
            Ok(dict.into())
        }
    }

    /// Sample uniformly-random legal opponent actions for every non-learner
    /// seat in every env, in parallel. Returns shape
    /// `(num_envs, num_agents - 1, MAX_PLANETS, 3) f32` ready to slot
    /// straight into the `step_compile` action buffer.
    ///
    /// Equivalent to the Python `random_opponent(opp_obs)` but does no
    /// numpy work and uses each env's per-instance `opp_rng`. This collapses
    /// the dominant Python-side hotspot in `bench_wrapper.py vecenv`
    /// (`_sample_masked_indices` was ~40% of total time).
    pub fn sample_random_opponent_actions<'py>(
        &mut self,
        py: Python<'py>,
        learner_idx: usize,
    ) -> PyResult<pyo3::Bound<'py, numpy::PyArray4<f32>>> {
        if learner_idx >= self.num_agents {
            return Err(PyValueError::new_err("learner_idx out of range"));
        }
        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;
        let row_len = MAX_PLANETS * 3;

        let mut out = vec![0.0f32; num_envs * num_opps * row_len];

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(out.par_chunks_mut(num_opps * row_len))
                .for_each(|(env, slot)| {
                    let caches = env.compute_step_caches();
                    let mut opi = 0usize;
                    for p in 0..num_agents {
                        if p == learner_idx {
                            continue;
                        }
                        let base = opi * row_len;
                        env.fill_random_opp_actions_with_caches(
                            p as i32,
                            &mut slot[base..base + row_len],
                            &caches,
                        );
                        opi += 1;
                    }
                });
        });

        Ok(out
            .into_pyarray(py)
            .reshape([num_envs, num_opps, MAX_PLANETS, 3])
            .unwrap())
    }

    /// Per-env learner-seat variant of `sample_random_opponent_actions`.
    pub fn sample_random_opponent_actions_seated<'py>(
        &mut self,
        py: Python<'py>,
        learner_indices: PyReadonlyArray1<i64>,
    ) -> PyResult<pyo3::Bound<'py, numpy::PyArray4<f32>>> {
        let learner_slice = match learner_indices.as_slice() {
            Ok(s) => s,
            Err(_) => {
                return Err(PyValueError::new_err(
                    "learner_indices must be a C-contiguous int64 array",
                ));
            }
        };
        if learner_slice.len() != self.num_envs {
            return Err(PyValueError::new_err(format!(
                "learner_indices must have length {}, got {}",
                self.num_envs,
                learner_slice.len()
            )));
        }
        if learner_slice
            .iter()
            .any(|&idx| idx < 0 || (idx as usize) >= self.num_agents)
        {
            return Err(PyValueError::new_err("learner_idx out of range"));
        }

        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;
        let row_len = MAX_PLANETS * 3;

        let mut out = vec![0.0f32; num_envs * num_opps * row_len];

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .zip(out.par_chunks_mut(num_opps * row_len))
                .for_each(|((env_idx, env), slot)| {
                    let learner_idx = learner_slice[env_idx] as usize;
                    let caches = env.compute_step_caches();
                    let mut opi = 0usize;
                    for p in 0..num_agents {
                        if p == learner_idx {
                            continue;
                        }
                        let base = opi * row_len;
                        env.fill_random_opp_actions_with_caches(
                            p as i32,
                            &mut slot[base..base + row_len],
                            &caches,
                        );
                        opi += 1;
                    }
                });
        });

        Ok(out
            .into_pyarray(py)
            .reshape([num_envs, num_opps, MAX_PLANETS, 3])
            .unwrap())
    }

    /// Step a single env with Python-style actions:
    /// `actions_per_player` is a list of length num_agents; each element a list of
    /// [from_planet_id, angle, ships] triples (ints/floats). Returns (done, rewards).
    pub fn debug_step_one(
        &mut self,
        idx: usize,
        actions_per_player: Vec<Vec<(f64, f64, f64)>>,
    ) -> PyResult<(bool, Vec<f32>)> {
        // Build ACTION_DIM-sized action buffers per player.
        let num_agents = self.num_agents;
        let mut buffers: Vec<Vec<f64>> = (0..num_agents)
            .map(|_| {
                let mut v = vec![0.0f64; ACTION_DIM];
                for i in 0..MAX_ACTIONS {
                    v[i * 3] = -1.0; // no-op sentinel
                }
                v
            })
            .collect();
        for (p, moves) in actions_per_player.into_iter().enumerate() {
            if p >= num_agents {
                break;
            }
            for (i, (from_id, angle, ships)) in moves.into_iter().enumerate() {
                if i >= MAX_ACTIONS {
                    break;
                }
                buffers[p][i * 3] = from_id;
                buffers[p][i * 3 + 1] = angle;
                buffers[p][i * 3 + 2] = ships;
            }
        }
        let slices: Vec<&[f64]> = buffers.iter().map(|v| v.as_slice()).collect();
        let env = self.get_env_mut(idx)?;
        env.step(&slices);
        Ok((env.done, env.rewards.clone()))
    }
}

impl VectorizedOrbitWars {
    fn get_env(&self, idx: usize) -> PyResult<&OrbitEnv> {
        self.envs
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))
    }

    fn get_env_mut(&mut self, idx: usize) -> PyResult<&mut OrbitEnv> {
        self.envs
            .get_mut(idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))
    }
}

#[derive(Clone, Default)]
struct EpisodeMetrics {
    steps: u32,
    invalid: u32,
    noop: u32,
    launches: u32,
    captures: u32,
    losses: u32,
}

impl EpisodeMetrics {
    fn accumulate(&mut self, step_metrics: &[u32]) {
        self.steps += 1;
        if step_metrics.len() >= 5 {
            self.invalid += step_metrics[0];
            self.noop += step_metrics[1];
            self.launches += step_metrics[2];
            self.captures += step_metrics[3];
            self.losses += step_metrics[4];
        }
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn to_array(&self) -> [f32; 6] {
        [
            self.steps as f32,
            self.invalid as f32,
            self.noop as f32,
            self.launches as f32,
            self.captures as f32,
            self.losses as f32,
        ]
    }
}

#[derive(Clone, Copy, PartialEq)]
enum LearnerSeatMode {
    Fixed0,
    Random01,
}

#[derive(Clone, Copy, PartialEq)]
enum OpponentKind {
    V3Checkpoint,
    V2Checkpoint,
    RustRule,
    Noop,
    RustRandom,
}

#[derive(Clone)]
struct PoolEntry {
    kind: OpponentKind,
    weight: f64,
    rule_name_idx: i32,
    python_slot: i32,
}

struct RustOpponentPool {
    entries: Vec<PoolEntry>,
    cumulative_weights: Vec<f64>,
    total_weight: f64,
    assignments: Vec<u16>,
    cached_rule_indices: Vec<i32>,
    num_envs: usize,
    num_opps: usize,
    rng_counter: u64,
}

impl RustOpponentPool {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            cumulative_weights: Vec::new(),
            total_weight: 0.0,
            assignments: Vec::new(),
            cached_rule_indices: Vec::new(),
            num_envs: 0,
            num_opps: 0,
            rng_counter: 12345,
        }
    }

    fn configure(&mut self, entries: Vec<PoolEntry>, num_envs: usize, num_opps: usize) {
        self.total_weight = entries.iter().map(|e| e.weight).sum();
        let mut cum = Vec::with_capacity(entries.len());
        let mut running = 0.0;
        for e in &entries {
            running += e.weight / self.total_weight;
            cum.push(running);
        }
        if let Some(last) = cum.last_mut() {
            *last = 1.0;
        }
        self.cumulative_weights = cum;
        self.entries = entries;
        self.num_envs = num_envs;
        self.num_opps = num_opps;
        self.assignments = vec![0u16; num_envs * num_opps];
        self.cached_rule_indices = vec![-1i32; num_envs * num_opps];
        self.resample_all();
    }

    fn sample_one(rng: &mut u64, cumulative_weights: &[f64], n_entries: usize) -> u16 {
        *rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (*rng >> 33) as f64 / (1u64 << 31) as f64;
        for (i, &c) in cumulative_weights.iter().enumerate() {
            if r < c {
                return i as u16;
            }
        }
        (n_entries - 1) as u16
    }

    fn resample_all(&mut self) {
        let n = self.entries.len();
        let mut rng = self.rng_counter;
        let cw = &self.cumulative_weights;
        for slot in self.assignments.iter_mut() {
            *slot = Self::sample_one(&mut rng, cw, n);
        }
        self.rng_counter = rng;
        self.rebuild_rule_name_indices();
    }

    fn resample_done(&mut self, done_mask: &[bool]) {
        let n = self.entries.len();
        let mut rng = self.rng_counter;
        let cw = &self.cumulative_weights;
        for env_i in 0..self.num_envs {
            if done_mask[env_i] {
                for opi in 0..self.num_opps {
                    self.assignments[env_i * self.num_opps + opi] =
                        Self::sample_one(&mut rng, cw, n);
                }
            }
        }
        self.rng_counter = rng;
        self.rebuild_rule_name_indices();
    }

    fn rebuild_rule_name_indices(&mut self) {
        if self.cached_rule_indices.len() != self.assignments.len() {
            self.cached_rule_indices.resize(self.assignments.len(), -1);
        }
        for i in 0..self.cached_rule_indices.len() {
            self.cached_rule_indices[i] = -1;
            let entry_id = self.assignments[i] as usize;
            if entry_id < self.entries.len() {
                let e = &self.entries[entry_id];
                match e.kind {
                    OpponentKind::RustRule => {
                        self.cached_rule_indices[i] = e.rule_name_idx;
                    }
                    OpponentKind::V2Checkpoint => {
                        self.cached_rule_indices[i] = -2;
                    }
                    OpponentKind::Noop => {
                        self.cached_rule_indices[i] = -3;
                    }
                    _ => {}
                }
            }
        }
    }

    fn is_configured(&self) -> bool {
        !self.entries.is_empty()
    }
}

fn opponent_abs_seat(num_agents: usize, learner_idx: usize, opi: usize) -> usize {
    let mut count = 0;
    for p in 0..num_agents {
        if p == learner_idx {
            continue;
        }
        if count == opi {
            return p;
        }
        count += 1;
    }
    unreachable!("opi out of range")
}

fn write_v3_observation_maybe_core_only(
    env: &OrbitEnv,
    player_id: i32,
    out: &mut [f32],
    caches: &env_v3::V3StepCaches,
    v3_core_only_obs: bool,
) {
    env.write_v3_observation(player_id, out, caches);
    if v3_core_only_obs {
        zero_v3_non_core_observation(out);
    }
}

struct TrainingRuleAgent {
    agent: Box<dyn crate::rule_agents::RuleAgent>,
    act_calls: u64,
    reset_calls: u64,
}

impl TrainingRuleAgent {
    fn new(name: &str) -> Self {
        Self {
            agent: crate::rule_agents::get_rule_agent(name),
            act_calls: 0,
            reset_calls: 0,
        }
    }

    fn act(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
    ) -> Vec<(usize, f64, f64)> {
        self.act_calls = self.act_calls.saturating_add(1);
        self.agent.act(env, player_id, caches)
    }

    fn act_into(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
        out: &mut Vec<(usize, f64, f64)>,
    ) {
        self.act_calls = self.act_calls.saturating_add(1);
        self.agent.act_into(env, player_id, caches, out);
    }

    fn reset(&mut self) {
        self.reset_calls = self.reset_calls.saturating_add(1);
        self.agent.reset();
    }
}

#[derive(Default)]
struct TrainingRuleAgentStore {
    agents: HashMap<(usize, String), TrainingRuleAgent>,
}

impl TrainingRuleAgentStore {
    fn get_or_insert(&mut self, seat: usize, name: &str) -> &mut TrainingRuleAgent {
        self.agents
            .entry((seat, name.to_owned()))
            .or_insert_with(|| TrainingRuleAgent::new(name))
    }

    fn reset_all(&mut self) {
        for agent in self.agents.values_mut() {
            agent.reset();
        }
    }
}

#[pyclass]
pub struct VectorizedOrbitWarsV3 {
    envs: Vec<OrbitEnv>,
    board_specs: Vec<BoardSpec>,
    num_envs: usize,
    num_agents: usize,
    auto_reset: bool,
    v3_fast_math: bool,
    v3_core_only_obs: bool,
    next_seed: u64,
    initial_episode_pending: bool,
    shaping_scale: f32,
    /// Option 1 coefficient `λ` for the direct anti-drizzle reward penalty.
    /// Default 0.0 (no-op). Phase-controlled from `train_v3_3.py`.
    anti_drizzle_lambda: f32,
    episode_metrics: Vec<EpisodeMetrics>,
    include_step_metrics: bool,
    learner_seat_mode: LearnerSeatMode,
    learner_indices: Vec<i64>,
    seat_rng_counter: AtomicU64,
    opponent_pool: RustOpponentPool,
    cached_rule_agents: Vec<Box<dyn crate::rule_agents::RuleAgent>>,
    cached_rule_agent_names: Vec<String>,
    training_rule_agents: Vec<Mutex<TrainingRuleAgentStore>>,
    arena_rule_agents: Vec<Mutex<HashMap<(usize, String), Box<dyn crate::rule_agents::RuleAgent>>>>,
}

impl VectorizedOrbitWarsV3 {
    fn get_env(&self, idx: usize) -> PyResult<&OrbitEnv> {
        self.envs
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))
    }

    fn get_env_mut(&mut self, idx: usize) -> PyResult<&mut OrbitEnv> {
        self.envs
            .get_mut(idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))
    }

    fn clear_initial_episode_pending(&mut self) {
        self.initial_episode_pending = false;
    }

    fn accumulate_and_collect_episode_metrics(
        &mut self,
        metrics_out: &[u32],
        done_out: &[bool],
    ) -> (Vec<u32>, Vec<f32>) {
        let mut done_indices = Vec::new();
        let mut done_metrics = Vec::new();
        for i in 0..self.num_envs {
            let m = &metrics_out[i * 5..(i + 1) * 5];
            self.episode_metrics[i].accumulate(m);
            if done_out[i] {
                done_indices.push(i as u32);
                let ep = &self.episode_metrics[i];
                done_metrics.extend_from_slice(&ep.to_array());
                self.episode_metrics[i].reset();
            }
        }
        (done_indices, done_metrics)
    }

    fn finalize_step_dict(
        &mut self,
        py: Python<'_>,
        dict: &pyo3::Bound<'_, pyo3::types::PyDict>,
        metrics_out: &[u32],
        done_out: &[bool],
    ) -> PyResult<()> {
        let (done_indices, done_metrics) =
            self.accumulate_and_collect_episode_metrics(metrics_out, done_out);
        let num_done = done_indices.len();
        dict.set_item("done_indices", done_indices.into_pyarray(py))?;
        if num_done > 0 {
            dict.set_item(
                "episode_metrics",
                done_metrics
                    .into_pyarray(py)
                    .reshape([num_done, 6])
                    .unwrap(),
            )?;
        }
        Ok(())
    }

    fn sample_next_learner_seat(&self) -> i64 {
        match self.learner_seat_mode {
            LearnerSeatMode::Fixed0 => 0,
            LearnerSeatMode::Random01 => {
                let counter = self.seat_rng_counter.fetch_add(1, Ordering::Relaxed);
                // Simple hash to get 0 or 1
                let hash = counter
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (hash >> 63) as i64
            }
        }
    }

    fn resample_done_learner_seats(&mut self, done_out: &[bool]) {
        for i in 0..self.num_envs {
            if done_out[i] {
                self.learner_indices[i] = self.sample_next_learner_seat();
            }
        }
    }

    fn maybe_reset_all(&mut self, py: Python<'_>) {
        if self.initial_episode_pending {
            self.initial_episode_pending = false;
            return;
        }
        py.allow_threads(|| {
            self.envs.par_iter_mut().for_each(|env| env.reset());
            self.board_specs
                .par_iter_mut()
                .zip(self.envs.par_iter())
                .for_each(|(spec, env)| *spec = env.compute_board_spec_v3());
        });
        for store in &self.training_rule_agents {
            store
                .lock()
                .expect("training rule-agent mutex poisoned")
                .reset_all();
        }
    }

    fn fill_current_all_obs(&self, py: Python<'_>, obs: &mut [f32]) {
        let num_agents = self.num_agents;
        let v3_core_only_obs = self.v3_core_only_obs;
        py.allow_threads(|| {
            self.envs
                .par_iter()
                .zip(self.board_specs.par_iter())
                .zip(obs.par_chunks_mut(num_agents * V3_OBS_DIM))
                .for_each(|((env, board_spec), out)| {
                    let caches = env.compute_v3_step_caches(board_spec);
                    for p in 0..num_agents {
                        let base = p * V3_OBS_DIM;
                        write_v3_observation_maybe_core_only(
                            env,
                            p as i32,
                            &mut out[base..base + V3_OBS_DIM],
                            &caches,
                            v3_core_only_obs,
                        );
                    }
                });
        });
    }

    fn fill_current_reset_view_seated(
        &self,
        py: Python<'_>,
        learner_slice: &[i64],
        obs: &mut [f32],
        opp_obs: &mut [f32],
        opp_obs_v2: Option<&mut [f32]>,
    ) {
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;
        let v3_core_only_obs = self.v3_core_only_obs;
        match opp_obs_v2 {
            Some(v2_out) => py.allow_threads(|| {
                self.envs
                    .par_iter()
                    .zip(self.board_specs.par_iter())
                    .enumerate()
                    .zip(obs.par_chunks_mut(V3_OBS_DIM))
                    .zip(opp_obs.par_chunks_mut(num_opps * V3_OBS_DIM))
                    .zip(v2_out.par_chunks_mut(num_opps * OBS_DIM))
                    .for_each(
                        |(((((env_idx, (env, board_spec)), obs_out), opp_out), v2_slot))| {
                            let learner_idx = learner_slice[env_idx] as usize;
                            let caches = env.compute_v3_step_caches(board_spec);
                            write_v3_observation_maybe_core_only(
                                env,
                                learner_idx as i32,
                                obs_out,
                                &caches,
                                v3_core_only_obs,
                            );
                            let mut opi = 0usize;
                            for p in 0..num_agents {
                                if p == learner_idx {
                                    continue;
                                }
                                let base = opi * V3_OBS_DIM;
                                write_v3_observation_maybe_core_only(
                                    env,
                                    p as i32,
                                    &mut opp_out[base..base + V3_OBS_DIM],
                                    &caches,
                                    v3_core_only_obs,
                                );
                                let v2_base = opi * OBS_DIM;
                                env.write_normalized_observation_with_caches(
                                    p as i32,
                                    &mut v2_slot[v2_base..v2_base + OBS_DIM],
                                    &caches.base,
                                );
                                opi += 1;
                            }
                        },
                    );
            }),
            None => py.allow_threads(|| {
                self.envs
                    .par_iter()
                    .zip(self.board_specs.par_iter())
                    .enumerate()
                    .zip(obs.par_chunks_mut(V3_OBS_DIM))
                    .zip(opp_obs.par_chunks_mut(num_opps * V3_OBS_DIM))
                    .for_each(|((((env_idx, (env, board_spec)), obs_out), opp_out))| {
                        let learner_idx = learner_slice[env_idx] as usize;
                        let caches = env.compute_v3_step_caches(board_spec);
                        write_v3_observation_maybe_core_only(
                            env,
                            learner_idx as i32,
                            obs_out,
                            &caches,
                            v3_core_only_obs,
                        );
                        let mut opi = 0usize;
                        for p in 0..num_agents {
                            if p == learner_idx {
                                continue;
                            }
                            let base = opi * V3_OBS_DIM;
                            write_v3_observation_maybe_core_only(
                                env,
                                p as i32,
                                &mut opp_out[base..base + V3_OBS_DIM],
                                &caches,
                                v3_core_only_obs,
                            );
                            opi += 1;
                        }
                    });
            }),
        }
    }

    // Superseded by `fill_v2_opp_obs_from_caches`, which reuses the per-env
    // StepCaches already computed in the step loop. Retained for reference.
    #[allow(dead_code)]
    fn fill_current_v2_opp_obs_seated(
        &self,
        py: Python<'_>,
        learner_slice: &[i64],
        opp_obs_v2: &mut [f32],
    ) {
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;
        py.allow_threads(|| {
            self.envs
                .par_iter()
                .enumerate()
                .zip(opp_obs_v2.par_chunks_mut(num_opps * OBS_DIM))
                .for_each(|((env_idx, env), v2_slot)| {
                    let learner_idx = learner_slice[env_idx] as usize;
                    let caches = env.compute_step_caches();
                    let mut opi = 0usize;
                    for p in 0..num_agents {
                        if p == learner_idx {
                            continue;
                        }
                        let base = opi * OBS_DIM;
                        env.write_normalized_observation_with_caches(
                            p as i32,
                            &mut v2_slot[base..base + OBS_DIM],
                            &caches,
                        );
                        opi += 1;
                    }
                });
        });
    }

    /// Same all-seat V2 obs fill as `fill_current_v2_opp_obs_seated`, but reuses
    /// per-env `StepCaches` already computed in the main step loop instead of
    /// recomputing `compute_step_caches()`. Byte-identical output: each entry of
    /// `caches_vec` is the post-step (or post-reset) `StepCaches` for that env,
    /// which equals a fresh `compute_step_caches()` on the same env state.
    fn fill_v2_opp_obs_from_caches(
        &self,
        py: Python<'_>,
        learner_slice: &[i64],
        caches_vec: &[StepCaches],
        opp_obs_v2: &mut [f32],
    ) {
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;
        py.allow_threads(|| {
            self.envs
                .par_iter()
                .enumerate()
                .zip(opp_obs_v2.par_chunks_mut(num_opps * OBS_DIM))
                .for_each(|((env_idx, env), v2_slot)| {
                    let learner_idx = learner_slice[env_idx] as usize;
                    let caches = &caches_vec[env_idx];
                    let mut opi = 0usize;
                    for p in 0..num_agents {
                        if p == learner_idx {
                            continue;
                        }
                        let base = opi * OBS_DIM;
                        env.write_normalized_observation_with_caches(
                            p as i32,
                            &mut v2_slot[base..base + OBS_DIM],
                            caches,
                        );
                        opi += 1;
                    }
                });
        });
    }

    fn fill_current_all_v2_obs(&self, py: Python<'_>, obs: &mut [f32]) {
        let num_agents = self.num_agents;
        py.allow_threads(|| {
            self.envs
                .par_iter()
                .zip(obs.par_chunks_mut(num_agents * OBS_DIM))
                .for_each(|(env, out)| {
                    let caches = env.compute_step_caches();
                    for p in 0..num_agents {
                        let base = p * OBS_DIM;
                        env.write_normalized_observation_with_caches(
                            p as i32,
                            &mut out[base..base + OBS_DIM],
                            &caches,
                        );
                    }
                });
        });
    }

    fn v3_board_spec_dict<'py>(
        &self,
        py: Python<'py>,
        board_spec: &BoardSpec,
    ) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("economy_cluster", board_spec.economy_cluster)?;
        dict.set_item("orbit_cluster", board_spec.orbit_cluster)?;
        dict.set_item("spatial_cluster", board_spec.spatial_cluster)?;
        dict.set_item("economy_distances", board_spec.economy_distances.to_vec())?;
        dict.set_item("orbit_distances", board_spec.orbit_distances.to_vec())?;
        dict.set_item("spatial_distances", board_spec.spatial_distances.to_vec())?;
        dict.set_item("raw", board_spec.raw.to_vec())?;
        dict.set_item(
            "player_raw",
            board_spec
                .player_raw
                .iter()
                .map(|row| row.to_vec())
                .collect::<Vec<Vec<f64>>>(),
        )?;
        Ok(dict)
    }

    fn v3_snapshot_dict<'py>(
        &self,
        py: Python<'py>,
        env_idx: usize,
        env: &OrbitEnv,
        board_spec: &BoardSpec,
    ) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("schema_version", V3_SNAPSHOT_SCHEMA_VERSION)?;
        dict.set_item("env_index", env_idx)?;
        dict.set_item("num_agents", self.num_agents)?;
        dict.set_item("auto_reset", self.auto_reset)?;
        dict.set_item("v3_fast_math", self.v3_fast_math)?;
        dict.set_item("v3_core_only_obs", self.v3_core_only_obs)?;
        dict.set_item("step_count", env.step_count)?;
        dict.set_item("angular_velocity", env.angular_velocity)?;
        dict.set_item("next_fleet_id", env.next_fleet_id)?;
        dict.set_item("next_planet_id", env.next_planet_id)?;
        dict.set_item("episode_seed", env.episode_seed)?;
        dict.set_item("next_reset_seed", env.next_reset_seed)?;
        dict.set_item("done", env.done)?;
        dict.set_item("rewards", env.rewards.clone())?;
        dict.set_item("phi_prev", env.phi_prev.clone())?;
        dict.set_item("prod_per_planet_initial", env.prod_per_planet_initial)?;
        dict.set_item("drizzle_phi_coef", env.drizzle_phi_coef)?;
        dict.set_item("board_spec", self.v3_board_spec_dict(py, board_spec)?)?;
        dict.set_item(
            "opp_rng_state_json",
            serde_json::to_string(&env.opp_rng).map_err(|exc| {
                PyValueError::new_err(format!("failed to serialize opponent RNG: {exc}"))
            })?,
        )?;
        dict.set_item(
            "planets",
            env.planets
                .iter()
                .map(|p| {
                    (
                        p.id,
                        p.owner,
                        p.x,
                        p.y,
                        p.radius,
                        p.ships,
                        p.production,
                        p.init_x,
                        p.init_y,
                        p.is_comet,
                    )
                })
                .collect::<Vec<_>>(),
        )?;
        dict.set_item("initial_planets", env.initial_planets.clone())?;
        dict.set_item(
            "fleets",
            env.fleets
                .iter()
                .map(|f| (f.id, f.owner, f.x, f.y, f.angle, f.from_planet_id, f.ships))
                .collect::<Vec<_>>(),
        )?;
        dict.set_item(
            "comets",
            env.comets
                .iter()
                .map(|g| (g.planet_ids.clone(), g.paths.clone(), g.path_index))
                .collect::<Vec<_>>(),
        )?;
        Ok(dict)
    }

    fn get_snapshot_item<'py, T>(&self, dict: &Bound<'py, PyDict>, name: &str) -> PyResult<T>
    where
        T: FromPyObject<'py>,
    {
        dict.get_item(name)?
            .ok_or_else(|| PyValueError::new_err(format!("snapshot missing {name}")))?
            .extract::<T>()
    }

    fn array4_from_vec(values: Vec<f64>, name: &str) -> PyResult<[f64; 4]> {
        if values.len() != 4 {
            return Err(PyValueError::new_err(format!(
                "{name} must have length 4, got {}",
                values.len()
            )));
        }
        Ok([values[0], values[1], values[2], values[3]])
    }

    fn array10_from_vec(values: Vec<f64>, name: &str) -> PyResult<[f64; 10]> {
        if values.len() != 10 {
            return Err(PyValueError::new_err(format!(
                "{name} must have length 10, got {}",
                values.len()
            )));
        }
        Ok([
            values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7],
            values[8], values[9],
        ])
    }

    fn extract_v3_board_spec(&self, dict: &Bound<'_, PyDict>) -> PyResult<BoardSpec> {
        let player_rows: Vec<Vec<f64>> = self.get_snapshot_item(dict, "player_raw")?;
        if player_rows.len() != 4 {
            return Err(PyValueError::new_err(format!(
                "player_raw must have 4 rows, got {}",
                player_rows.len()
            )));
        }
        let mut player_raw = [[0.0f64; 10]; 4];
        for (idx, row) in player_rows.into_iter().enumerate() {
            player_raw[idx] = Self::array10_from_vec(row, "player_raw row")?;
        }
        Ok(BoardSpec {
            economy_cluster: self.get_snapshot_item::<u8>(dict, "economy_cluster")?,
            orbit_cluster: self.get_snapshot_item::<u8>(dict, "orbit_cluster")?,
            spatial_cluster: self.get_snapshot_item::<u8>(dict, "spatial_cluster")?,
            economy_distances: Self::array4_from_vec(
                self.get_snapshot_item(dict, "economy_distances")?,
                "economy_distances",
            )?,
            orbit_distances: Self::array4_from_vec(
                self.get_snapshot_item(dict, "orbit_distances")?,
                "orbit_distances",
            )?,
            spatial_distances: Self::array4_from_vec(
                self.get_snapshot_item(dict, "spatial_distances")?,
                "spatial_distances",
            )?,
            raw: Self::array10_from_vec(self.get_snapshot_item(dict, "raw")?, "raw")?,
            player_raw,
        })
    }

    fn load_one_v3_snapshot(&mut self, env_idx: usize, dict: &Bound<'_, PyDict>) -> PyResult<()> {
        let schema_version: u32 = self.get_snapshot_item(dict, "schema_version")?;
        if schema_version != V3_SNAPSHOT_SCHEMA_VERSION {
            return Err(PyValueError::new_err(format!(
                "unsupported snapshot schema_version {schema_version}"
            )));
        }
        let snapshot_agents: usize = self.get_snapshot_item(dict, "num_agents")?;
        if snapshot_agents != self.num_agents {
            return Err(PyValueError::new_err(format!(
                "snapshot num_agents {snapshot_agents} does not match env num_agents {}",
                self.num_agents
            )));
        }
        let done: bool = self.get_snapshot_item(dict, "done")?;
        if done {
            return Err(PyValueError::new_err("cannot load terminal snapshot"));
        }

        let planets_raw: Vec<(usize, i32, f64, f64, f64, f64, f64, f64, f64, bool)> =
            self.get_snapshot_item(dict, "planets")?;
        let initial_planets: Vec<(usize, i32, f64, f64, f64, f64, f64)> =
            self.get_snapshot_item(dict, "initial_planets")?;
        let fleets_raw: Vec<(usize, i32, f64, f64, f64, usize, f64)> =
            self.get_snapshot_item(dict, "fleets")?;
        let comets_raw: Vec<(Vec<usize>, Vec<Vec<(f64, f64)>>, i64)> =
            self.get_snapshot_item(dict, "comets")?;
        let board_spec_any = dict
            .get_item("board_spec")?
            .ok_or_else(|| PyValueError::new_err("snapshot missing board_spec"))?;
        let board_spec = self.extract_v3_board_spec(board_spec_any.downcast::<PyDict>()?)?;

        let step_count: usize = self.get_snapshot_item(dict, "step_count")?;
        let angular_velocity: f64 = self.get_snapshot_item(dict, "angular_velocity")?;
        let next_fleet_id: usize = self.get_snapshot_item(dict, "next_fleet_id")?;
        let next_planet_id: usize = self.get_snapshot_item(dict, "next_planet_id")?;
        let episode_seed: u64 = self.get_snapshot_item(dict, "episode_seed")?;
        let next_reset_seed: u64 = self.get_snapshot_item(dict, "next_reset_seed")?;
        let rewards: Vec<f32> = self.get_snapshot_item(dict, "rewards")?;
        let phi_prev: Vec<f64> = self.get_snapshot_item(dict, "phi_prev")?;
        let prod_per_planet_initial: f64 =
            self.get_snapshot_item(dict, "prod_per_planet_initial")?;
        let drizzle_phi_coef: f64 = self.get_snapshot_item(dict, "drizzle_phi_coef")?;
        let opp_rng_state_json: String = self.get_snapshot_item(dict, "opp_rng_state_json")?;
        let opp_rng = serde_json::from_str(&opp_rng_state_json).map_err(|exc| {
            PyValueError::new_err(format!("failed to deserialize opponent RNG: {exc}"))
        })?;

        if rewards.len() != self.num_agents {
            return Err(PyValueError::new_err(format!(
                "rewards length {} does not match num_agents {}",
                rewards.len(),
                self.num_agents
            )));
        }
        if phi_prev.len() != self.num_agents {
            return Err(PyValueError::new_err(format!(
                "phi_prev length {} does not match num_agents {}",
                phi_prev.len(),
                self.num_agents
            )));
        }

        let env = self.get_env_mut(env_idx)?;
        env.planets = planets_raw
            .into_iter()
            .map(|t| Planet {
                id: t.0,
                owner: t.1,
                x: t.2,
                y: t.3,
                radius: t.4,
                ships: t.5,
                production: t.6,
                init_x: t.7,
                init_y: t.8,
                is_comet: t.9,
                vx: 0.0,
                vy: 0.0,
            })
            .collect();
        env.initial_planets = initial_planets;
        env.fleets = fleets_raw
            .into_iter()
            .map(|t| Fleet {
                id: t.0,
                owner: t.1,
                x: t.2,
                y: t.3,
                angle: t.4,
                from_planet_id: t.5,
                ships: t.6,
            })
            .collect();
        env.comets = comets_raw
            .into_iter()
            .map(|(pids, paths, idx)| CometGroup {
                planet_ids: pids,
                paths,
                path_index: idx,
            })
            .collect();
        env.step_count = step_count;
        env.angular_velocity = angular_velocity;
        env.next_fleet_id = next_fleet_id;
        env.next_planet_id = next_planet_id;
        env.episode_seed = episode_seed;
        env.next_reset_seed = next_reset_seed;
        env.done = false;
        env.rewards = rewards;
        env.phi_prev = phi_prev;
        env.prod_per_planet_initial = prod_per_planet_initial;
        env.drizzle_phi_coef = drizzle_phi_coef;
        env.opp_rng = opp_rng;
        self.recompute_v3_state_derived_fields(env_idx)?;
        self.board_specs[env_idx] = board_spec;
        Ok(())
    }

    fn recompute_v3_state_derived_fields(&mut self, env_idx: usize) -> PyResult<()> {
        let env = self.get_env_mut(env_idx)?;
        for planet in env.planets.iter_mut() {
            planet.vx = 0.0;
            planet.vy = 0.0;
            if env.step_count == 0 {
                continue;
            }
            if planet.is_comet {
                let mut velocity = None;
                for group in &env.comets {
                    for (slot, pid) in group.planet_ids.iter().enumerate() {
                        if *pid != planet.id || slot >= group.paths.len() {
                            continue;
                        }
                        let idx = group.path_index;
                        if idx > 0 && (idx as usize) < group.paths[slot].len() {
                            let (px, py) = group.paths[slot][idx as usize - 1];
                            let (cx, cy) = group.paths[slot][idx as usize];
                            velocity = Some((cx - px, cy - py));
                        }
                    }
                }
                if let Some((vx, vy)) = velocity {
                    planet.vx = vx;
                    planet.vy = vy;
                }
                continue;
            }
            let dx = planet.init_x - crate::env::CENTER;
            let dy = planet.init_y - crate::env::CENTER;
            let r = (dx * dx + dy * dy).sqrt();
            if r + planet.radius >= crate::env::ROTATION_RADIUS_LIMIT {
                continue;
            }
            let init_angle = dy.atan2(dx);
            let prev_angle =
                init_angle + env.angular_velocity * (env.step_count.saturating_sub(2) as f64);
            let prev_x = crate::env::CENTER + r * prev_angle.cos();
            let prev_y = crate::env::CENTER + r * prev_angle.sin();
            planet.vx = planet.x - prev_x;
            planet.vy = planet.y - prev_y;
        }
        Ok(())
    }
}

const OWNER_SNAPSHOT_CAP: usize = 256;
const OWNER_ABSENT: i32 = i32::MIN;

fn snapshot_planet_owners(
    env: &OrbitEnv,
) -> ([i32; OWNER_SNAPSHOT_CAP], [f32; OWNER_SNAPSHOT_CAP]) {
    let mut owners = [OWNER_ABSENT; OWNER_SNAPSHOT_CAP];
    let mut production = [0.0_f32; OWNER_SNAPSHOT_CAP];
    for planet in &env.planets {
        if planet.id < OWNER_SNAPSHOT_CAP {
            owners[planet.id] = planet.owner;
            production[planet.id] = planet.production as f32;
        }
    }
    (owners, production)
}

fn count_owner_changes(
    before: &([i32; OWNER_SNAPSHOT_CAP], [f32; OWNER_SNAPSHOT_CAP]),
    env: &OrbitEnv,
    learner_id: i32,
) -> (u32, u32, f32, f32) {
    let (before_owners, before_production) = before;
    let mut after = [OWNER_ABSENT; OWNER_SNAPSHOT_CAP];
    let mut after_production = [0.0_f32; OWNER_SNAPSHOT_CAP];
    for planet in &env.planets {
        if planet.id < OWNER_SNAPSHOT_CAP {
            after[planet.id] = planet.owner;
            after_production[planet.id] = planet.production as f32;
        }
    }

    let mut captures = 0u32;
    let mut losses = 0u32;
    let mut captured_production = 0.0_f32;
    let mut lost_production = 0.0_f32;
    for id in 0..OWNER_SNAPSHOT_CAP {
        let prev = before_owners[id];
        if prev == OWNER_ABSENT {
            continue;
        }
        let post = after[id];
        if post == prev {
            continue;
        }
        if post == learner_id {
            captures += 1;
            captured_production += after_production[id].max(before_production[id]);
        }
        if prev == learner_id {
            losses += 1;
            lost_production += before_production[id].max(after_production[id]);
        }
    }
    (captures, losses, captured_production, lost_production)
}

fn set_v3_batch_stats(
    dict: &pyo3::Bound<'_, pyo3::types::PyDict>,
    envs: &[OrbitEnv],
    done_out: &[bool],
    generated_actions: u64,
) -> PyResult<()> {
    let env_count = envs.len().max(1);
    let fleet_sum: usize = envs.iter().map(|env| env.fleets.len()).sum();
    let fleet_max: usize = envs.iter().map(|env| env.fleets.len()).max().unwrap_or(0);
    let owned_sum: usize = envs
        .iter()
        .map(|env| env.planets.iter().filter(|p| p.owner >= 0).count())
        .sum();
    let step_sum: usize = envs.iter().map(|env| env.step_count).sum();
    let done_count = done_out.iter().filter(|&&done| done).count();
    dict.set_item("generated_actions", generated_actions)?;
    dict.set_item(
        "actions_per_step",
        generated_actions as f64 / env_count as f64,
    )?;
    dict.set_item("fleets_avg", fleet_sum as f64 / env_count as f64)?;
    dict.set_item("fleets_max", fleet_max)?;
    dict.set_item("owned_planets_avg", owned_sum as f64 / env_count as f64)?;
    dict.set_item("done_rate", done_count as f64 / env_count as f64)?;
    dict.set_item("reset_count", done_count)?;
    dict.set_item("step_count_avg", step_sum as f64 / env_count as f64)?;
    Ok(())
}

#[pymethods]
impl VectorizedOrbitWarsV3 {
    #[new]
    #[pyo3(signature = (num_envs, num_agents=2, seed=42, auto_reset=true, v3_fast_math=false, v3_core_only_obs=false))]
    pub fn new(
        py: Python<'_>,
        num_envs: usize,
        num_agents: usize,
        seed: u64,
        auto_reset: bool,
        v3_fast_math: bool,
        v3_core_only_obs: bool,
    ) -> PyResult<Self> {
        if num_agents != 2 && num_agents != 4 {
            return Err(PyValueError::new_err("num_agents must be 2 or 4"));
        }
        let envs: Vec<OrbitEnv> = py.allow_threads(|| {
            (0..num_envs)
                .into_par_iter()
                .map(|i| OrbitEnv::new(seed.wrapping_add(i as u64), num_agents))
                .collect()
        });
        let board_specs: Vec<BoardSpec> =
            envs.iter().map(|env| env.compute_board_spec_v3()).collect();
        Ok(Self {
            envs,
            board_specs,
            num_envs,
            num_agents,
            auto_reset,
            v3_fast_math,
            v3_core_only_obs,
            next_seed: seed.wrapping_add(num_envs as u64),
            initial_episode_pending: true,
            shaping_scale: V3_SHAPING_SCALE,
            anti_drizzle_lambda: 0.0,
            episode_metrics: vec![EpisodeMetrics::default(); num_envs],
            include_step_metrics: true,
            learner_seat_mode: LearnerSeatMode::Fixed0,
            learner_indices: vec![0i64; num_envs],
            seat_rng_counter: AtomicU64::new(seed.wrapping_add(1_000_000)),
            opponent_pool: RustOpponentPool::new(),
            cached_rule_agents: Vec::new(),
            cached_rule_agent_names: Vec::new(),
            training_rule_agents: (0..num_envs)
                .map(|_| Mutex::new(TrainingRuleAgentStore::default()))
                .collect(),
            arena_rule_agents: (0..num_envs).map(|_| Mutex::new(HashMap::new())).collect(),
        })
    }

    #[getter]
    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[getter]
    pub fn num_agents(&self) -> usize {
        self.num_agents
    }

    #[getter]
    pub fn obs_dim(&self) -> usize {
        V3_OBS_DIM
    }

    #[getter]
    pub fn action_dim(&self) -> usize {
        V3_ACTION_DIM
    }

    #[getter]
    pub fn max_planets(&self) -> usize {
        V3_MAX_NORMAL_PLANETS
    }

    #[getter]
    pub fn v3_fast_math(&self) -> bool {
        self.v3_fast_math
    }

    pub fn set_v3_fast_math(&mut self, enabled: bool) {
        self.v3_fast_math = enabled;
    }

    #[getter]
    pub fn v3_core_only_obs(&self) -> bool {
        self.v3_core_only_obs
    }

    pub fn set_v3_core_only_obs(&mut self, enabled: bool) {
        self.v3_core_only_obs = enabled;
    }

    #[getter]
    pub fn target_index_dim(&self) -> usize {
        V3_TARGET_INDEX_DIM
    }

    #[getter]
    pub fn shaping_scale(&self) -> f32 {
        self.shaping_scale
    }

    pub fn set_shaping_scale(&mut self, beta: f32) {
        self.shaping_scale = beta.clamp(0.0, 1.0);
    }

    #[getter]
    pub fn anti_drizzle_lambda(&self) -> f32 {
        self.anti_drizzle_lambda
    }

    /// Option 1: set the direct anti-drizzle reward-penalty coefficient `λ`.
    pub fn set_anti_drizzle_lambda(&mut self, lambda: f32) {
        self.anti_drizzle_lambda = lambda.max(0.0);
    }

    #[getter]
    pub fn consolidation_coef(&self) -> f64 {
        // All envs share the same coefficient; report the first (0.0 if empty).
        self.envs.first().map_or(0.0, |env| env.drizzle_phi_coef)
    }

    /// Option 2: set the PBRS consolidation coefficient `c` on every env. The
    /// value is read inside `OrbitEnv::raw_potential` and survives `reset`.
    pub fn set_consolidation_coef(&mut self, coef: f64) {
        let c = coef.max(0.0);
        for env in self.envs.iter_mut() {
            env.drizzle_phi_coef = c;
        }
    }

    pub fn set_include_step_metrics(&mut self, val: bool) {
        self.include_step_metrics = val;
    }

    #[getter]
    pub fn get_include_step_metrics(&self) -> bool {
        self.include_step_metrics
    }

    pub fn set_learner_seat_mode(&mut self, mode: &str) -> PyResult<()> {
        self.learner_seat_mode = match mode {
            "fixed_0" => LearnerSeatMode::Fixed0,
            "random_0_1" => LearnerSeatMode::Random01,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown learner_seat_mode: {}",
                    mode
                )))
            }
        };
        if self.learner_seat_mode == LearnerSeatMode::Fixed0 {
            self.learner_indices.fill(0);
        }
        Ok(())
    }

    pub fn get_learner_indices<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, PyArray1<i64>> {
        self.learner_indices.clone().into_pyarray(py)
    }

    pub fn resample_done_seats<'py>(
        &mut self,
        py: Python<'py>,
        dones: PyReadonlyArray1<bool>,
    ) -> PyResult<pyo3::Bound<'py, PyArray1<i64>>> {
        let dones_slice = dones
            .as_slice()
            .map_err(|_| PyValueError::new_err("dones must be C-contiguous bool"))?;
        if dones_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("dones length mismatch"));
        }
        let mut next_indices = self.learner_indices.clone();
        for i in 0..self.num_envs {
            if dones_slice[i] {
                next_indices[i] = self.sample_next_learner_seat();
            }
        }
        let result = next_indices.clone().into_pyarray(py);
        self.learner_indices = next_indices;
        Ok(result)
    }

    pub fn set_learner_indices_from_array(
        &mut self,
        indices: PyReadonlyArray1<i64>,
    ) -> PyResult<()> {
        let slice = indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("indices must be C-contiguous int64"))?;
        if slice.len() != self.num_envs {
            return Err(PyValueError::new_err("indices length mismatch"));
        }
        self.learner_indices.copy_from_slice(slice);
        Ok(())
    }

    #[pyo3(signature = (pool_spec, rule_names=None))]
    pub fn configure_opponent_pool(
        &mut self,
        pool_spec: Vec<(String, f64, i32, i32)>,
        rule_names: Option<Vec<String>>,
    ) -> PyResult<()> {
        let num_opps = self.num_agents.saturating_sub(1);
        let entries: Vec<PoolEntry> = pool_spec
            .into_iter()
            .map(|(kind_str, weight, rule_name_idx, python_slot)| {
                let kind = match kind_str.as_str() {
                    "v3_checkpoint" => OpponentKind::V3Checkpoint,
                    "v2_checkpoint" => OpponentKind::V2Checkpoint,
                    "rust_rule" => OpponentKind::RustRule,
                    "noop" => OpponentKind::Noop,
                    "rust_random" => OpponentKind::RustRandom,
                    _ => OpponentKind::V3Checkpoint,
                };
                PoolEntry {
                    kind,
                    weight,
                    rule_name_idx,
                    python_slot,
                }
            })
            .collect();
        self.opponent_pool
            .configure(entries, self.num_envs, num_opps);
        if let Some(names) = rule_names {
            self.cached_rule_agents = names
                .iter()
                .map(|n| crate::rule_agents::get_rule_agent(n))
                .collect();
            self.cached_rule_agent_names = names;
        } else {
            self.cached_rule_agents.clear();
            self.cached_rule_agent_names.clear();
        }
        Ok(())
    }

    pub fn resample_done_pool_assignments(
        &mut self,
        dones: PyReadonlyArray1<bool>,
    ) -> PyResult<()> {
        let dones_slice = dones
            .as_slice()
            .map_err(|_| PyValueError::new_err("dones must be C-contiguous bool"))?;
        if dones_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("dones length mismatch"));
        }
        self.opponent_pool.resample_done(dones_slice);
        Ok(())
    }

    pub fn get_pool_rule_name_indices<'py>(&self, py: Python<'py>) -> PyResult<PyObject> {
        if !self.opponent_pool.is_configured() {
            return Err(PyValueError::new_err("opponent pool not configured"));
        }
        let num_opps = self.num_agents.saturating_sub(1);
        Ok(self
            .opponent_pool
            .cached_rule_indices
            .clone()
            .into_pyarray(py)
            .reshape([self.num_envs, num_opps])
            .unwrap()
            .into_any()
            .unbind())
    }

    pub fn get_pool_assignments<'py>(&self, py: Python<'py>) -> PyResult<PyObject> {
        if !self.opponent_pool.is_configured() {
            return Err(PyValueError::new_err("opponent pool not configured"));
        }
        let assignments: Vec<i32> = self
            .opponent_pool
            .assignments
            .iter()
            .map(|&x| x as i32)
            .collect();
        let num_opps = self.num_agents.saturating_sub(1);
        Ok(assignments
            .into_pyarray(py)
            .reshape([self.num_envs, num_opps])
            .unwrap()
            .into_any()
            .unbind())
    }

    pub fn get_pool_assignments_and_rule_indices<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<PyObject> {
        if !self.opponent_pool.is_configured() {
            return Err(PyValueError::new_err("opponent pool not configured"));
        }
        let num_opps = self.num_agents.saturating_sub(1);
        let assignments: Vec<i32> = self
            .opponent_pool
            .assignments
            .iter()
            .map(|&x| x as i32)
            .collect();
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(
            "assignments",
            assignments
                .into_pyarray(py)
                .reshape([self.num_envs, num_opps])
                .unwrap(),
        )?;
        dict.set_item(
            "rule_name_indices",
            self.opponent_pool
                .cached_rule_indices
                .clone()
                .into_pyarray(py)
                .reshape([self.num_envs, num_opps])
                .unwrap(),
        )?;
        Ok(dict.into())
    }

    pub fn is_pool_configured(&self) -> bool {
        self.opponent_pool.is_configured()
    }

    pub fn process_step_metrics<'py>(
        &mut self,
        py: Python<'py>,
        step_metrics: PyReadonlyArray2<u32>,
        dones: PyReadonlyArray1<bool>,
    ) -> PyResult<PyObject> {
        let metrics_slice = step_metrics
            .as_slice()
            .map_err(|_| PyValueError::new_err("step_metrics must be C-contiguous uint32"))?;
        let dones_slice = dones
            .as_slice()
            .map_err(|_| PyValueError::new_err("dones must be C-contiguous bool"))?;
        if metrics_slice.len() != self.num_envs * 5 || dones_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("shape mismatch"));
        }
        let (done_indices, done_metrics) =
            self.accumulate_and_collect_episode_metrics(metrics_slice, dones_slice);
        let num_done = done_indices.len();
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("done_indices", done_indices.into_pyarray(py))?;
        if num_done > 0 {
            dict.set_item(
                "episode_metrics",
                done_metrics
                    .into_pyarray(py)
                    .reshape([num_done, 6])
                    .unwrap(),
            )?;
        }
        Ok(dict.into())
    }

    pub fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<pyo3::Bound<'py, PyArray3<f32>>> {
        self.maybe_reset_all(py);
        let mut obs = vec![0.0f32; self.num_envs * self.num_agents * V3_OBS_DIM];
        self.fill_current_all_obs(py, &mut obs);
        Ok(obs
            .into_pyarray(py)
            .reshape([self.num_envs, self.num_agents, V3_OBS_DIM])
            .unwrap())
    }

    /// Arena-style reset: fixed learner seat, returns {obs, opp_obs}.
    pub fn reset_learner<'py>(
        &mut self,
        py: Python<'py>,
        learner_idx: usize,
    ) -> PyResult<PyObject> {
        if learner_idx >= self.num_agents {
            return Err(PyValueError::new_err("learner_idx out of range"));
        }
        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;

        self.maybe_reset_all(py);

        let mut obs = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut opp_obs = vec![0.0f32; num_envs * num_opps * V3_OBS_DIM];
        let learner_slice: Vec<i64> = vec![learner_idx as i64; num_envs];
        self.fill_current_reset_view_seated(py, &learner_slice, &mut obs, &mut opp_obs, None);

        let obs_arr = obs
            .into_pyarray(py)
            .reshape([num_envs, V3_OBS_DIM])
            .unwrap();
        let opp_arr = opp_obs
            .into_pyarray(py)
            .reshape([num_envs, num_opps, V3_OBS_DIM])
            .unwrap();
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("obs", obs_arr)?;
        dict.set_item("opp_obs", opp_arr)?;
        Ok(dict.into())
    }

    /// Arena-style step: all-player actions in, learner-centric obs out.
    ///
    /// nn_actions: (num_envs, num_agents, V3_MAX_NORMAL_PLANETS, 3) float32.
    /// Returns dict with obs, opp_obs, reward, done, terminated, is_success.
    #[pyo3(signature = (nn_actions, learner_idx, rust_rule_agents=None))]
    pub fn step_compile<'py>(
        &mut self,
        py: Python<'py>,
        nn_actions: PyReadonlyArray4<f32>,
        learner_idx: usize,
        rust_rule_agents: Option<std::collections::HashMap<usize, String>>,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let auto_reset = self.auto_reset;
        let shaping_scale = self.shaping_scale;
        let _anti_drizzle_lambda = self.anti_drizzle_lambda;
        let num_opps = num_agents - 1;

        if learner_idx >= num_agents {
            return Err(PyValueError::new_err("learner_idx out of range"));
        }
        let shape = nn_actions.shape();
        if shape != [num_envs, num_agents, V3_MAX_NORMAL_PLANETS, 3] {
            return Err(PyValueError::new_err(format!(
                "expected nn_actions shape ({}, {}, {}, 3), got {:?}",
                num_envs, num_agents, V3_MAX_NORMAL_PLANETS, shape
            )));
        }
        let nn_slice = nn_actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("nn_actions must be C-contiguous float32"))?;

        let rule_agents_by_seat: Vec<Option<String>> = (0..num_agents)
            .map(|seat| {
                rust_rule_agents
                    .as_ref()
                    .and_then(|m| m.get(&seat))
                    .cloned()
            })
            .collect();

        let per_env_nn = num_agents * V3_ACTION_DIM;
        let mut obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut opp_obs_out = vec![0.0f32; num_envs * num_opps * V3_OBS_DIM];
        let mut reward_out = vec![0.0f32; num_envs];
        let mut done_out = vec![false; num_envs];
        let mut terminated_out = vec![false; num_envs];
        let mut is_success_out = vec![false; num_envs];
        let arena_rule_agents = &self.arena_rule_agents;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(self.board_specs.par_iter_mut())
                .enumerate()
                .zip(nn_slice.par_chunks(per_env_nn))
                .zip(obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(opp_obs_out.par_chunks_mut(num_opps * V3_OBS_DIM))
                .zip(reward_out.par_iter_mut())
                .zip(done_out.par_iter_mut())
                .zip(terminated_out.par_iter_mut())
                .zip(is_success_out.par_iter_mut())
                .for_each(
                    |(
                        (
                            (((((env_bs, nn_chunk), obs_slot), opp_slot), rew_slot), done_slot),
                            term_slot,
                        ),
                        succ_slot,
                    )| {
                        let (env_idx, (env, board_spec)) = env_bs;
                        let pre_caches = env.compute_v3_step_caches(board_spec);
                        let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                        let mut learner_invalid: u32 = 0;
                        for p in 0..num_agents {
                            if let Some(ref agent_name) = rule_agents_by_seat[p] {
                                for i in 0..MAX_ACTIONS {
                                    action_bufs[p][i * 3] = -1.0;
                                }
                                let mut agents = arena_rule_agents[env_idx]
                                    .lock()
                                    .expect("arena rule-agent mutex poisoned");
                                let agent =
                                    agents.entry((p, agent_name.clone())).or_insert_with(|| {
                                        crate::rule_agents::get_rule_agent(agent_name)
                                    });
                                let moves = agent.act(env, p as i32, &pre_caches.base);
                                for (slot, (src_id, angle, ships)) in
                                    moves.into_iter().take(MAX_ACTIONS).enumerate()
                                {
                                    action_bufs[p][slot * 3] = src_id as f64;
                                    action_bufs[p][slot * 3 + 1] =
                                        crate::rule_agents::canonicalize_action_angle(
                                            env, p, angle,
                                        );
                                    action_bufs[p][slot * 3 + 2] = ships;
                                }
                            } else {
                                let base = p * V3_ACTION_DIM;
                                let inv = env.compile_v3_action_row_with_caches(
                                    p as i32,
                                    &nn_chunk[base..base + V3_ACTION_DIM],
                                    &mut action_bufs[p],
                                    &pre_caches,
                                );
                                if p == learner_idx {
                                    learner_invalid = inv;
                                }
                            }
                        }
                        if num_agents == 2
                            && rule_agents_by_seat[0].is_some()
                            && rule_agents_by_seat[0] == rule_agents_by_seat[1]
                        {
                            let source = action_bufs[0];
                            mirror_rule_action_buffer_2p(env, &source, &mut action_bufs[1]);
                        }
                        for p in 0..num_agents {
                            env.append_v3_comet_evacuations(p, &mut action_bufs[p]);
                        }
                        let mut action_refs: [&[f64]; 4] = [&[]; 4];
                        for p in 0..num_agents {
                            action_refs[p] = &action_bufs[p][..];
                        }

                        let pre_owners = snapshot_planet_owners(env);
                        let phi_prev = env.phi_prev[learner_idx];
                        env.step(&action_refs[..num_agents]);
                        let post_caches = env.compute_v3_step_caches(board_spec);
                        let (captures, losses, captured_production, lost_production) =
                            count_owner_changes(&pre_owners, env, learner_idx as i32);

                        let mut phi_next_arr = [0.0_f64; 4];
                        for p in 0..num_agents {
                            phi_next_arr[p] =
                                env.potential_with_caches(p as i32, &post_caches.base);
                        }
                        let phi_next = phi_next_arr[learner_idx];

                        let terminal = if env.done {
                            env.rewards[learner_idx]
                        } else {
                            0.0
                        };
                        *rew_slot = assemble_v3_reward(
                            num_agents,
                            terminal,
                            phi_prev,
                            phi_next,
                            learner_invalid,
                            captures,
                            losses,
                            captured_production,
                            lost_production,
                            shaping_scale,
                            _anti_drizzle_lambda,
                            post_caches.base.drizzle_weight_per[learner_idx],
                        );

                        *done_slot = env.done;
                        if env.done {
                            *term_slot = true;
                            *succ_slot = env.unique_score_winner() == Some(learner_idx);
                        }

                        if auto_reset && env.done {
                            env.reset();
                            *board_spec = env.compute_board_spec_v3();
                        } else {
                            for p in 0..num_agents {
                                env.phi_prev[p] = phi_next_arr[p];
                            }
                        }

                        let final_caches = if auto_reset && *done_slot {
                            env.compute_v3_step_caches(board_spec)
                        } else {
                            post_caches
                        };
                        env.write_v3_observation(learner_idx as i32, obs_slot, &final_caches);
                        let mut opi = 0usize;
                        for p in 0..num_agents {
                            if p == learner_idx {
                                continue;
                            }
                            let base = opi * V3_OBS_DIM;
                            env.write_v3_observation(
                                p as i32,
                                &mut opp_slot[base..base + V3_OBS_DIM],
                                &final_caches,
                            );
                            opi += 1;
                        }
                    },
                );
        });

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(
            "obs",
            obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        dict.set_item(
            "opp_obs",
            opp_obs_out
                .into_pyarray(py)
                .reshape([num_envs, num_opps, V3_OBS_DIM])
                .unwrap(),
        )?;
        dict.set_item("reward", reward_out.into_pyarray(py))?;
        dict.set_item("done", done_out.clone().into_pyarray(py))?;
        dict.set_item("terminated", terminated_out.into_pyarray(py))?;
        dict.set_item("is_success", is_success_out.into_pyarray(py))?;
        Ok(dict.into())
    }

    #[pyo3(signature = (nn_actions, active_indices, return_v2_obs=false, v3_obs_mask=None, v2_obs_mask=None, rust_rule_agents=None))]
    pub fn step_compile_eval_active<'py>(
        &mut self,
        py: Python<'py>,
        nn_actions: PyReadonlyArray4<f32>,
        active_indices: PyReadonlyArray1<i64>,
        return_v2_obs: bool,
        v3_obs_mask: Option<PyReadonlyArray2<bool>>,
        v2_obs_mask: Option<PyReadonlyArray2<bool>>,
        rust_rule_agents: Option<std::collections::HashMap<usize, String>>,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let v3_core_only_obs = self.v3_core_only_obs;

        let active_slice = active_indices.as_slice().map_err(|_| {
            PyValueError::new_err("active_indices must be a C-contiguous int64 array")
        })?;
        let active_count = active_slice.len();

        let shape = nn_actions.shape();
        if shape.len() != 4
            || shape[1] != num_agents
            || shape[2] != V3_MAX_NORMAL_PLANETS
            || shape[3] != 3
            || (shape[0] != active_count && shape[0] != num_envs)
        {
            return Err(PyValueError::new_err(format!(
                "expected nn_actions shape ({}, {}, {}, 3) or active-only ({}, {}, {}, 3), got {:?}",
                num_envs, num_agents, V3_MAX_NORMAL_PLANETS,
                active_count, num_agents, V3_MAX_NORMAL_PLANETS, shape
            )));
        }
        let compact_actions = shape[0] == active_count;
        let nn_slice = nn_actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("nn_actions must be C-contiguous float32"))?;
        let v3_mask = if let Some(mask) = v3_obs_mask.as_ref() {
            let mask_shape = mask.shape();
            if mask_shape != [active_count, num_agents] && mask_shape != [num_envs, num_agents] {
                return Err(PyValueError::new_err(format!(
                    "expected v3_obs_mask shape ({}, {}) or ({}, {}), got {:?}",
                    active_count, num_agents, num_envs, num_agents, mask_shape
                )));
            }
            Some((
                mask.as_slice()
                    .map_err(|_| PyValueError::new_err("v3_obs_mask must be C-contiguous bool"))?,
                mask_shape[0] == active_count,
            ))
        } else {
            None
        };
        let v2_mask = if let Some(mask) = v2_obs_mask.as_ref() {
            let mask_shape = mask.shape();
            if mask_shape != [active_count, num_agents] && mask_shape != [num_envs, num_agents] {
                return Err(PyValueError::new_err(format!(
                    "expected v2_obs_mask shape ({}, {}) or ({}, {}), got {:?}",
                    active_count, num_agents, num_envs, num_agents, mask_shape
                )));
            }
            Some((
                mask.as_slice()
                    .map_err(|_| PyValueError::new_err("v2_obs_mask must be C-contiguous bool"))?,
                mask_shape[0] == active_count,
            ))
        } else {
            None
        };

        let mut active_pos = vec![usize::MAX; num_envs];
        for (pos, &idx) in active_slice.iter().enumerate() {
            if idx < 0 || idx as usize >= num_envs {
                return Err(PyIndexError::new_err("active env index out of range"));
            }
            let env_idx = idx as usize;
            if active_pos[env_idx] != usize::MAX {
                return Err(PyValueError::new_err(
                    "active_indices must not contain duplicates",
                ));
            }
            active_pos[env_idx] = pos;
        }

        let rule_agents_by_seat: Vec<Option<String>> = (0..num_agents)
            .map(|seat| {
                rust_rule_agents
                    .as_ref()
                    .and_then(|m| m.get(&seat))
                    .cloned()
            })
            .collect();

        let per_env_nn = num_agents * V3_ACTION_DIM;
        let mut obs_out = vec![0.0f32; active_count * num_agents * V3_OBS_DIM];
        let mut obs_v2_out = if return_v2_obs {
            Some(vec![0.0f32; active_count * num_agents * OBS_DIM])
        } else {
            None
        };
        let mut done_out = vec![false; active_count];

        struct EvalActiveRow {
            pos: usize,
            done: bool,
            obs: Vec<f32>,
            obs_v2: Option<Vec<f32>>,
        }

        let profile = std::env::var_os("PROFILE_GAME_CHUNK").is_some();
        let cache_ns = AtomicU64::new(0);
        let compile_ns = AtomicU64::new(0);
        let physics_ns = AtomicU64::new(0);
        let obs_ns = AtomicU64::new(0);
        let arena_rule_agents = &self.arena_rule_agents;

        let rows: Vec<EvalActiveRow> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(self.board_specs.par_iter_mut())
                .enumerate()
                .filter_map(|(env_idx, (env, board_spec))| {
                    let pos = active_pos[env_idx];
                    if pos == usize::MAX {
                        return None;
                    }
                    let action_idx = if compact_actions { pos } else { env_idx };
                    let nn_base = action_idx * per_env_nn;
                    let nn_chunk = &nn_slice[nn_base..nn_base + per_env_nn];
                    let v3_mask_base = match v3_mask {
                        Some((_, true)) => pos * num_agents,
                        Some((_, false)) => env_idx * num_agents,
                        None => 0,
                    };
                    let v2_mask_base = match v2_mask {
                        Some((_, true)) => pos * num_agents,
                        Some((_, false)) => env_idx * num_agents,
                        None => 0,
                    };
                    let mut obs_row = vec![0.0f32; num_agents * V3_OBS_DIM];
                    let mut v2_row = if return_v2_obs {
                        Some(vec![0.0f32; num_agents * OBS_DIM])
                    } else {
                        None
                    };

                    let t0 = if profile { Some(Instant::now()) } else { None };
                    let pre_caches = env.compute_v3_step_caches(board_spec);
                    if let Some(t) = t0 {
                        cache_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }

                    let t0 = if profile { Some(Instant::now()) } else { None };
                    let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                    for p in 0..num_agents {
                        if let Some(ref agent_name) = rule_agents_by_seat[p] {
                            for i in 0..MAX_ACTIONS {
                                action_bufs[p][i * 3] = -1.0;
                            }
                            let mut agents = arena_rule_agents[env_idx]
                                .lock()
                                .expect("arena rule-agent mutex poisoned");
                            let agent = agents
                                .entry((p, agent_name.clone()))
                                .or_insert_with(|| crate::rule_agents::get_rule_agent(agent_name));
                            let moves = agent.act(env, p as i32, &pre_caches.base);
                            for (slot, (src_id, angle, ships)) in
                                moves.into_iter().take(MAX_ACTIONS).enumerate()
                            {
                                action_bufs[p][slot * 3] = src_id as f64;
                                action_bufs[p][slot * 3 + 1] =
                                    crate::rule_agents::canonicalize_action_angle(env, p, angle);
                                action_bufs[p][slot * 3 + 2] = ships;
                            }
                        } else {
                            let base = p * V3_ACTION_DIM;
                            env.compile_v3_action_row_with_caches(
                                p as i32,
                                &nn_chunk[base..base + V3_ACTION_DIM],
                                &mut action_bufs[p],
                                &pre_caches,
                            );
                        }
                    }
                    for p in 0..num_agents {
                        env.append_v3_comet_evacuations(p, &mut action_bufs[p]);
                    }
                    if let Some(t) = t0 {
                        compile_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }

                    let mut action_refs: [&[f64]; 4] = [&[]; 4];
                    for p in 0..num_agents {
                        action_refs[p] = &action_bufs[p][..];
                    }

                    let t0 = if profile { Some(Instant::now()) } else { None };
                    env.step(&action_refs[..num_agents]);
                    if let Some(t) = t0 {
                        physics_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }

                    let t0 = if profile { Some(Instant::now()) } else { None };
                    let post_caches = env.compute_v3_step_caches(board_spec);
                    if let Some(t) = t0 {
                        cache_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }

                    let t0 = if profile { Some(Instant::now()) } else { None };
                    for p in 0..num_agents {
                        let write_v3 = v3_mask
                            .map(|(mask, _)| mask[v3_mask_base + p])
                            .unwrap_or(true);
                        if write_v3 {
                            let base = p * V3_OBS_DIM;
                            write_v3_observation_maybe_core_only(
                                env,
                                p as i32,
                                &mut obs_row[base..base + V3_OBS_DIM],
                                &post_caches,
                                v3_core_only_obs,
                            );
                        }
                        let write_v2 = return_v2_obs
                            && v2_mask
                                .map(|(mask, _)| mask[v2_mask_base + p])
                                .unwrap_or(true);
                        if write_v2 {
                            let v2_slot = v2_row
                                .as_mut()
                                .expect("v2 row exists when V2 observation writing is enabled");
                            let v2_base = p * OBS_DIM;
                            env.write_normalized_observation_with_caches(
                                p as i32,
                                &mut v2_slot[v2_base..v2_base + OBS_DIM],
                                &post_caches.base,
                            );
                        }
                    }
                    if num_agents == 2
                        && rule_agents_by_seat[0].is_some()
                        && rule_agents_by_seat[0] == rule_agents_by_seat[1]
                    {
                        let source = action_bufs[0];
                        mirror_rule_action_buffer_2p(env, &source, &mut action_bufs[1]);
                    }
                    if let Some(t) = t0 {
                        obs_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }

                    Some(EvalActiveRow {
                        pos,
                        done: env.done,
                        obs: obs_row,
                        obs_v2: v2_row,
                    })
                })
                .collect()
        });

        for row in rows {
            done_out[row.pos] = row.done;
            let obs_base = row.pos * num_agents * V3_OBS_DIM;
            obs_out[obs_base..obs_base + num_agents * V3_OBS_DIM].copy_from_slice(&row.obs);
            if let (Some(dst), Some(src)) = (obs_v2_out.as_mut(), row.obs_v2.as_ref()) {
                let v2_base = row.pos * num_agents * OBS_DIM;
                dst[v2_base..v2_base + num_agents * OBS_DIM].copy_from_slice(src);
            }
        }

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(
            "obs",
            obs_out
                .into_pyarray(py)
                .reshape([active_count, num_agents, V3_OBS_DIM])
                .unwrap(),
        )?;
        if let Some(v2) = obs_v2_out {
            dict.set_item(
                "obs_v2",
                v2.into_pyarray(py)
                    .reshape([active_count, num_agents, OBS_DIM])
                    .unwrap(),
            )?;
        }
        dict.set_item("done", done_out.into_pyarray(py))?;
        if profile {
            let ns_to_s = 1.0 / 1_000_000_000.0;
            dict.set_item(
                "profile_cache",
                cache_ns.load(Ordering::Relaxed) as f64 * ns_to_s,
            )?;
            dict.set_item(
                "profile_compile",
                compile_ns.load(Ordering::Relaxed) as f64 * ns_to_s,
            )?;
            dict.set_item(
                "profile_physics",
                physics_ns.load(Ordering::Relaxed) as f64 * ns_to_s,
            )?;
            dict.set_item(
                "profile_obs",
                obs_ns.load(Ordering::Relaxed) as f64 * ns_to_s,
            )?;
        }
        Ok(dict.into())
    }

    pub fn debug_get_planets(&self, py: Python<'_>, idx: usize) -> PyResult<PyObject> {
        let env = self.get_env(idx)?;
        let list = PyList::empty(py);
        for p in &env.planets {
            let tup = PyTuple::new(
                py,
                &[
                    p.id.into_py(py),
                    p.owner.into_py(py),
                    p.x.into_py(py),
                    p.y.into_py(py),
                    p.radius.into_py(py),
                    p.ships.into_py(py),
                    p.production.into_py(py),
                    p.init_x.into_py(py),
                    p.init_y.into_py(py),
                    p.is_comet.into_py(py),
                ],
            )?;
            list.append(tup)?;
        }
        Ok(list.into())
    }

    pub fn debug_get_fleets(&self, py: Python<'_>, idx: usize) -> PyResult<PyObject> {
        let env = self.get_env(idx)?;
        let list = PyList::empty(py);
        for f in &env.fleets {
            let tup = PyTuple::new(
                py,
                &[
                    f.id.into_py(py),
                    f.owner.into_py(py),
                    f.x.into_py(py),
                    f.y.into_py(py),
                    f.angle.into_py(py),
                    f.from_planet_id.into_py(py),
                    f.ships.into_py(py),
                ],
            )?;
            list.append(tup)?;
        }
        Ok(list.into())
    }

    /// Replace the full state of a single V3 env. Each planet tuple:
    /// (id, owner, x, y, radius, ships, production, init_x, init_y, is_comet).
    /// Each fleet tuple: (id, owner, x, y, angle, from_planet_id, ships).
    /// Each comet tuple: (planet_ids_list, paths_list, path_index).
    #[allow(clippy::too_many_arguments)]
    pub fn debug_set_state(
        &mut self,
        idx: usize,
        planets: Vec<(usize, i32, f64, f64, f64, f64, f64, f64, f64, bool)>,
        fleets: Vec<(usize, i32, f64, f64, f64, usize, f64)>,
        comets: Vec<(Vec<usize>, Vec<Vec<(f64, f64)>>, i64)>,
        angular_velocity: f64,
        step_count: usize,
        next_fleet_id: usize,
        next_planet_id: usize,
    ) -> PyResult<()> {
        let board_spec = {
            let env = self.get_env_mut(idx)?;
            env.planets = planets
                .into_iter()
                .map(|t| Planet {
                    id: t.0,
                    owner: t.1,
                    x: t.2,
                    y: t.3,
                    radius: t.4,
                    ships: t.5,
                    production: t.6,
                    init_x: t.7,
                    init_y: t.8,
                    is_comet: t.9,
                    vx: 0.0,
                    vy: 0.0,
                })
                .collect();
            env.fleets = fleets
                .into_iter()
                .map(|t| Fleet {
                    id: t.0,
                    owner: t.1,
                    x: t.2,
                    y: t.3,
                    angle: t.4,
                    from_planet_id: t.5,
                    ships: t.6,
                })
                .collect();
            env.comets = comets
                .into_iter()
                .map(|(pids, paths, idx)| CometGroup {
                    planet_ids: pids,
                    paths,
                    path_index: idx,
                })
                .collect();
            env.initial_planets = env
                .planets
                .iter()
                .map(|p| (p.id, p.owner, p.x, p.y, p.radius, p.ships, p.production))
                .collect();
            env.angular_velocity = angular_velocity;
            env.step_count = step_count;
            env.next_fleet_id = next_fleet_id;
            env.next_planet_id = next_planet_id;
            for planet in env.planets.iter_mut() {
                planet.vx = 0.0;
                planet.vy = 0.0;
                if step_count == 0 {
                    continue;
                }
                if planet.is_comet {
                    let mut velocity = None;
                    for group in &env.comets {
                        for (slot, pid) in group.planet_ids.iter().enumerate() {
                            if *pid != planet.id || slot >= group.paths.len() {
                                continue;
                            }
                            let idx = group.path_index;
                            if idx > 0 && (idx as usize) < group.paths[slot].len() {
                                let (px, py) = group.paths[slot][idx as usize - 1];
                                let (cx, cy) = group.paths[slot][idx as usize];
                                velocity = Some((cx - px, cy - py));
                            }
                        }
                    }
                    if let Some((vx, vy)) = velocity {
                        planet.vx = vx;
                        planet.vy = vy;
                    }
                    continue;
                }
                let dx = planet.init_x - crate::env::CENTER;
                let dy = planet.init_y - crate::env::CENTER;
                let r = (dx * dx + dy * dy).sqrt();
                if r + planet.radius >= crate::env::ROTATION_RADIUS_LIMIT {
                    continue;
                }
                let init_angle = dy.atan2(dx);
                let prev_angle =
                    init_angle + angular_velocity * (step_count.saturating_sub(2) as f64);
                let prev_x = crate::env::CENTER + r * prev_angle.cos();
                let prev_y = crate::env::CENTER + r * prev_angle.sin();
                planet.vx = planet.x - prev_x;
                planet.vy = planet.y - prev_y;
            }
            env.prod_per_planet_initial = {
                let non_comet_count = env.planets.iter().filter(|p| !p.is_comet).count();
                if non_comet_count == 0 {
                    0.0
                } else {
                    let non_comet_prod: f64 = env
                        .planets
                        .iter()
                        .filter(|p| !p.is_comet)
                        .map(|p| p.production)
                        .sum();
                    non_comet_prod / non_comet_count as f64
                }
            };
            env.done = false;
            for r in env.rewards.iter_mut() {
                *r = 0.0;
            }
            if step_count == 0 {
                env.compute_board_spec_v3()
            } else {
                self.board_specs[idx].clone()
            }
        };
        self.board_specs[idx] = board_spec;
        self.clear_initial_episode_pending();
        Ok(())
    }

    pub fn debug_step_count(&self, idx: usize) -> PyResult<usize> {
        Ok(self.get_env(idx)?.step_count)
    }

    pub fn debug_done(&self, idx: usize) -> PyResult<bool> {
        Ok(self.get_env(idx)?.done)
    }

    pub fn debug_rewards(&self, idx: usize) -> PyResult<Vec<f32>> {
        Ok(self.get_env(idx)?.rewards.clone())
    }

    pub fn debug_reward_breakdown(&self, py: Python<'_>, idx: usize) -> PyResult<PyObject> {
        reward_breakdown_to_py(py, self.get_env(idx)?)
    }

    pub fn debug_episode_seed(&self, idx: usize) -> PyResult<u64> {
        Ok(self.get_env(idx)?.episode_seed)
    }

    pub fn debug_angular_velocity(&self, idx: usize) -> PyResult<f64> {
        Ok(self.get_env(idx)?.angular_velocity)
    }

    pub fn debug_next_fleet_id(&self, idx: usize) -> PyResult<usize> {
        Ok(self.get_env(idx)?.next_fleet_id)
    }

    pub fn debug_next_planet_id(&self, idx: usize) -> PyResult<usize> {
        Ok(self.get_env(idx)?.next_planet_id)
    }

    pub fn debug_get_comets(&self, py: Python<'_>, idx: usize) -> PyResult<PyObject> {
        let env = self.get_env(idx)?;
        let list = PyList::empty(py);
        for g in &env.comets {
            let paths = PyList::empty(py);
            for p in &g.paths {
                let path = PyList::empty(py);
                for (x, y) in p {
                    path.append(PyTuple::new(py, &[x.into_py(py), y.into_py(py)])?)?;
                }
                paths.append(path)?;
            }
            let ids = PyList::new(py, g.planet_ids.iter().map(|i| i.into_py(py)))?;
            let tup = PyTuple::new(py, &[ids.into(), paths.into(), g.path_index.into_py(py)])?;
            list.append(tup)?;
        }
        Ok(list.into())
    }

    #[pyo3(signature = (idx, player_id))]
    pub fn debug_advanced_eval(
        &self,
        py: Python<'_>,
        idx: usize,
        player_id: usize,
    ) -> PyResult<PyObject> {
        let env = self.get_env(idx)?;
        if player_id >= env.num_agents {
            return Err(PyValueError::new_err("player_id out of range"));
        }
        let board_spec = self
            .board_specs
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        let caches = env.compute_v3_step_caches_for_player(board_spec, player_id);
        let result = py.allow_threads(|| {
            eval::advanced_eval(
                env,
                Some(board_spec),
                Some(&caches),
                player_id,
                eval::AdvancedEvalConfig::default(),
            )
        });
        advanced_eval_to_pydict(py, &result)
    }

    #[pyo3(signature = (idx))]
    pub fn debug_advanced_eval_all(&self, py: Python<'_>, idx: usize) -> PyResult<PyObject> {
        let env = self.get_env(idx)?;
        let board_spec = self
            .board_specs
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        let results = py.allow_threads(|| {
            let caches = env.compute_v3_step_caches(board_spec);
            eval::advanced_eval_all(env, &caches, eval::AdvancedEvalConfig::default())
        });
        let list = PyList::empty(py);
        for result in &results {
            list.append(advanced_eval_to_pydict(py, result)?)?;
        }
        Ok(list.into())
    }

    pub fn snapshot_states(&self, py: Python<'_>, indices: Vec<usize>) -> PyResult<PyObject> {
        let out = PyList::empty(py);
        for idx in indices {
            let env = self.get_env(idx)?;
            let board_spec = self
                .board_specs
                .get(idx)
                .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
            out.append(self.v3_snapshot_dict(py, idx, env, board_spec)?)?;
        }
        Ok(out.into())
    }

    #[pyo3(signature = (indices, snapshots, learner_indices=None, include_v2_opp_obs=false, reset_metrics=true))]
    pub fn load_states<'py>(
        &mut self,
        py: Python<'py>,
        indices: Vec<usize>,
        snapshots: &Bound<'py, PyList>,
        learner_indices: Option<PyReadonlyArray1<'py, i64>>,
        include_v2_opp_obs: bool,
        reset_metrics: bool,
    ) -> PyResult<PyObject> {
        if snapshots.len() != indices.len() {
            return Err(PyValueError::new_err(format!(
                "snapshots length {} must match indices length {}",
                snapshots.len(),
                indices.len()
            )));
        }
        let learner_vec: Vec<i64> = if let Some(arr) = learner_indices {
            let slice = arr.as_slice().map_err(|_| {
                PyValueError::new_err("learner_indices must be a C-contiguous int64 array")
            })?;
            if slice.len() != self.num_envs {
                return Err(PyValueError::new_err("learner_indices length mismatch"));
            }
            if slice
                .iter()
                .any(|&v| v < 0 || v as usize >= self.num_agents)
            {
                return Err(PyValueError::new_err("learner_idx out of range"));
            }
            slice.to_vec()
        } else {
            self.learner_indices.clone()
        };

        let mut loaded_indices = Vec::new();
        let mut rejected_indices = Vec::new();
        let mut rejected_reasons = Vec::new();

        for (pos, env_idx) in indices.iter().copied().enumerate() {
            if env_idx >= self.num_envs {
                rejected_indices.push(env_idx as u32);
                rejected_reasons.push("env index out of range".to_string());
                continue;
            }
            let raw = snapshots.get_item(pos)?;
            let dict = match raw.downcast::<PyDict>() {
                Ok(v) => v,
                Err(_) => {
                    rejected_indices.push(env_idx as u32);
                    rejected_reasons.push("snapshot is not a dict".to_string());
                    continue;
                }
            };
            match self.load_one_v3_snapshot(env_idx, dict) {
                Ok(()) => {
                    loaded_indices.push(env_idx as u32);
                    self.training_rule_agents[env_idx]
                        .lock()
                        .expect("training rule-agent mutex poisoned")
                        .reset_all();
                    if reset_metrics {
                        self.episode_metrics[env_idx].reset();
                    }
                }
                Err(err) => {
                    rejected_indices.push(env_idx as u32);
                    rejected_reasons.push(err.to_string());
                }
            }
        }

        self.learner_indices = learner_vec.clone();
        self.clear_initial_episode_pending();

        let num_opps = self.num_agents - 1;
        let mut obs = vec![0.0f32; self.num_envs * V3_OBS_DIM];
        let mut opp_obs = vec![0.0f32; self.num_envs * num_opps * V3_OBS_DIM];
        let mut opp_obs_v2 = if include_v2_opp_obs {
            Some(vec![0.0f32; self.num_envs * num_opps * OBS_DIM])
        } else {
            None
        };
        self.fill_current_reset_view_seated(
            py,
            &learner_vec,
            &mut obs,
            &mut opp_obs,
            opp_obs_v2.as_deref_mut(),
        );

        let dict = PyDict::new(py);
        dict.set_item(
            "obs",
            obs.into_pyarray(py)
                .reshape([self.num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        dict.set_item(
            "opp_obs",
            opp_obs
                .into_pyarray(py)
                .reshape([self.num_envs, num_opps, V3_OBS_DIM])
                .unwrap(),
        )?;
        if let Some(v2) = opp_obs_v2 {
            dict.set_item(
                "opp_obs_v2",
                v2.into_pyarray(py)
                    .reshape([self.num_envs, num_opps, OBS_DIM])
                    .unwrap(),
            )?;
        }
        dict.set_item("loaded_indices", loaded_indices.into_pyarray(py))?;
        dict.set_item("rejected_indices", rejected_indices.into_pyarray(py))?;
        dict.set_item("rejected_reasons", rejected_reasons)?;
        Ok(dict.into())
    }

    #[pyo3(signature = (learner_indices, include_v2_opp_obs=true))]
    pub fn reset_learners<'py>(
        &mut self,
        py: Python<'py>,
        learner_indices: PyReadonlyArray1<i64>,
        include_v2_opp_obs: bool,
    ) -> PyResult<PyObject> {
        let learner_slice = learner_indices.as_slice().map_err(|_| {
            PyValueError::new_err("learner_indices must be a C-contiguous int64 array")
        })?;
        if learner_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("learner_indices length mismatch"));
        }
        self.maybe_reset_all(py);
        let num_opps = self.num_agents - 1;
        let mut obs = vec![0.0f32; self.num_envs * V3_OBS_DIM];
        let mut opp_obs = vec![0.0f32; self.num_envs * num_opps * V3_OBS_DIM];
        let mut opp_obs_v2 = if include_v2_opp_obs {
            Some(vec![0.0f32; self.num_envs * num_opps * OBS_DIM])
        } else {
            None
        };
        self.fill_current_reset_view_seated(
            py,
            learner_slice,
            &mut obs,
            &mut opp_obs,
            opp_obs_v2.as_deref_mut(),
        );
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(
            "obs",
            obs.into_pyarray(py)
                .reshape([self.num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        dict.set_item(
            "opp_obs",
            opp_obs
                .into_pyarray(py)
                .reshape([self.num_envs, num_opps, V3_OBS_DIM])
                .unwrap(),
        )?;
        if let Some(v2) = opp_obs_v2 {
            dict.set_item(
                "opp_obs_v2",
                v2.into_pyarray(py)
                    .reshape([self.num_envs, num_opps, OBS_DIM])
                    .unwrap(),
            )?;
        }
        Ok(dict.into())
    }

    /// Calibrated heuristic board value in `[-1, 1]` for each requested env,
    /// evaluated from that env's given learner seat. This is the opt-in dense
    /// terminal reward used at horizon truncation for opener-agent training.
    /// It reads the *live* board, so callers must invoke it BEFORE resetting
    /// the truncated envs. `learner_indices` is the full per-env seat array
    /// (length `num_envs`); only the seats at `indices` are read.
    pub fn heuristic_board_values<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
        learner_indices: PyReadonlyArray1<i64>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let learner_slice = learner_indices.as_slice().map_err(|_| {
            PyValueError::new_err("learner_indices must be a C-contiguous int64 array")
        })?;
        if learner_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("learner_indices length mismatch"));
        }
        for &idx in &indices {
            if idx >= self.num_envs {
                return Err(PyIndexError::new_err("env index out of range"));
            }
        }
        let envs = &self.envs;
        let board_specs = &self.board_specs;
        let values: Vec<f32> = py.allow_threads(|| {
            indices
                .par_iter()
                .map(|&idx| {
                    let learner = learner_slice[idx] as i32;
                    eval::heuristic_win_value_pm1(&envs[idx], &board_specs[idx], learner)
                })
                .collect()
        });
        Ok(values.into_pyarray(py))
    }

    #[pyo3(signature = (indices, learner_indices, include_v2_opp_obs=true))]
    pub fn reset_indices_seated<'py>(
        &mut self,
        py: Python<'py>,
        indices: Vec<usize>,
        learner_indices: PyReadonlyArray1<i64>,
        include_v2_opp_obs: bool,
    ) -> PyResult<PyObject> {
        let learner_slice = learner_indices.as_slice().map_err(|_| {
            PyValueError::new_err("learner_indices must be a C-contiguous int64 array")
        })?;
        if learner_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("learner_indices length mismatch"));
        }
        for &idx in &indices {
            if idx >= self.num_envs {
                return Err(PyIndexError::new_err("env index out of range"));
            }
            self.envs[idx].reset();
            self.board_specs[idx] = self.envs[idx].compute_board_spec_v3();
            self.episode_metrics[idx].reset();
            self.training_rule_agents[idx]
                .lock()
                .map_err(|_| PyRuntimeError::new_err("training rule-agent lock poisoned"))?
                .reset_all();
        }

        let num_opps = self.num_agents - 1;
        let mut obs = vec![0.0f32; self.num_envs * V3_OBS_DIM];
        let mut opp_obs = vec![0.0f32; self.num_envs * num_opps * V3_OBS_DIM];
        let mut opp_obs_v2 = if include_v2_opp_obs {
            Some(vec![0.0f32; self.num_envs * num_opps * OBS_DIM])
        } else {
            None
        };
        self.fill_current_reset_view_seated(
            py,
            learner_slice,
            &mut obs,
            &mut opp_obs,
            opp_obs_v2.as_deref_mut(),
        );
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(
            "obs",
            obs.into_pyarray(py)
                .reshape([self.num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        dict.set_item(
            "opp_obs",
            opp_obs
                .into_pyarray(py)
                .reshape([self.num_envs, num_opps, V3_OBS_DIM])
                .unwrap(),
        )?;
        if let Some(v2) = opp_obs_v2 {
            dict.set_item(
                "opp_obs_v2",
                v2.into_pyarray(py)
                    .reshape([self.num_envs, num_opps, OBS_DIM])
                    .unwrap(),
            )?;
        }
        Ok(dict.into())
    }

    pub fn sample_random_opponent_actions_seated<'py>(
        &mut self,
        py: Python<'py>,
        learner_indices: PyReadonlyArray1<i64>,
    ) -> PyResult<pyo3::Bound<'py, numpy::PyArray4<f32>>> {
        let learner_slice = learner_indices.as_slice().map_err(|_| {
            PyValueError::new_err("learner_indices must be a C-contiguous int64 array")
        })?;
        if learner_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("learner_indices length mismatch"));
        }
        let num_opps = self.num_agents - 1;
        let row_len = V3_MAX_NORMAL_PLANETS * 3;
        let mut out = vec![0.0f32; self.num_envs * num_opps * row_len];
        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(self.board_specs.par_iter())
                .enumerate()
                .zip(out.par_chunks_mut(num_opps * row_len))
                .for_each(|(((env_idx, (env, board_spec)), slot))| {
                    let learner_idx = learner_slice[env_idx] as usize;
                    let caches = env.compute_v3_step_caches(board_spec);
                    let mut opi = 0usize;
                    for p in 0..self.num_agents {
                        if p == learner_idx {
                            continue;
                        }
                        let base = opi * row_len;
                        env.fill_random_v3_opp_actions_with_caches(
                            p as i32,
                            &mut slot[base..base + row_len],
                            &caches,
                        );
                        opi += 1;
                    }
                });
        });
        Ok(out
            .into_pyarray(py)
            .reshape([self.num_envs, num_opps, V3_MAX_NORMAL_PLANETS, 3])
            .unwrap())
    }

    #[pyo3(signature = (nn_actions, learner_indices, reset_learner_indices=None, return_v2_opp_obs=false))]
    pub fn step_compile_train_seated<'py>(
        &mut self,
        py: Python<'py>,
        nn_actions: PyReadonlyArray4<f32>,
        learner_indices: PyReadonlyArray1<i64>,
        reset_learner_indices: Option<PyReadonlyArray1<i64>>,
        return_v2_opp_obs: bool,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        let nn_slice = nn_actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("nn_actions must be C-contiguous float32"))?;
        let shape = nn_actions.shape();
        if shape != [self.num_envs, self.num_agents, V3_MAX_NORMAL_PLANETS, 3] {
            return Err(PyValueError::new_err(format!(
                "expected nn_actions shape ({}, {}, {}, 3), got {:?}",
                self.num_envs, self.num_agents, V3_MAX_NORMAL_PLANETS, shape
            )));
        }
        let learner_slice = learner_indices.as_slice().map_err(|_| {
            PyValueError::new_err("learner_indices must be a C-contiguous int64 array")
        })?;
        if learner_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("learner_indices length mismatch"));
        }
        let reset_vec: Vec<i64> = if let Some(arr) = reset_learner_indices {
            arr.as_slice()
                .map_err(|_| {
                    PyValueError::new_err(
                        "reset_learner_indices must be a C-contiguous int64 array",
                    )
                })?
                .to_vec()
        } else {
            learner_slice.to_vec()
        };
        let reset_slice: &[i64] = &reset_vec;
        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;
        let auto_reset = self.auto_reset;
        let shaping_scale = self.shaping_scale;
        let _anti_drizzle_lambda = self.anti_drizzle_lambda;
        let per_env_nn = num_agents * V3_ACTION_DIM;
        let mut obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut opp_obs_out = vec![0.0f32; num_envs * num_opps * V3_OBS_DIM];
        let mut opp_obs_v2_out = if return_v2_opp_obs {
            Some(vec![0.0f32; num_envs * num_opps * OBS_DIM])
        } else {
            None
        };
        // Per-env post-step (or post-reset) V2 StepCaches, reused by the V2 obs
        // fill below to avoid recomputing compute_step_caches(). Only populated
        // when return_v2_opp_obs; empty() entries allocate no heap.
        let mut caches_out: Vec<StepCaches> = (0..num_envs).map(|_| StepCaches::empty()).collect();
        let mut reward_out = vec![0.0f32; num_envs];
        let mut done_out = vec![false; num_envs];
        let mut terminated_out = vec![false; num_envs];
        let mut truncated_out = vec![false; num_envs];
        let mut is_success_out = vec![false; num_envs];
        let mut terminal_obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut metrics_out = vec![0u32; num_envs * 5];

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(self.board_specs.par_iter_mut())
                .enumerate()
                .zip(nn_slice.par_chunks(per_env_nn))
                .zip(obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(opp_obs_out.par_chunks_mut(num_opps * V3_OBS_DIM))
                .zip(reward_out.par_iter_mut())
                .zip(done_out.par_iter_mut())
                .zip(terminated_out.par_iter_mut())
                .zip(truncated_out.par_iter_mut())
                .zip(is_success_out.par_iter_mut())
                .zip(terminal_obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(metrics_out.par_chunks_mut(5))
                .zip(caches_out.par_iter_mut())
                .for_each(|item| {
                    let (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (((env_i, nn_chunk), obs_slot), opp_slot),
                                                    rew_slot,
                                                ),
                                                done_slot,
                                            ),
                                            term_slot,
                                        ),
                                        trunc_slot,
                                    ),
                                    succ_slot,
                                ),
                                terminal_slot,
                            ),
                            metrics_slot,
                        ),
                        caches_slot,
                    ) = item;
                    let (env_idx, (env, board_spec)) = env_i;
                    let learner_idx = learner_slice[env_idx] as usize;
                    let reset_learner_idx = reset_slice[env_idx] as usize;
                    let pre_caches = env.compute_v3_step_caches(board_spec);
                    let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                    let mut learner_invalid = 0u32;
                    for p in 0..num_agents {
                        let base = p * V3_ACTION_DIM;
                        let inv = env.compile_v3_action_row_with_caches(
                            p as i32,
                            &nn_chunk[base..base + V3_ACTION_DIM],
                            &mut action_bufs[p],
                            &pre_caches,
                        );
                        if p == learner_idx {
                            learner_invalid = inv;
                        }
                    }
                    for p in 0..num_agents {
                        env.append_v3_comet_evacuations(p, &mut action_bufs[p]);
                    }
                    let mut action_refs: [&[f64]; 4] = [&[]; 4];
                    for p in 0..num_agents {
                        action_refs[p] = &action_bufs[p][..];
                    }
                    let mut learner_launches = 0u32;
                    let lbase = learner_idx * V3_ACTION_DIM;
                    for src_slot in 0..V3_MAX_NORMAL_PLANETS {
                        if nn_chunk[lbase + src_slot * 3] > 0.5 {
                            learner_launches += 1;
                        }
                    }
                    let learner_no_op = if learner_launches == 0 { 1 } else { 0 };
                    let pre_owners = snapshot_planet_owners(env);
                    let phi_prev = env.phi_prev[learner_idx];
                    env.step(&action_refs[..num_agents]);
                    let post_caches = env.compute_v3_step_caches(board_spec);
                    if env.done {
                        env.write_v3_observation(learner_idx as i32, terminal_slot, &post_caches);
                    }
                    let (captures, losses, captured_production, lost_production) =
                        count_owner_changes(&pre_owners, env, learner_idx as i32);
                    metrics_slot[0] = learner_invalid;
                    metrics_slot[1] = learner_no_op;
                    metrics_slot[2] = learner_launches;
                    metrics_slot[3] = captures;
                    metrics_slot[4] = losses;
                    let mut phi_next_arr = [0.0_f64; 4];
                    for p in 0..num_agents {
                        phi_next_arr[p] = env.potential_with_caches(p as i32, &post_caches.base);
                    }
                    let phi_next = phi_next_arr[learner_idx];
                    let terminal = if env.done {
                        env.rewards[learner_idx]
                    } else {
                        0.0
                    };
                    *rew_slot = assemble_v3_reward(
                        num_agents,
                        terminal,
                        phi_prev,
                        phi_next,
                        learner_invalid,
                        captures,
                        losses,
                        captured_production,
                        lost_production,
                        shaping_scale,
                        _anti_drizzle_lambda,
                        post_caches.base.drizzle_weight_per[learner_idx],
                    );
                    *done_slot = env.done;
                    *trunc_slot = false;
                    *term_slot = env.done;
                    *succ_slot = env.done && env.unique_score_winner() == Some(learner_idx);
                    if auto_reset && env.done {
                        env.reset();
                        *board_spec = env.compute_board_spec_v3();
                        let caches = env.compute_v3_step_caches(board_spec);
                        env.write_v3_observation(reset_learner_idx as i32, obs_slot, &caches);
                        let mut opi = 0usize;
                        for p in 0..num_agents {
                            if p == reset_learner_idx {
                                continue;
                            }
                            let base = opi * V3_OBS_DIM;
                            env.write_v3_observation(
                                p as i32,
                                &mut opp_slot[base..base + V3_OBS_DIM],
                                &caches,
                            );
                            opi += 1;
                        }
                        if return_v2_opp_obs {
                            *caches_slot = caches.base;
                        }
                    } else {
                        for p in 0..num_agents {
                            env.phi_prev[p] = phi_next_arr[p];
                        }
                        env.write_v3_observation(learner_idx as i32, obs_slot, &post_caches);
                        let mut opi = 0usize;
                        for p in 0..num_agents {
                            if p == learner_idx {
                                continue;
                            }
                            let base = opi * V3_OBS_DIM;
                            env.write_v3_observation(
                                p as i32,
                                &mut opp_slot[base..base + V3_OBS_DIM],
                                &post_caches,
                            );
                            opi += 1;
                        }
                        if return_v2_opp_obs {
                            *caches_slot = post_caches.base;
                        }
                    }
                });
        });

        if let Some(v2_buf) = opp_obs_v2_out.as_mut() {
            let effective_learners: Vec<i64> = learner_slice
                .iter()
                .zip(reset_slice.iter())
                .zip(done_out.iter())
                .map(|((&learner, &reset), &done)| if auto_reset && done { reset } else { learner })
                .collect();
            self.fill_v2_opp_obs_from_caches(py, &effective_learners, &caches_out, v2_buf);
        }

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(
            "obs",
            obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        dict.set_item(
            "opp_obs",
            opp_obs_out
                .into_pyarray(py)
                .reshape([num_envs, num_opps, V3_OBS_DIM])
                .unwrap(),
        )?;
        if let Some(v2_buf) = opp_obs_v2_out {
            dict.set_item(
                "opp_obs_v2",
                v2_buf
                    .into_pyarray(py)
                    .reshape([num_envs, num_opps, OBS_DIM])
                    .unwrap(),
            )?;
        }
        dict.set_item("reward", reward_out.into_pyarray(py))?;
        dict.set_item("done", done_out.clone().into_pyarray(py))?;
        dict.set_item("terminated", terminated_out.into_pyarray(py))?;
        dict.set_item("truncated", truncated_out.into_pyarray(py))?;
        dict.set_item("is_success", is_success_out.into_pyarray(py))?;
        dict.set_item(
            "terminal_obs",
            terminal_obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        self.finalize_step_dict(py, &dict, &metrics_out, &done_out)?;
        dict.set_item(
            "learner_metrics",
            metrics_out.into_pyarray(py).reshape([num_envs, 5]).unwrap(),
        )?;
        self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
        Ok(dict.into())
    }

    #[pyo3(signature = (learner_actions, opponent_actions, learner_indices, reset_learner_indices=None, return_v2_opp_obs=false))]
    pub fn step_compile_train_seated_split_actions<'py>(
        &mut self,
        py: Python<'py>,
        learner_actions: PyReadonlyArray3<f32>,
        opponent_actions: PyReadonlyArray4<f32>,
        learner_indices: PyReadonlyArray1<i64>,
        reset_learner_indices: Option<PyReadonlyArray1<i64>>,
        return_v2_opp_obs: bool,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        let learner_slice = learner_actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("learner_actions must be C-contiguous float32"))?;
        if learner_actions.shape() != [self.num_envs, V3_MAX_NORMAL_PLANETS, 3] {
            return Err(PyValueError::new_err(format!(
                "expected learner_actions shape ({}, {}, 3), got {:?}",
                self.num_envs,
                V3_MAX_NORMAL_PLANETS,
                learner_actions.shape()
            )));
        }
        let opp_slice = opponent_actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("opponent_actions must be C-contiguous float32"))?;
        let num_opps = self.num_agents - 1;
        if opponent_actions.shape() != [self.num_envs, num_opps, V3_MAX_NORMAL_PLANETS, 3] {
            return Err(PyValueError::new_err(format!(
                "expected opponent_actions shape ({}, {}, {}, 3), got {:?}",
                self.num_envs,
                num_opps,
                V3_MAX_NORMAL_PLANETS,
                opponent_actions.shape()
            )));
        }
        let learner_idx_slice = learner_indices.as_slice().map_err(|_| {
            PyValueError::new_err("learner_indices must be a C-contiguous int64 array")
        })?;
        if learner_idx_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("learner_indices length mismatch"));
        }
        let reset_vec: Vec<i64> = if let Some(arr) = reset_learner_indices {
            arr.as_slice()
                .map_err(|_| {
                    PyValueError::new_err(
                        "reset_learner_indices must be a C-contiguous int64 array",
                    )
                })?
                .to_vec()
        } else {
            learner_idx_slice.to_vec()
        };
        let reset_slice = reset_vec.as_slice();

        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let auto_reset = self.auto_reset;
        let shaping_scale = self.shaping_scale;
        let _anti_drizzle_lambda = self.anti_drizzle_lambda;
        let mut obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut opp_obs_out = vec![0.0f32; num_envs * num_opps * V3_OBS_DIM];
        let mut opp_obs_v2_out = if return_v2_opp_obs {
            Some(vec![0.0f32; num_envs * num_opps * OBS_DIM])
        } else {
            None
        };
        // Per-env post-step (or post-reset) V2 StepCaches, reused by the V2 obs
        // fill below to avoid recomputing compute_step_caches(). Only populated
        // when return_v2_opp_obs; empty() entries allocate no heap.
        let mut caches_out: Vec<StepCaches> = (0..num_envs).map(|_| StepCaches::empty()).collect();
        let mut reward_out = vec![0.0f32; num_envs];
        let mut done_out = vec![false; num_envs];
        let mut terminated_out = vec![false; num_envs];
        let mut truncated_out = vec![false; num_envs];
        let mut is_success_out = vec![false; num_envs];
        let mut terminal_obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut metrics_out = vec![0u32; num_envs * 5];

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(self.board_specs.par_iter_mut())
                .enumerate()
                .zip(learner_slice.par_chunks(V3_ACTION_DIM))
                .zip(opp_slice.par_chunks(num_opps * V3_ACTION_DIM))
                .zip(obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(opp_obs_out.par_chunks_mut(num_opps * V3_OBS_DIM))
                .zip(reward_out.par_iter_mut())
                .zip(done_out.par_iter_mut())
                .zip(terminated_out.par_iter_mut())
                .zip(truncated_out.par_iter_mut())
                .zip(is_success_out.par_iter_mut())
                .zip(terminal_obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(metrics_out.par_chunks_mut(5))
                .zip(caches_out.par_iter_mut())
                .for_each(|item| {
                    let (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (
                                                        (((env_i, learner_nn), opp_nn), obs_slot),
                                                        opp_slot,
                                                    ),
                                                    rew_slot,
                                                ),
                                                done_slot,
                                            ),
                                            term_slot,
                                        ),
                                        trunc_slot,
                                    ),
                                    succ_slot,
                                ),
                                terminal_slot,
                            ),
                            metrics_slot,
                        ),
                        caches_slot,
                    ) = item;
                    let (env_idx, (env, board_spec)) = env_i;
                    let learner_idx = learner_idx_slice[env_idx] as usize;
                    let reset_learner_idx = reset_slice[env_idx] as usize;
                    let pre_caches = env.compute_v3_step_caches(board_spec);
                    let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                    for p in 0..num_agents {
                        for a in 0..MAX_ACTIONS {
                            action_bufs[p][a * 3] = -1.0;
                        }
                    }
                    let learner_invalid = env.compile_v3_action_row_with_caches(
                        learner_idx as i32,
                        learner_nn,
                        &mut action_bufs[learner_idx],
                        &pre_caches,
                    );
                    let mut opi = 0usize;
                    for p in 0..num_agents {
                        if p == learner_idx {
                            continue;
                        }
                        let base = opi * V3_ACTION_DIM;
                        env.compile_v3_action_row_with_caches(
                            p as i32,
                            &opp_nn[base..base + V3_ACTION_DIM],
                            &mut action_bufs[p],
                            &pre_caches,
                        );
                        opi += 1;
                    }
                    for p in 0..num_agents {
                        env.append_v3_comet_evacuations(p, &mut action_bufs[p]);
                    }
                    let mut action_refs: [&[f64]; 4] = [&[]; 4];
                    for p in 0..num_agents {
                        action_refs[p] = &action_bufs[p][..];
                    }
                    let learner_launches = (0..V3_MAX_NORMAL_PLANETS)
                        .filter(|src_slot| learner_nn[src_slot * 3] > 0.5)
                        .count() as u32;
                    let learner_no_op = if learner_launches == 0 { 1 } else { 0 };
                    let pre_owners = snapshot_planet_owners(env);
                    let phi_prev = env.phi_prev[learner_idx];
                    env.step(&action_refs[..num_agents]);
                    let post_caches = env.compute_v3_step_caches(board_spec);
                    if env.done {
                        env.write_v3_observation(learner_idx as i32, terminal_slot, &post_caches);
                    }
                    let (captures, losses, captured_production, lost_production) =
                        count_owner_changes(&pre_owners, env, learner_idx as i32);
                    metrics_slot[0] = learner_invalid;
                    metrics_slot[1] = learner_no_op;
                    metrics_slot[2] = learner_launches;
                    metrics_slot[3] = captures;
                    metrics_slot[4] = losses;
                    let mut phi_next_arr = [0.0_f64; 4];
                    for p in 0..num_agents {
                        phi_next_arr[p] = env.potential_with_caches(p as i32, &post_caches.base);
                    }
                    let phi_next = phi_next_arr[learner_idx];
                    let terminal = if env.done {
                        env.rewards[learner_idx]
                    } else {
                        0.0
                    };
                    *rew_slot = assemble_v3_reward(
                        num_agents,
                        terminal,
                        phi_prev,
                        phi_next,
                        learner_invalid,
                        captures,
                        losses,
                        captured_production,
                        lost_production,
                        shaping_scale,
                        _anti_drizzle_lambda,
                        post_caches.base.drizzle_weight_per[learner_idx],
                    );
                    *done_slot = env.done;
                    *trunc_slot = false;
                    *term_slot = env.done;
                    *succ_slot = env.done && env.unique_score_winner() == Some(learner_idx);
                    if auto_reset && env.done {
                        env.reset();
                        *board_spec = env.compute_board_spec_v3();
                        let caches = env.compute_v3_step_caches(board_spec);
                        env.write_v3_observation(reset_learner_idx as i32, obs_slot, &caches);
                        let mut opi = 0usize;
                        for p in 0..num_agents {
                            if p == reset_learner_idx {
                                continue;
                            }
                            let base = opi * V3_OBS_DIM;
                            env.write_v3_observation(
                                p as i32,
                                &mut opp_slot[base..base + V3_OBS_DIM],
                                &caches,
                            );
                            opi += 1;
                        }
                        if return_v2_opp_obs {
                            *caches_slot = caches.base;
                        }
                    } else {
                        for p in 0..num_agents {
                            env.phi_prev[p] = phi_next_arr[p];
                        }
                        env.write_v3_observation(learner_idx as i32, obs_slot, &post_caches);
                        let mut opi = 0usize;
                        for p in 0..num_agents {
                            if p == learner_idx {
                                continue;
                            }
                            let base = opi * V3_OBS_DIM;
                            env.write_v3_observation(
                                p as i32,
                                &mut opp_slot[base..base + V3_OBS_DIM],
                                &post_caches,
                            );
                            opi += 1;
                        }
                        if return_v2_opp_obs {
                            *caches_slot = post_caches.base;
                        }
                    }
                });
        });

        if let Some(v2_buf) = opp_obs_v2_out.as_mut() {
            let effective_learners: Vec<i64> = learner_idx_slice
                .iter()
                .zip(reset_slice.iter())
                .zip(done_out.iter())
                .map(
                    |((&learner, &reset), &done)| {
                        if auto_reset && done {
                            reset
                        } else {
                            learner
                        }
                    },
                )
                .collect();
            self.fill_v2_opp_obs_from_caches(py, &effective_learners, &caches_out, v2_buf);
        }

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(
            "obs",
            obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        dict.set_item(
            "opp_obs",
            opp_obs_out
                .into_pyarray(py)
                .reshape([num_envs, num_opps, V3_OBS_DIM])
                .unwrap(),
        )?;
        if let Some(v2_buf) = opp_obs_v2_out {
            dict.set_item(
                "opp_obs_v2",
                v2_buf
                    .into_pyarray(py)
                    .reshape([num_envs, num_opps, OBS_DIM])
                    .unwrap(),
            )?;
        }
        dict.set_item("reward", reward_out.into_pyarray(py))?;
        dict.set_item("done", done_out.clone().into_pyarray(py))?;
        dict.set_item("terminated", terminated_out.into_pyarray(py))?;
        dict.set_item("truncated", truncated_out.into_pyarray(py))?;
        dict.set_item("is_success", is_success_out.into_pyarray(py))?;
        dict.set_item(
            "terminal_obs",
            terminal_obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        self.finalize_step_dict(py, &dict, &metrics_out, &done_out)?;
        dict.set_item(
            "learner_metrics",
            metrics_out.into_pyarray(py).reshape([num_envs, 5]).unwrap(),
        )?;
        self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
        Ok(dict.into())
    }

    #[pyo3(signature = (learner_actions, opponent_actions, rust_rule_mask, learner_indices, agent_name, reset_learner_indices=None, return_v2_opp_obs=false))]
    pub fn step_compile_train_seated_with_mixed_rule_opponents<'py>(
        &mut self,
        py: Python<'py>,
        learner_actions: PyReadonlyArray3<f32>,
        opponent_actions: PyReadonlyArray4<f32>,
        rust_rule_mask: PyReadonlyArray2<bool>,
        learner_indices: PyReadonlyArray1<i64>,
        agent_name: &str,
        reset_learner_indices: Option<PyReadonlyArray1<i64>>,
        return_v2_opp_obs: bool,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        let learner_slice = learner_actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("learner_actions must be C-contiguous float32"))?;
        if learner_actions.shape() != [self.num_envs, V3_MAX_NORMAL_PLANETS, 3] {
            return Err(PyValueError::new_err(format!(
                "expected learner_actions shape ({}, {}, 3), got {:?}",
                self.num_envs,
                V3_MAX_NORMAL_PLANETS,
                learner_actions.shape()
            )));
        }
        let opp_slice = opponent_actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("opponent_actions must be C-contiguous float32"))?;
        let num_opps = self.num_agents - 1;
        if opponent_actions.shape() != [self.num_envs, num_opps, V3_MAX_NORMAL_PLANETS, 3] {
            return Err(PyValueError::new_err(format!(
                "expected opponent_actions shape ({}, {}, {}, 3), got {:?}",
                self.num_envs,
                num_opps,
                V3_MAX_NORMAL_PLANETS,
                opponent_actions.shape()
            )));
        }
        let rust_mask_slice = rust_rule_mask
            .as_slice()
            .map_err(|_| PyValueError::new_err("rust_rule_mask must be C-contiguous bool"))?;
        if rust_rule_mask.shape() != [self.num_envs, num_opps] {
            return Err(PyValueError::new_err(format!(
                "expected rust_rule_mask shape ({}, {}), got {:?}",
                self.num_envs,
                num_opps,
                rust_rule_mask.shape()
            )));
        }
        let learner_idx_slice = learner_indices.as_slice().map_err(|_| {
            PyValueError::new_err("learner_indices must be a C-contiguous int64 array")
        })?;
        if learner_idx_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("learner_indices length mismatch"));
        }
        let reset_vec: Vec<i64> = if let Some(arr) = reset_learner_indices {
            arr.as_slice()
                .map_err(|_| {
                    PyValueError::new_err(
                        "reset_learner_indices must be a C-contiguous int64 array",
                    )
                })?
                .to_vec()
        } else {
            learner_idx_slice.to_vec()
        };
        let reset_slice = reset_vec.as_slice();

        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let auto_reset = self.auto_reset;
        let shaping_scale = self.shaping_scale;
        let _anti_drizzle_lambda = self.anti_drizzle_lambda;
        let mut obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut opp_obs_out = vec![0.0f32; num_envs * num_opps * V3_OBS_DIM];
        let mut opp_obs_v2_out = if return_v2_opp_obs {
            Some(vec![0.0f32; num_envs * num_opps * OBS_DIM])
        } else {
            None
        };
        // Per-env post-step (or post-reset) V2 StepCaches, reused by the V2 obs
        // fill below to avoid recomputing compute_step_caches(). Only populated
        // when return_v2_opp_obs; empty() entries allocate no heap.
        let mut caches_out: Vec<StepCaches> = (0..num_envs).map(|_| StepCaches::empty()).collect();
        let mut reward_out = vec![0.0f32; num_envs];
        let mut done_out = vec![false; num_envs];
        let mut terminated_out = vec![false; num_envs];
        let mut truncated_out = vec![false; num_envs];
        let mut is_success_out = vec![false; num_envs];
        let mut terminal_obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut metrics_out = vec![0u32; num_envs * 5];
        let training_rule_agents = &self.training_rule_agents;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(self.board_specs.par_iter_mut())
                .enumerate()
                .zip(learner_slice.par_chunks(V3_ACTION_DIM))
                .zip(opp_slice.par_chunks(num_opps * V3_ACTION_DIM))
                .zip(rust_mask_slice.par_chunks(num_opps))
                .zip(obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(opp_obs_out.par_chunks_mut(num_opps * V3_OBS_DIM))
                .zip(reward_out.par_iter_mut())
                .zip(done_out.par_iter_mut())
                .zip(terminated_out.par_iter_mut())
                .zip(truncated_out.par_iter_mut())
                .zip(is_success_out.par_iter_mut())
                .zip(terminal_obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(metrics_out.par_chunks_mut(5))
                .zip(caches_out.par_iter_mut())
                .for_each(|item| {
                    let (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (
                                                        (
                                                            (
                                                                ((env_i, learner_nn), opp_nn),
                                                                rust_mask,
                                                            ),
                                                            obs_slot,
                                                        ),
                                                        opp_slot,
                                                    ),
                                                    rew_slot,
                                                ),
                                                done_slot,
                                            ),
                                            term_slot,
                                        ),
                                        trunc_slot,
                                    ),
                                    succ_slot,
                                ),
                                terminal_slot,
                            ),
                            metrics_slot,
                        ),
                        caches_slot,
                    ) = item;
                    let (env_idx, (env, board_spec)) = env_i;
                    let mut rule_agents = training_rule_agents[env_idx]
                        .lock()
                        .expect("training rule-agent mutex poisoned");
                    let learner_idx = learner_idx_slice[env_idx] as usize;
                    let reset_learner_idx = reset_slice[env_idx] as usize;
                    let pre_caches = env.compute_v3_step_caches(board_spec);
                    let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                    for p in 0..num_agents {
                        for a in 0..MAX_ACTIONS {
                            action_bufs[p][a * 3] = -1.0;
                        }
                    }
                    let learner_invalid = env.compile_v3_action_row_with_caches(
                        learner_idx as i32,
                        learner_nn,
                        &mut action_bufs[learner_idx],
                        &pre_caches,
                    );
                    let mut opi = 0usize;
                    for p in 0..num_agents {
                        if p == learner_idx {
                            continue;
                        }
                        if rust_mask[opi] {
                            let moves = rule_agents.get_or_insert(p, agent_name).act(
                                env,
                                p as i32,
                                &pre_caches.base,
                            );
                            for (slot, (src_id, angle, ships)) in
                                moves.into_iter().take(MAX_ACTIONS).enumerate()
                            {
                                action_bufs[p][slot * 3] = src_id as f64;
                                action_bufs[p][slot * 3 + 1] =
                                    crate::rule_agents::canonicalize_action_angle(env, p, angle);
                                action_bufs[p][slot * 3 + 2] = ships;
                            }
                        } else {
                            let base = opi * V3_ACTION_DIM;
                            env.compile_v3_action_row_with_caches(
                                p as i32,
                                &opp_nn[base..base + V3_ACTION_DIM],
                                &mut action_bufs[p],
                                &pre_caches,
                            );
                        }
                        opi += 1;
                    }
                    for p in 0..num_agents {
                        env.append_v3_comet_evacuations(p, &mut action_bufs[p]);
                    }
                    let mut action_refs: [&[f64]; 4] = [&[]; 4];
                    for p in 0..num_agents {
                        action_refs[p] = &action_bufs[p][..];
                    }
                    let learner_launches = (0..V3_MAX_NORMAL_PLANETS)
                        .filter(|src_slot| learner_nn[src_slot * 3] > 0.5)
                        .count() as u32;
                    let learner_no_op = if learner_launches == 0 { 1 } else { 0 };
                    let pre_owners = snapshot_planet_owners(env);
                    let phi_prev = env.phi_prev[learner_idx];
                    env.step(&action_refs[..num_agents]);
                    if env.done {
                        rule_agents.reset_all();
                    }
                    let post_caches = env.compute_v3_step_caches(board_spec);
                    if env.done {
                        env.write_v3_observation(learner_idx as i32, terminal_slot, &post_caches);
                    }
                    let (captures, losses, captured_production, lost_production) =
                        count_owner_changes(&pre_owners, env, learner_idx as i32);
                    metrics_slot[0] = learner_invalid;
                    metrics_slot[1] = learner_no_op;
                    metrics_slot[2] = learner_launches;
                    metrics_slot[3] = captures;
                    metrics_slot[4] = losses;
                    let mut phi_next_arr = [0.0_f64; 4];
                    for p in 0..num_agents {
                        phi_next_arr[p] = env.potential_with_caches(p as i32, &post_caches.base);
                    }
                    let phi_next = phi_next_arr[learner_idx];
                    let terminal = if env.done {
                        env.rewards[learner_idx]
                    } else {
                        0.0
                    };
                    *rew_slot = assemble_v3_reward(
                        num_agents,
                        terminal,
                        phi_prev,
                        phi_next,
                        learner_invalid,
                        captures,
                        losses,
                        captured_production,
                        lost_production,
                        shaping_scale,
                        _anti_drizzle_lambda,
                        post_caches.base.drizzle_weight_per[learner_idx],
                    );
                    *done_slot = env.done;
                    *trunc_slot = false;
                    *term_slot = env.done;
                    *succ_slot = env.done && env.unique_score_winner() == Some(learner_idx);
                    if auto_reset && env.done {
                        env.reset();
                        *board_spec = env.compute_board_spec_v3();
                        let caches = env.compute_v3_step_caches(board_spec);
                        env.write_v3_observation(reset_learner_idx as i32, obs_slot, &caches);
                        let mut opi = 0usize;
                        for p in 0..num_agents {
                            if p == reset_learner_idx {
                                continue;
                            }
                            let base = opi * V3_OBS_DIM;
                            env.write_v3_observation(
                                p as i32,
                                &mut opp_slot[base..base + V3_OBS_DIM],
                                &caches,
                            );
                            opi += 1;
                        }
                        if return_v2_opp_obs {
                            *caches_slot = caches.base;
                        }
                    } else {
                        for p in 0..num_agents {
                            env.phi_prev[p] = phi_next_arr[p];
                        }
                        env.write_v3_observation(learner_idx as i32, obs_slot, &post_caches);
                        let mut opi = 0usize;
                        for p in 0..num_agents {
                            if p == learner_idx {
                                continue;
                            }
                            let base = opi * V3_OBS_DIM;
                            env.write_v3_observation(
                                p as i32,
                                &mut opp_slot[base..base + V3_OBS_DIM],
                                &post_caches,
                            );
                            opi += 1;
                        }
                        if return_v2_opp_obs {
                            *caches_slot = post_caches.base;
                        }
                    }
                });
        });

        if let Some(v2_buf) = opp_obs_v2_out.as_mut() {
            let effective_learners: Vec<i64> = learner_idx_slice
                .iter()
                .zip(reset_slice.iter())
                .zip(done_out.iter())
                .map(
                    |((&learner, &reset), &done)| {
                        if auto_reset && done {
                            reset
                        } else {
                            learner
                        }
                    },
                )
                .collect();
            self.fill_v2_opp_obs_from_caches(py, &effective_learners, &caches_out, v2_buf);
        }

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(
            "obs",
            obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        dict.set_item(
            "opp_obs",
            opp_obs_out
                .into_pyarray(py)
                .reshape([num_envs, num_opps, V3_OBS_DIM])
                .unwrap(),
        )?;
        if let Some(v2_buf) = opp_obs_v2_out {
            dict.set_item(
                "opp_obs_v2",
                v2_buf
                    .into_pyarray(py)
                    .reshape([num_envs, num_opps, OBS_DIM])
                    .unwrap(),
            )?;
        }
        dict.set_item("reward", reward_out.into_pyarray(py))?;
        dict.set_item("done", done_out.clone().into_pyarray(py))?;
        dict.set_item("terminated", terminated_out.into_pyarray(py))?;
        dict.set_item("truncated", truncated_out.into_pyarray(py))?;
        dict.set_item("is_success", is_success_out.into_pyarray(py))?;
        dict.set_item(
            "terminal_obs",
            terminal_obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        self.finalize_step_dict(py, &dict, &metrics_out, &done_out)?;
        dict.set_item(
            "learner_metrics",
            metrics_out.into_pyarray(py).reshape([num_envs, 5]).unwrap(),
        )?;
        self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
        Ok(dict.into())
    }

    #[pyo3(signature = (learner_actions, opponent_actions, rule_name_indices, learner_indices, rule_names, reset_learner_indices=None, return_v2_opp_obs=false))]
    pub fn step_compile_train_seated_with_multi_rule_opponents<'py>(
        &mut self,
        py: Python<'py>,
        learner_actions: PyReadonlyArray3<f32>,
        opponent_actions: PyReadonlyArray4<f32>,
        rule_name_indices: PyReadonlyArray2<i32>,
        learner_indices: PyReadonlyArray1<i64>,
        rule_names: Vec<String>,
        reset_learner_indices: Option<PyReadonlyArray1<i64>>,
        return_v2_opp_obs: bool,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        let learner_slice = learner_actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("learner_actions must be C-contiguous float32"))?;
        if learner_actions.shape() != [self.num_envs, V3_MAX_NORMAL_PLANETS, 3] {
            return Err(PyValueError::new_err(format!(
                "expected learner_actions shape ({}, {}, 3), got {:?}",
                self.num_envs,
                V3_MAX_NORMAL_PLANETS,
                learner_actions.shape()
            )));
        }
        let opp_slice = opponent_actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("opponent_actions must be C-contiguous float32"))?;
        let num_opps = self.num_agents - 1;
        if opponent_actions.shape() != [self.num_envs, num_opps, V3_MAX_NORMAL_PLANETS, 3] {
            return Err(PyValueError::new_err(format!(
                "expected opponent_actions shape ({}, {}, {}, 3), got {:?}",
                self.num_envs,
                num_opps,
                V3_MAX_NORMAL_PLANETS,
                opponent_actions.shape()
            )));
        }
        let rule_idx_slice = rule_name_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("rule_name_indices must be C-contiguous int32"))?;
        if rule_name_indices.shape() != [self.num_envs, num_opps] {
            return Err(PyValueError::new_err(format!(
                "expected rule_name_indices shape ({}, {}), got {:?}",
                self.num_envs,
                num_opps,
                rule_name_indices.shape()
            )));
        }
        let learner_idx_slice = learner_indices.as_slice().map_err(|_| {
            PyValueError::new_err("learner_indices must be a C-contiguous int64 array")
        })?;
        if learner_idx_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("learner_indices length mismatch"));
        }
        let reset_vec: Vec<i64> = if let Some(arr) = reset_learner_indices {
            arr.as_slice()
                .map_err(|_| {
                    PyValueError::new_err(
                        "reset_learner_indices must be a C-contiguous int64 array",
                    )
                })?
                .to_vec()
        } else {
            learner_idx_slice.to_vec()
        };
        let reset_slice = reset_vec.as_slice();
        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let auto_reset = self.auto_reset;
        let shaping_scale = self.shaping_scale;
        let _anti_drizzle_lambda = self.anti_drizzle_lambda;
        let mut obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut opp_obs_out = vec![0.0f32; num_envs * num_opps * V3_OBS_DIM];
        let mut opp_obs_v2_out = if return_v2_opp_obs {
            Some(vec![0.0f32; num_envs * num_opps * OBS_DIM])
        } else {
            None
        };
        // Per-env post-step (or post-reset) V2 StepCaches, reused by the V2 obs
        // fill below to avoid recomputing compute_step_caches(). Only populated
        // when return_v2_opp_obs; empty() entries allocate no heap.
        let mut caches_out: Vec<StepCaches> = (0..num_envs).map(|_| StepCaches::empty()).collect();
        let mut reward_out = vec![0.0f32; num_envs];
        let mut done_out = vec![false; num_envs];
        let mut terminated_out = vec![false; num_envs];
        let mut truncated_out = vec![false; num_envs];
        let mut is_success_out = vec![false; num_envs];
        let mut terminal_obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut metrics_out = vec![0u32; num_envs * 5];
        let training_rule_agents = &self.training_rule_agents;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(self.board_specs.par_iter_mut())
                .enumerate()
                .zip(learner_slice.par_chunks(V3_ACTION_DIM))
                .zip(opp_slice.par_chunks(num_opps * V3_ACTION_DIM))
                .zip(rule_idx_slice.par_chunks(num_opps))
                .zip(obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(opp_obs_out.par_chunks_mut(num_opps * V3_OBS_DIM))
                .zip(reward_out.par_iter_mut())
                .zip(done_out.par_iter_mut())
                .zip(terminated_out.par_iter_mut())
                .zip(truncated_out.par_iter_mut())
                .zip(is_success_out.par_iter_mut())
                .zip(terminal_obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(metrics_out.par_chunks_mut(5))
                .zip(caches_out.par_iter_mut())
                .for_each(|item| {
                    let (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (
                                                        (
                                                            (
                                                                ((env_i, learner_nn), opp_nn),
                                                                rule_idx,
                                                            ),
                                                            obs_slot,
                                                        ),
                                                        opp_slot,
                                                    ),
                                                    rew_slot,
                                                ),
                                                done_slot,
                                            ),
                                            term_slot,
                                        ),
                                        trunc_slot,
                                    ),
                                    succ_slot,
                                ),
                                terminal_slot,
                            ),
                            metrics_slot,
                        ),
                        caches_slot,
                    ) = item;
                    let (env_idx, (env, board_spec)) = env_i;
                    let mut rule_agents = training_rule_agents[env_idx]
                        .lock()
                        .expect("training rule-agent mutex poisoned");
                    let learner_idx = learner_idx_slice[env_idx] as usize;
                    let reset_learner_idx = reset_slice[env_idx] as usize;
                    let pre_caches = env.compute_v3_step_caches(board_spec);
                    let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                    for p in 0..num_agents {
                        for a in 0..MAX_ACTIONS {
                            action_bufs[p][a * 3] = -1.0;
                        }
                    }
                    let learner_invalid = env.compile_v3_action_row_with_caches(
                        learner_idx as i32,
                        learner_nn,
                        &mut action_bufs[learner_idx],
                        &pre_caches,
                    );
                    let mut opi = 0usize;
                    for p in 0..num_agents {
                        if p == learner_idx {
                            continue;
                        }
                        let ri = rule_idx[opi];
                        if ri >= 0 && (ri as usize) < rule_names.len() {
                            let name = &rule_names[ri as usize];
                            let moves = rule_agents.get_or_insert(p, name).act(
                                env,
                                p as i32,
                                &pre_caches.base,
                            );
                            for (slot, (src_id, angle, ships)) in
                                moves.into_iter().take(MAX_ACTIONS).enumerate()
                            {
                                action_bufs[p][slot * 3] = src_id as f64;
                                action_bufs[p][slot * 3 + 1] =
                                    crate::rule_agents::canonicalize_action_angle(env, p, angle);
                                action_bufs[p][slot * 3 + 2] = ships;
                            }
                        } else if ri == -2 {
                            // V2 NN format — compile directly using V3 caches
                            let base = opi * V3_ACTION_DIM;
                            env.compile_v2_nn_row_as_v3_with_caches(
                                p as i32,
                                &opp_nn[base..base + V3_ACTION_DIM],
                                &mut action_bufs[p],
                                &pre_caches,
                            );
                        } else {
                            let base = opi * V3_ACTION_DIM;
                            env.compile_v3_action_row_with_caches(
                                p as i32,
                                &opp_nn[base..base + V3_ACTION_DIM],
                                &mut action_bufs[p],
                                &pre_caches,
                            );
                        }
                        opi += 1;
                    }
                    for p in 0..num_agents {
                        env.append_v3_comet_evacuations(p, &mut action_bufs[p]);
                    }
                    let mut action_refs: [&[f64]; 4] = [&[]; 4];
                    for p in 0..num_agents {
                        action_refs[p] = &action_bufs[p][..];
                    }
                    let learner_launches = (0..V3_MAX_NORMAL_PLANETS)
                        .filter(|src_slot| learner_nn[src_slot * 3] > 0.5)
                        .count() as u32;
                    let learner_no_op = if learner_launches == 0 { 1 } else { 0 };
                    let pre_owners = snapshot_planet_owners(env);
                    let phi_prev = env.phi_prev[learner_idx];
                    env.step(&action_refs[..num_agents]);
                    if env.done {
                        rule_agents.reset_all();
                    }
                    let post_caches = env.compute_v3_step_caches(board_spec);
                    if env.done {
                        env.write_v3_observation(learner_idx as i32, terminal_slot, &post_caches);
                    }
                    let (captures, losses, captured_production, lost_production) =
                        count_owner_changes(&pre_owners, env, learner_idx as i32);
                    metrics_slot[0] = learner_invalid;
                    metrics_slot[1] = learner_no_op;
                    metrics_slot[2] = learner_launches;
                    metrics_slot[3] = captures;
                    metrics_slot[4] = losses;
                    let mut phi_next_arr = [0.0_f64; 4];
                    for p in 0..num_agents {
                        phi_next_arr[p] = env.potential_with_caches(p as i32, &post_caches.base);
                    }
                    let phi_next = phi_next_arr[learner_idx];
                    let terminal = if env.done {
                        env.rewards[learner_idx]
                    } else {
                        0.0
                    };
                    *rew_slot = assemble_v3_reward(
                        num_agents,
                        terminal,
                        phi_prev,
                        phi_next,
                        learner_invalid,
                        captures,
                        losses,
                        captured_production,
                        lost_production,
                        shaping_scale,
                        _anti_drizzle_lambda,
                        post_caches.base.drizzle_weight_per[learner_idx],
                    );
                    *done_slot = env.done;
                    *trunc_slot = false;
                    *term_slot = env.done;
                    *succ_slot = env.done && env.unique_score_winner() == Some(learner_idx);
                    if auto_reset && env.done {
                        env.reset();
                        *board_spec = env.compute_board_spec_v3();
                        let caches = env.compute_v3_step_caches(board_spec);
                        env.write_v3_observation(reset_learner_idx as i32, obs_slot, &caches);
                        let mut opi = 0usize;
                        for p in 0..num_agents {
                            if p == reset_learner_idx {
                                continue;
                            }
                            let base = opi * V3_OBS_DIM;
                            env.write_v3_observation(
                                p as i32,
                                &mut opp_slot[base..base + V3_OBS_DIM],
                                &caches,
                            );
                            opi += 1;
                        }
                        if return_v2_opp_obs {
                            *caches_slot = caches.base;
                        }
                    } else {
                        for p in 0..num_agents {
                            env.phi_prev[p] = phi_next_arr[p];
                        }
                        env.write_v3_observation(learner_idx as i32, obs_slot, &post_caches);
                        let mut opi = 0usize;
                        for p in 0..num_agents {
                            if p == learner_idx {
                                continue;
                            }
                            let base = opi * V3_OBS_DIM;
                            env.write_v3_observation(
                                p as i32,
                                &mut opp_slot[base..base + V3_OBS_DIM],
                                &post_caches,
                            );
                            opi += 1;
                        }
                        if return_v2_opp_obs {
                            *caches_slot = post_caches.base;
                        }
                    }
                });
        });

        if let Some(v2_buf) = opp_obs_v2_out.as_mut() {
            let effective_learners: Vec<i64> = learner_idx_slice
                .iter()
                .zip(reset_slice.iter())
                .zip(done_out.iter())
                .map(|((&learner, &reset), &done)| if auto_reset && done { reset } else { learner })
                .collect();
            self.fill_v2_opp_obs_from_caches(py, &effective_learners, &caches_out, v2_buf);
        }

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(
            "obs",
            obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        dict.set_item(
            "opp_obs",
            opp_obs_out
                .into_pyarray(py)
                .reshape([num_envs, num_opps, V3_OBS_DIM])
                .unwrap(),
        )?;
        if let Some(v2_buf) = opp_obs_v2_out {
            dict.set_item(
                "opp_obs_v2",
                v2_buf
                    .into_pyarray(py)
                    .reshape([num_envs, num_opps, OBS_DIM])
                    .unwrap(),
            )?;
        }
        dict.set_item("reward", reward_out.into_pyarray(py))?;
        dict.set_item("done", done_out.clone().into_pyarray(py))?;
        dict.set_item("terminated", terminated_out.into_pyarray(py))?;
        dict.set_item("truncated", truncated_out.into_pyarray(py))?;
        dict.set_item("is_success", is_success_out.into_pyarray(py))?;
        dict.set_item(
            "terminal_obs",
            terminal_obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        self.finalize_step_dict(py, &dict, &metrics_out, &done_out)?;
        dict.set_item(
            "learner_metrics",
            metrics_out.into_pyarray(py).reshape([num_envs, 5]).unwrap(),
        )?;
        self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
        Ok(dict.into())
    }

    pub fn debug_observation(
        &self,
        py: Python<'_>,
        idx: usize,
        player_id: usize,
    ) -> PyResult<Py<PyArray1<f32>>> {
        let env = self
            .envs
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        if player_id >= env.num_agents {
            return Err(PyValueError::new_err("player_id out of range"));
        }
        let caches = env.compute_v3_step_caches(&self.board_specs[idx]);
        let mut obs = vec![0.0f32; V3_OBS_DIM];
        env.write_v3_observation(player_id as i32, &mut obs, &caches);
        Ok(obs.into_pyarray(py).to_owned().into())
    }

    /// All seats' V3 observations for one env in a single cache computation.
    /// Returns `(num_agents, V3_OBS_DIM)`. Each row equals
    /// `debug_observation(idx, seat)` exactly, but the (player-agnostic) step
    /// caches are computed once instead of once per seat.
    pub fn debug_all_v3_observations<'py>(
        &self,
        py: Python<'py>,
        idx: usize,
    ) -> PyResult<pyo3::Bound<'py, PyArray2<f32>>> {
        let env = self
            .envs
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        let na = env.num_agents;
        let caches = env.compute_v3_step_caches(&self.board_specs[idx]);
        let mut obs = vec![0.0f32; na * V3_OBS_DIM];
        for p in 0..na {
            env.write_v3_observation(
                p as i32,
                &mut obs[p * V3_OBS_DIM..(p + 1) * V3_OBS_DIM],
                &caches,
            );
        }
        Ok(obs.into_pyarray(py).reshape([na, V3_OBS_DIM]).unwrap())
    }

    pub fn debug_observation_v2_backed(
        &self,
        py: Python<'_>,
        idx: usize,
        player_id: usize,
    ) -> PyResult<Py<PyArray1<f32>>> {
        let env = self
            .envs
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        if player_id >= env.num_agents {
            return Err(PyValueError::new_err("player_id out of range"));
        }
        let caches = env.compute_v3_step_caches(&self.board_specs[idx]);
        let mut obs = vec![0.0f32; V3_OBS_DIM];
        env.write_v3_observation_v2_backed(player_id as i32, &mut obs, &caches);
        Ok(obs.into_pyarray(py).to_owned().into())
    }

    pub fn debug_observation_v2(
        &self,
        py: Python<'_>,
        idx: usize,
        player_id: usize,
    ) -> PyResult<Py<PyArray1<f32>>> {
        let env = self
            .envs
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        if player_id >= env.num_agents {
            return Err(PyValueError::new_err("player_id out of range"));
        }
        let caches = env.compute_step_caches();
        let mut obs = vec![0.0f32; OBS_DIM];
        env.write_normalized_observation_with_caches(player_id as i32, &mut obs, &caches);
        Ok(obs.into_pyarray(py).to_owned().into())
    }

    pub fn debug_observations_v2<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<pyo3::Bound<'py, PyArray3<f32>>> {
        let mut obs = vec![0.0f32; self.num_envs * self.num_agents * OBS_DIM];
        self.fill_current_all_v2_obs(py, &mut obs);
        Ok(obs
            .into_pyarray(py)
            .reshape([self.num_envs, self.num_agents, OBS_DIM])
            .unwrap())
    }

    /// Compile one dense V3 NN action row `(V3_MAX_NORMAL_PLANETS, 3)` to
    /// Kaggle-format moves using the exact training/runtime compiler.
    pub fn debug_compile_v3_action_row(
        &self,
        py: Python<'_>,
        idx: usize,
        player_id: usize,
        nn_row: PyReadonlyArray2<f32>,
    ) -> PyResult<PyObject> {
        let env = self
            .envs
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        if player_id >= env.num_agents {
            return Err(PyValueError::new_err("player_id out of range"));
        }
        let shape = nn_row.shape();
        if shape.len() != 2 || shape[0] != V3_MAX_NORMAL_PLANETS || shape[1] != 3 {
            return Err(PyValueError::new_err(format!(
                "nn_row must be ({}, 3) float32, got {:?}",
                V3_MAX_NORMAL_PLANETS, shape
            )));
        }
        let nn_row = match nn_row.as_slice() {
            Ok(s) => s,
            Err(_) => {
                return Err(PyValueError::new_err(
                    "nn_row must be a C-contiguous float32 array",
                ));
            }
        };

        let caches = env.compute_v3_step_caches(&self.board_specs[idx]);
        let mut out_buf = [0.0f64; ACTION_DIM];
        env.compile_v3_action_row_with_caches(player_id as i32, nn_row, &mut out_buf, &caches);
        env.append_v3_comet_evacuations(player_id, &mut out_buf);

        let moves = PyList::empty(py);
        for chunk in out_buf.chunks_exact(3) {
            if chunk[0] < 0.0 || chunk[2] <= 0.0 {
                continue;
            }
            moves.append(PyTuple::new(
                py,
                &[
                    (chunk[0] as usize).into_py(py),
                    chunk[1].into_py(py),
                    (chunk[2] as i64).into_py(py),
                ],
            )?)?;
        }
        Ok(moves.into())
    }

    #[pyo3(signature = (iters=1000, env_idx=0, player_id=0))]
    pub fn debug_bench_v3_components(
        &mut self,
        py: Python<'_>,
        iters: usize,
        env_idx: usize,
        player_id: usize,
    ) -> PyResult<PyObject> {
        let env = self
            .envs
            .get_mut(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        if player_id >= env.num_agents {
            return Err(PyValueError::new_err("player_id out of range"));
        }
        let board_spec = self
            .board_specs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        let mut obs = vec![0.0f32; V3_OBS_DIM];
        let nn = vec![0.0f32; V3_ACTION_DIM];
        let mut action_buf = vec![0.0f64; ACTION_DIM];
        let mut random_buf = vec![0.0f32; V3_ACTION_DIM];

        let mut profile_totals = V3CacheProfile::default();
        let cache_start = std::time::Instant::now();
        for _ in 0..iters {
            let mut profile = V3CacheProfile::default();
            let _ = env.compute_v3_step_caches_with_profile(
                board_spec,
                [true, true, true, true],
                &mut profile,
            );
            profile_totals.base_ns += profile.base_ns;
            profile_totals.partition_ns += profile.partition_ns;
            profile_totals.aggregate_ns += profile.aggregate_ns;
            profile_totals.centroid_ns += profile.centroid_ns;
            profile_totals.feature_matrix_ns += profile.feature_matrix_ns;
            profile_totals.threat_cache_ns += profile.threat_cache_ns;
            profile_totals.global_threat_ns += profile.global_threat_ns;
            profile_totals.pair_pressure_ns += profile.pair_pressure_ns;
            profile_totals.quadrant_summary_ns += profile.quadrant_summary_ns;
            profile_totals.expansion_ns += profile.expansion_ns;
            profile_totals.expansion_route_solves += profile.expansion_route_solves;
            profile_totals.expansion_sort_comparisons += profile.expansion_sort_comparisons;
            profile_totals.sqrt_calls_est += profile.sqrt_calls_est;
            profile_totals.ln_calls_est += profile.ln_calls_est;
            profile_totals.powf_calls_est += profile.powf_calls_est;
            profile_totals.atan2_calls_est += profile.atan2_calls_est;
            profile_totals.sincos_calls_est += profile.sincos_calls_est;
            profile_totals.planet_pair_scans_est += profile.planet_pair_scans_est;
            profile_totals.fleet_scans_est += profile.fleet_scans_est;
        }
        let cache_ns = cache_start.elapsed().as_nanos() as u64;

        let cache_no_exp_start = std::time::Instant::now();
        for _ in 0..iters {
            let _ = env.compute_v3_step_caches_no_expansions(board_spec);
        }
        let cache_no_exp_ns = cache_no_exp_start.elapsed().as_nanos() as u64;

        let cache_for_player_start = std::time::Instant::now();
        for _ in 0..iters {
            let _ = env.compute_v3_step_caches_for_player(board_spec, player_id);
        }
        let cache_for_player_ns = cache_for_player_start.elapsed().as_nanos() as u64;

        let caches = env.compute_v3_step_caches(board_spec);
        let snapshot_fleet_count = env.fleets.len();
        let snapshot_planet_count = env.planets.len();
        let snapshot_comet_count = env.planets.iter().filter(|p| p.is_comet).count();
        let snapshot_step_count = env.step_count;
        let snapshot_active_player_count = (0..env.num_agents.min(4))
            .filter(|&p| caches.owned_planets[p] > 0 || caches.fleet_count[p] > 0)
            .count();
        let snapshot_avg_owned_planets = (0..env.num_agents.min(4))
            .map(|p| caches.owned_planets[p] as f64)
            .sum::<f64>()
            / env.num_agents.max(1) as f64;
        let snapshot_expansion_candidate_count = caches
            .expansion_candidates
            .iter()
            .map(|c| c.len())
            .sum::<usize>();
        let obs_start = std::time::Instant::now();
        for _ in 0..iters {
            env.write_v3_observation(player_id as i32, &mut obs, &caches);
        }
        let obs_ns = obs_start.elapsed().as_nanos() as u64;

        let legacy_obs_start = std::time::Instant::now();
        for _ in 0..iters {
            env.write_v3_observation_v2_backed(player_id as i32, &mut obs, &caches);
        }
        let legacy_obs_ns = legacy_obs_start.elapsed().as_nanos() as u64;

        let compile_start = std::time::Instant::now();
        for _ in 0..iters {
            env.compile_v3_action_row_with_caches(player_id as i32, &nn, &mut action_buf, &caches);
        }
        let compile_ns = compile_start.elapsed().as_nanos() as u64;

        let random_start = std::time::Instant::now();
        for _ in 0..iters {
            env.fill_random_v3_opp_actions_with_caches(player_id as i32, &mut random_buf, &caches);
        }
        let random_ns = random_start.elapsed().as_nanos() as u64;

        let noop_actions = [[0.0_f64; ACTION_DIM]; 4];
        let mut action_refs: [&[f64]; 4] = [&[]; 4];
        for p in 0..env.num_agents.min(4) {
            action_refs[p] = &noop_actions[p][..];
        }
        let step_start = std::time::Instant::now();
        for _ in 0..iters {
            if env.done {
                env.reset();
            }
            env.step(&action_refs[..env.num_agents.min(4)]);
        }
        let step_ns = step_start.elapsed().as_nanos() as u64;

        if let Some(spec) = self.board_specs.get_mut(env_idx) {
            *spec = env.compute_board_spec_v3();
        }
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("iters", iters)?;
        dict.set_item("compute_v3_step_caches_ns", cache_ns)?;
        dict.set_item("cache_base_ns", profile_totals.base_ns)?;
        dict.set_item("cache_partition_ns", profile_totals.partition_ns)?;
        dict.set_item("cache_aggregate_ns", profile_totals.aggregate_ns)?;
        dict.set_item("cache_centroid_ns", profile_totals.centroid_ns)?;
        dict.set_item("cache_feature_matrix_ns", profile_totals.feature_matrix_ns)?;
        dict.set_item("cache_threat_cache_ns", profile_totals.threat_cache_ns)?;
        dict.set_item("cache_global_threat_ns", profile_totals.global_threat_ns)?;
        dict.set_item("cache_pair_pressure_ns", profile_totals.pair_pressure_ns)?;
        dict.set_item(
            "cache_quadrant_summary_ns",
            profile_totals.quadrant_summary_ns,
        )?;
        dict.set_item("cache_expansion_ns", profile_totals.expansion_ns)?;
        dict.set_item("math_sqrt_calls_est", profile_totals.sqrt_calls_est)?;
        dict.set_item("math_ln_calls_est", profile_totals.ln_calls_est)?;
        dict.set_item("math_powf_calls_est", profile_totals.powf_calls_est)?;
        dict.set_item("math_atan2_calls_est", profile_totals.atan2_calls_est)?;
        dict.set_item("math_sincos_calls_est", profile_totals.sincos_calls_est)?;
        dict.set_item(
            "planet_pair_scans_est",
            profile_totals.planet_pair_scans_est,
        )?;
        dict.set_item("fleet_scans_est", profile_totals.fleet_scans_est)?;
        dict.set_item(
            "expansion_route_solves",
            profile_totals.expansion_route_solves,
        )?;
        dict.set_item(
            "expansion_sort_comparisons",
            profile_totals.expansion_sort_comparisons,
        )?;
        dict.set_item("compute_v3_step_caches_no_expansions_ns", cache_no_exp_ns)?;
        dict.set_item("compute_v3_step_caches_for_player_ns", cache_for_player_ns)?;
        dict.set_item(
            "compute_v3_expansions_all_est_ns",
            cache_ns.saturating_sub(cache_no_exp_ns),
        )?;
        dict.set_item(
            "compute_v3_expansions_one_est_ns",
            cache_for_player_ns.saturating_sub(cache_no_exp_ns),
        )?;
        dict.set_item("write_v3_observation_ns", obs_ns)?;
        dict.set_item("write_v3_observation_v2_backed_ns", legacy_obs_ns)?;
        dict.set_item("write_v3_observation_total_ns", obs_ns)?;
        dict.set_item("compile_v3_action_row_ns", compile_ns)?;
        dict.set_item("fill_random_v3_opp_actions_ns", random_ns)?;
        dict.set_item("env_step_noop_ns", step_ns)?;
        dict.set_item("fleet_count", snapshot_fleet_count)?;
        dict.set_item("planet_count", snapshot_planet_count)?;
        dict.set_item("comet_count", snapshot_comet_count)?;
        dict.set_item("active_player_count", snapshot_active_player_count)?;
        dict.set_item("avg_owned_planets", snapshot_avg_owned_planets)?;
        dict.set_item("step_count", snapshot_step_count)?;
        dict.set_item(
            "expansion_candidate_count",
            snapshot_expansion_candidate_count,
        )?;
        Ok(dict.into())
    }

    pub fn debug_v3_threat_cache_parity(
        &self,
        py: Python<'_>,
        env_idx: usize,
    ) -> PyResult<PyObject> {
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        let board_spec = self
            .board_specs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        let (max_abs, checked) = env.debug_v3_threat_cache_parity(board_spec);
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("max_abs", max_abs)?;
        dict.set_item("checked", checked)?;
        Ok(dict.into())
    }

    #[pyo3(signature = (agent_name, iters=1000, env_idx=0, player_id=0))]
    pub fn debug_bench_v3_rule_agent(
        &mut self,
        py: Python<'_>,
        agent_name: &str,
        iters: usize,
        env_idx: usize,
        player_id: usize,
    ) -> PyResult<PyObject> {
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        if player_id >= env.num_agents {
            return Err(PyValueError::new_err("player_id out of range"));
        }
        let mut rule_agent = crate::rule_agents::get_rule_agent(agent_name);
        let caches = env.compute_step_caches();
        let start = std::time::Instant::now();
        let mut total_actions = 0usize;
        let mut actions = Vec::with_capacity(MAX_ACTIONS);
        for _ in 0..iters {
            rule_agent.act_into(env, player_id as i32, &caches, &mut actions);
            total_actions += actions.len();
        }
        let ns = start.elapsed().as_nanos() as u64;
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("agent", agent_name)?;
        dict.set_item("iters", iters)?;
        dict.set_item("rule_agent_act_ns", ns)?;
        dict.set_item("total_actions", total_actions)?;
        dict.set_item("fleet_count", env.fleets.len())?;
        dict.set_item("planet_count", env.planets.len())?;
        dict.set_item(
            "comet_count",
            env.planets.iter().filter(|p| p.is_comet).count(),
        )?;
        dict.set_item("step_count", env.step_count)?;
        Ok(dict.into())
    }

    pub fn debug_training_rule_agent_stats(
        &self,
        py: Python<'_>,
        env_idx: usize,
    ) -> PyResult<PyObject> {
        if env_idx >= self.num_envs {
            return Err(PyIndexError::new_err("env index out of range"));
        }
        let store = self.training_rule_agents[env_idx]
            .lock()
            .map_err(|_| PyValueError::new_err("training rule-agent mutex poisoned"))?;
        let mut rows: Vec<_> = store.agents.iter().collect();
        rows.sort_by(|((seat_a, name_a), _), ((seat_b, name_b), _)| {
            seat_a.cmp(seat_b).then_with(|| name_a.cmp(name_b))
        });
        let out = PyList::empty(py);
        for ((seat, name), agent) in rows {
            let row = PyDict::new(py);
            row.set_item("seat", *seat)?;
            row.set_item("name", name)?;
            row.set_item("act_calls", agent.act_calls)?;
            row.set_item("reset_calls", agent.reset_calls)?;
            out.append(row)?;
        }
        Ok(out.into())
    }

    #[pyo3(signature = (learner_actions, learner_indices, reset_learner_indices=None, return_opp_obs=true))]
    pub fn step_compile_train_seated_with_noop_opponents<'py>(
        &mut self,
        py: Python<'py>,
        learner_actions: PyReadonlyArray3<f32>,
        learner_indices: PyReadonlyArray1<i64>,
        reset_learner_indices: Option<PyReadonlyArray1<i64>>,
        return_opp_obs: bool,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        let nn_slice = learner_actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("learner_actions must be C-contiguous float32"))?;
        let shape = learner_actions.shape();
        if shape != [self.num_envs, V3_MAX_NORMAL_PLANETS, 3] {
            return Err(PyValueError::new_err(format!(
                "expected learner_actions shape ({}, {}, 3), got {:?}",
                self.num_envs, V3_MAX_NORMAL_PLANETS, shape
            )));
        }
        let learner_slice = learner_indices.as_slice().map_err(|_| {
            PyValueError::new_err("learner_indices must be a C-contiguous int64 array")
        })?;
        if learner_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("learner_indices length mismatch"));
        }
        let reset_vec: Vec<i64> = if let Some(arr) = reset_learner_indices {
            arr.as_slice()
                .map_err(|_| {
                    PyValueError::new_err(
                        "reset_learner_indices must be a C-contiguous int64 array",
                    )
                })?
                .to_vec()
        } else {
            learner_slice.to_vec()
        };
        let reset_slice = reset_vec.as_slice();

        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;
        let auto_reset = self.auto_reset;
        let shaping_scale = self.shaping_scale;
        let _anti_drizzle_lambda = self.anti_drizzle_lambda;
        let opp_chunk_len = if return_opp_obs {
            num_opps * V3_OBS_DIM
        } else {
            1
        };

        let mut obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut opp_obs_out = vec![0.0f32; num_envs * opp_chunk_len];
        let mut reward_out = vec![0.0f32; num_envs];
        let mut done_out = vec![false; num_envs];
        let mut terminated_out = vec![false; num_envs];
        let mut truncated_out = vec![false; num_envs];
        let mut is_success_out = vec![false; num_envs];
        let mut terminal_obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut metrics_out = vec![0u32; num_envs * 5];

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(self.board_specs.par_iter_mut())
                .enumerate()
                .zip(nn_slice.par_chunks(V3_ACTION_DIM))
                .zip(obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(opp_obs_out.par_chunks_mut(opp_chunk_len))
                .zip(reward_out.par_iter_mut())
                .zip(done_out.par_iter_mut())
                .zip(terminated_out.par_iter_mut())
                .zip(truncated_out.par_iter_mut())
                .zip(is_success_out.par_iter_mut())
                .zip(terminal_obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(metrics_out.par_chunks_mut(5))
                .for_each(|item| {
                    let (
                        (
                            (
                                (
                                    (
                                        (
                                            ((((env_i, learner_nn), obs_slot), opp_slot), rew_slot),
                                            done_slot,
                                        ),
                                        term_slot,
                                    ),
                                    trunc_slot,
                                ),
                                succ_slot,
                            ),
                            terminal_slot,
                        ),
                        metrics_slot,
                    ) = item;
                    let (env_idx, (env, board_spec)) = env_i;
                    let learner_idx = learner_slice[env_idx] as usize;
                    let reset_learner_idx = reset_slice[env_idx] as usize;
                    let pre_caches = env.compute_v3_step_caches_no_expansions(board_spec);
                    let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                    for p in 0..num_agents {
                        for a in 0..MAX_ACTIONS {
                            action_bufs[p][a * 3] = -1.0;
                        }
                    }
                    let learner_invalid = env.compile_v3_action_row_with_caches(
                        learner_idx as i32,
                        learner_nn,
                        &mut action_bufs[learner_idx],
                        &pre_caches,
                    );
                    env.append_v3_comet_evacuations(learner_idx, &mut action_bufs[learner_idx]);
                    let mut action_refs: [&[f64]; 4] = [&[]; 4];
                    for p in 0..num_agents {
                        action_refs[p] = &action_bufs[p][..];
                    }
                    let learner_launches = (0..V3_MAX_NORMAL_PLANETS)
                        .filter(|src_slot| learner_nn[src_slot * 3] > 0.5)
                        .count() as u32;
                    let learner_no_op = if learner_launches == 0 { 1 } else { 0 };
                    let pre_owners = snapshot_planet_owners(env);
                    let phi_prev = env.phi_prev[learner_idx];
                    env.step(&action_refs[..num_agents]);
                    let post_caches = if return_opp_obs {
                        env.compute_v3_step_caches(board_spec)
                    } else {
                        env.compute_v3_step_caches_for_player(board_spec, learner_idx)
                    };
                    if env.done {
                        env.write_v3_observation(learner_idx as i32, terminal_slot, &post_caches);
                    }
                    let (captures, losses, captured_production, lost_production) =
                        count_owner_changes(&pre_owners, env, learner_idx as i32);
                    metrics_slot[0] = learner_invalid;
                    metrics_slot[1] = learner_no_op;
                    metrics_slot[2] = learner_launches;
                    metrics_slot[3] = captures;
                    metrics_slot[4] = losses;
                    let mut phi_next_arr = [0.0_f64; 4];
                    for p in 0..num_agents {
                        phi_next_arr[p] = env.potential_with_caches(p as i32, &post_caches.base);
                    }
                    let phi_next = phi_next_arr[learner_idx];
                    let terminal = if env.done {
                        env.rewards[learner_idx]
                    } else {
                        0.0
                    };
                    *rew_slot = assemble_v3_reward(
                        num_agents,
                        terminal,
                        phi_prev,
                        phi_next,
                        learner_invalid,
                        captures,
                        losses,
                        captured_production,
                        lost_production,
                        shaping_scale,
                        _anti_drizzle_lambda,
                        post_caches.base.drizzle_weight_per[learner_idx],
                    );
                    *done_slot = env.done;
                    *trunc_slot = false;
                    *term_slot = env.done;
                    *succ_slot = env.done && env.unique_score_winner() == Some(learner_idx);
                    if auto_reset && env.done {
                        env.reset();
                        *board_spec = env.compute_board_spec_v3();
                        let caches = if return_opp_obs {
                            env.compute_v3_step_caches(board_spec)
                        } else {
                            env.compute_v3_step_caches_for_player(board_spec, reset_learner_idx)
                        };
                        env.write_v3_observation(reset_learner_idx as i32, obs_slot, &caches);
                        if return_opp_obs {
                            let mut opi = 0usize;
                            for p in 0..num_agents {
                                if p == reset_learner_idx {
                                    continue;
                                }
                                let base = opi * V3_OBS_DIM;
                                env.write_v3_observation(
                                    p as i32,
                                    &mut opp_slot[base..base + V3_OBS_DIM],
                                    &caches,
                                );
                                opi += 1;
                            }
                        }
                    } else {
                        for p in 0..num_agents {
                            env.phi_prev[p] = phi_next_arr[p];
                        }
                        env.write_v3_observation(learner_idx as i32, obs_slot, &post_caches);
                        if return_opp_obs {
                            let mut opi = 0usize;
                            for p in 0..num_agents {
                                if p == learner_idx {
                                    continue;
                                }
                                let base = opi * V3_OBS_DIM;
                                env.write_v3_observation(
                                    p as i32,
                                    &mut opp_slot[base..base + V3_OBS_DIM],
                                    &post_caches,
                                );
                                opi += 1;
                            }
                        }
                    }
                });
        });

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(
            "obs",
            obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        if return_opp_obs {
            dict.set_item(
                "opp_obs",
                opp_obs_out
                    .into_pyarray(py)
                    .reshape([num_envs, num_opps, V3_OBS_DIM])
                    .unwrap(),
            )?;
        }
        dict.set_item("reward", reward_out.into_pyarray(py))?;
        dict.set_item("done", done_out.clone().into_pyarray(py))?;
        dict.set_item("terminated", terminated_out.into_pyarray(py))?;
        dict.set_item("truncated", truncated_out.into_pyarray(py))?;
        dict.set_item("is_success", is_success_out.into_pyarray(py))?;
        dict.set_item(
            "terminal_obs",
            terminal_obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        self.finalize_step_dict(py, &dict, &metrics_out, &done_out)?;
        dict.set_item(
            "learner_metrics",
            metrics_out.into_pyarray(py).reshape([num_envs, 5]).unwrap(),
        )?;
        set_v3_batch_stats(&dict, &self.envs, &done_out, 0)?;
        self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
        Ok(dict.into())
    }

    #[pyo3(signature = (learner_actions, learner_indices, reset_learner_indices=None, return_opp_obs=true))]
    pub fn step_compile_train_seated_with_random_opponents<'py>(
        &mut self,
        py: Python<'py>,
        learner_actions: PyReadonlyArray3<f32>,
        learner_indices: PyReadonlyArray1<i64>,
        reset_learner_indices: Option<PyReadonlyArray1<i64>>,
        return_opp_obs: bool,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        let nn_slice = learner_actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("learner_actions must be C-contiguous float32"))?;
        let shape = learner_actions.shape();
        if shape != [self.num_envs, V3_MAX_NORMAL_PLANETS, 3] {
            return Err(PyValueError::new_err(format!(
                "expected learner_actions shape ({}, {}, 3), got {:?}",
                self.num_envs, V3_MAX_NORMAL_PLANETS, shape
            )));
        }
        let learner_slice = learner_indices.as_slice().map_err(|_| {
            PyValueError::new_err("learner_indices must be a C-contiguous int64 array")
        })?;
        if learner_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("learner_indices length mismatch"));
        }
        let reset_vec: Vec<i64> = if let Some(arr) = reset_learner_indices {
            arr.as_slice()
                .map_err(|_| {
                    PyValueError::new_err(
                        "reset_learner_indices must be a C-contiguous int64 array",
                    )
                })?
                .to_vec()
        } else {
            learner_slice.to_vec()
        };
        let reset_slice = reset_vec.as_slice();

        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;
        let auto_reset = self.auto_reset;
        let shaping_scale = self.shaping_scale;
        let _anti_drizzle_lambda = self.anti_drizzle_lambda;
        let opp_chunk_len = if return_opp_obs {
            num_opps * V3_OBS_DIM
        } else {
            1
        };

        let mut obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut opp_obs_out = vec![0.0f32; num_envs * opp_chunk_len];
        let mut reward_out = vec![0.0f32; num_envs];
        let mut done_out = vec![false; num_envs];
        let mut terminated_out = vec![false; num_envs];
        let mut truncated_out = vec![false; num_envs];
        let mut is_success_out = vec![false; num_envs];
        let mut terminal_obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut metrics_out = vec![0u32; num_envs * 5];
        let generated_actions = AtomicU64::new(0);

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(self.board_specs.par_iter_mut())
                .enumerate()
                .zip(nn_slice.par_chunks(V3_ACTION_DIM))
                .zip(obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(opp_obs_out.par_chunks_mut(opp_chunk_len))
                .zip(reward_out.par_iter_mut())
                .zip(done_out.par_iter_mut())
                .zip(terminated_out.par_iter_mut())
                .zip(truncated_out.par_iter_mut())
                .zip(is_success_out.par_iter_mut())
                .zip(terminal_obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(metrics_out.par_chunks_mut(5))
                .for_each(|item| {
                    let (
                        (
                            (
                                (
                                    (
                                        (
                                            ((((env_i, learner_nn), obs_slot), opp_slot), rew_slot),
                                            done_slot,
                                        ),
                                        term_slot,
                                    ),
                                    trunc_slot,
                                ),
                                succ_slot,
                            ),
                            terminal_slot,
                        ),
                        metrics_slot,
                    ) = item;
                    let (env_idx, (env, board_spec)) = env_i;
                    let learner_idx = learner_slice[env_idx] as usize;
                    let reset_learner_idx = reset_slice[env_idx] as usize;
                    let pre_caches = env.compute_v3_step_caches_no_expansions(board_spec);
                    let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                    for p in 0..num_agents {
                        for a in 0..MAX_ACTIONS {
                            action_bufs[p][a * 3] = -1.0;
                        }
                    }
                    let learner_invalid = env.compile_v3_action_row_with_caches(
                        learner_idx as i32,
                        learner_nn,
                        &mut action_bufs[learner_idx],
                        &pre_caches,
                    );
                    let mut random_nn = [0.0f32; V3_ACTION_DIM];
                    for p in 0..num_agents {
                        if p == learner_idx {
                            continue;
                        }
                        env.fill_random_v3_opp_actions_with_caches(
                            p as i32,
                            &mut random_nn,
                            &pre_caches,
                        );
                        generated_actions.fetch_add(
                            (0..V3_MAX_NORMAL_PLANETS)
                                .filter(|src_slot| random_nn[src_slot * 3] > 0.5)
                                .count() as u64,
                            Ordering::Relaxed,
                        );
                        env.compile_v3_action_row_with_caches(
                            p as i32,
                            &random_nn,
                            &mut action_bufs[p],
                            &pre_caches,
                        );
                    }
                    for p in 0..num_agents {
                        env.append_v3_comet_evacuations(p, &mut action_bufs[p]);
                    }
                    let mut action_refs: [&[f64]; 4] = [&[]; 4];
                    for p in 0..num_agents {
                        action_refs[p] = &action_bufs[p][..];
                    }
                    let learner_launches = (0..V3_MAX_NORMAL_PLANETS)
                        .filter(|src_slot| learner_nn[src_slot * 3] > 0.5)
                        .count() as u32;
                    let learner_no_op = if learner_launches == 0 { 1 } else { 0 };
                    let pre_owners = snapshot_planet_owners(env);
                    let phi_prev = env.phi_prev[learner_idx];
                    env.step(&action_refs[..num_agents]);
                    let post_caches = if return_opp_obs {
                        env.compute_v3_step_caches(board_spec)
                    } else {
                        env.compute_v3_step_caches_for_player(board_spec, learner_idx)
                    };
                    if env.done {
                        env.write_v3_observation(learner_idx as i32, terminal_slot, &post_caches);
                    }
                    let (captures, losses, captured_production, lost_production) =
                        count_owner_changes(&pre_owners, env, learner_idx as i32);
                    metrics_slot[0] = learner_invalid;
                    metrics_slot[1] = learner_no_op;
                    metrics_slot[2] = learner_launches;
                    metrics_slot[3] = captures;
                    metrics_slot[4] = losses;
                    let mut phi_next_arr = [0.0_f64; 4];
                    for p in 0..num_agents {
                        phi_next_arr[p] = env.potential_with_caches(p as i32, &post_caches.base);
                    }
                    let phi_next = phi_next_arr[learner_idx];
                    let terminal = if env.done {
                        env.rewards[learner_idx]
                    } else {
                        0.0
                    };
                    *rew_slot = assemble_v3_reward(
                        num_agents,
                        terminal,
                        phi_prev,
                        phi_next,
                        learner_invalid,
                        captures,
                        losses,
                        captured_production,
                        lost_production,
                        shaping_scale,
                        _anti_drizzle_lambda,
                        post_caches.base.drizzle_weight_per[learner_idx],
                    );
                    *done_slot = env.done;
                    *trunc_slot = false;
                    *term_slot = env.done;
                    *succ_slot = env.done && env.unique_score_winner() == Some(learner_idx);
                    if auto_reset && env.done {
                        env.reset();
                        *board_spec = env.compute_board_spec_v3();
                        let caches = if return_opp_obs {
                            env.compute_v3_step_caches(board_spec)
                        } else {
                            env.compute_v3_step_caches_for_player(board_spec, reset_learner_idx)
                        };
                        env.write_v3_observation(reset_learner_idx as i32, obs_slot, &caches);
                        if return_opp_obs {
                            let mut opi = 0usize;
                            for p in 0..num_agents {
                                if p == reset_learner_idx {
                                    continue;
                                }
                                let base = opi * V3_OBS_DIM;
                                env.write_v3_observation(
                                    p as i32,
                                    &mut opp_slot[base..base + V3_OBS_DIM],
                                    &caches,
                                );
                                opi += 1;
                            }
                        }
                    } else {
                        for p in 0..num_agents {
                            env.phi_prev[p] = phi_next_arr[p];
                        }
                        env.write_v3_observation(learner_idx as i32, obs_slot, &post_caches);
                        if return_opp_obs {
                            let mut opi = 0usize;
                            for p in 0..num_agents {
                                if p == learner_idx {
                                    continue;
                                }
                                let base = opi * V3_OBS_DIM;
                                env.write_v3_observation(
                                    p as i32,
                                    &mut opp_slot[base..base + V3_OBS_DIM],
                                    &post_caches,
                                );
                                opi += 1;
                            }
                        }
                    }
                });
        });

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(
            "obs",
            obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        if return_opp_obs {
            dict.set_item(
                "opp_obs",
                opp_obs_out
                    .into_pyarray(py)
                    .reshape([num_envs, num_opps, V3_OBS_DIM])
                    .unwrap(),
            )?;
        }
        dict.set_item("reward", reward_out.into_pyarray(py))?;
        dict.set_item("done", done_out.clone().into_pyarray(py))?;
        dict.set_item("terminated", terminated_out.into_pyarray(py))?;
        dict.set_item("truncated", truncated_out.into_pyarray(py))?;
        dict.set_item("is_success", is_success_out.into_pyarray(py))?;
        dict.set_item(
            "terminal_obs",
            terminal_obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        self.finalize_step_dict(py, &dict, &metrics_out, &done_out)?;
        dict.set_item(
            "learner_metrics",
            metrics_out.into_pyarray(py).reshape([num_envs, 5]).unwrap(),
        )?;
        set_v3_batch_stats(
            &dict,
            &self.envs,
            &done_out,
            generated_actions.load(Ordering::Relaxed),
        )?;
        self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
        Ok(dict.into())
    }

    #[pyo3(signature = (learner_actions, learner_indices, agent_name, reset_learner_indices=None, return_opp_obs=true))]
    pub fn step_compile_train_seated_with_rule_opponents<'py>(
        &mut self,
        py: Python<'py>,
        learner_actions: PyReadonlyArray3<f32>,
        learner_indices: PyReadonlyArray1<i64>,
        agent_name: &str,
        reset_learner_indices: Option<PyReadonlyArray1<i64>>,
        return_opp_obs: bool,
    ) -> PyResult<PyObject> {
        self.clear_initial_episode_pending();
        let nn_slice = learner_actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("learner_actions must be C-contiguous float32"))?;
        let shape = learner_actions.shape();
        if shape != [self.num_envs, V3_MAX_NORMAL_PLANETS, 3] {
            return Err(PyValueError::new_err(format!(
                "expected learner_actions shape ({}, {}, 3), got {:?}",
                self.num_envs, V3_MAX_NORMAL_PLANETS, shape
            )));
        }
        let learner_slice = learner_indices.as_slice().map_err(|_| {
            PyValueError::new_err("learner_indices must be a C-contiguous int64 array")
        })?;
        if learner_slice.len() != self.num_envs {
            return Err(PyValueError::new_err("learner_indices length mismatch"));
        }
        let reset_vec: Vec<i64> = if let Some(arr) = reset_learner_indices {
            arr.as_slice()
                .map_err(|_| {
                    PyValueError::new_err(
                        "reset_learner_indices must be a C-contiguous int64 array",
                    )
                })?
                .to_vec()
        } else {
            learner_slice.to_vec()
        };
        let reset_slice = reset_vec.as_slice();

        let num_envs = self.num_envs;
        let num_agents = self.num_agents;
        let num_opps = num_agents - 1;
        let auto_reset = self.auto_reset;
        let shaping_scale = self.shaping_scale;
        let _anti_drizzle_lambda = self.anti_drizzle_lambda;
        let agent_name_owned = agent_name.to_string();
        let opp_chunk_len = if return_opp_obs {
            num_opps * V3_OBS_DIM
        } else {
            1
        };

        let mut obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut opp_obs_out = vec![0.0f32; num_envs * opp_chunk_len];
        let mut reward_out = vec![0.0f32; num_envs];
        let mut done_out = vec![false; num_envs];
        let mut terminated_out = vec![false; num_envs];
        let mut truncated_out = vec![false; num_envs];
        let mut is_success_out = vec![false; num_envs];
        let mut terminal_obs_out = vec![0.0f32; num_envs * V3_OBS_DIM];
        let mut metrics_out = vec![0u32; num_envs * 5];
        let generated_actions = AtomicU64::new(0);
        let training_rule_agents = &self.training_rule_agents;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(self.board_specs.par_iter_mut())
                .enumerate()
                .zip(nn_slice.par_chunks(V3_ACTION_DIM))
                .zip(obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(opp_obs_out.par_chunks_mut(opp_chunk_len))
                .zip(reward_out.par_iter_mut())
                .zip(done_out.par_iter_mut())
                .zip(terminated_out.par_iter_mut())
                .zip(truncated_out.par_iter_mut())
                .zip(is_success_out.par_iter_mut())
                .zip(terminal_obs_out.par_chunks_mut(V3_OBS_DIM))
                .zip(metrics_out.par_chunks_mut(5))
                .for_each(|item| {
                    let (
                        (
                            (
                                (
                                    (
                                        (
                                            ((((env_i, learner_nn), obs_slot), opp_slot), rew_slot),
                                            done_slot,
                                        ),
                                        term_slot,
                                    ),
                                    trunc_slot,
                                ),
                                succ_slot,
                            ),
                            terminal_slot,
                        ),
                        metrics_slot,
                    ) = item;
                    let (env_idx, (env, board_spec)) = env_i;
                    let mut rule_agents = training_rule_agents[env_idx]
                        .lock()
                        .expect("training rule-agent mutex poisoned");
                    let learner_idx = learner_slice[env_idx] as usize;
                    let reset_learner_idx = reset_slice[env_idx] as usize;
                    let pre_caches = env.compute_v3_step_caches_no_expansions(board_spec);
                    let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
                    for p in 0..num_agents {
                        for a in 0..MAX_ACTIONS {
                            action_bufs[p][a * 3] = -1.0;
                        }
                    }
                    let learner_invalid = env.compile_v3_action_row_with_caches(
                        learner_idx as i32,
                        learner_nn,
                        &mut action_bufs[learner_idx],
                        &pre_caches,
                    );
                    let mut moves = Vec::with_capacity(MAX_ACTIONS);
                    for p in 0..num_agents {
                        if p == learner_idx {
                            continue;
                        }
                        rule_agents.get_or_insert(p, &agent_name_owned).act_into(
                            env,
                            p as i32,
                            &pre_caches.base,
                            &mut moves,
                        );
                        generated_actions.fetch_add(moves.len() as u64, Ordering::Relaxed);
                        for (slot, (src_id, angle, ships)) in
                            moves.iter().copied().take(MAX_ACTIONS).enumerate()
                        {
                            action_bufs[p][slot * 3] = src_id as f64;
                            action_bufs[p][slot * 3 + 1] =
                                crate::rule_agents::canonicalize_action_angle(env, p, angle);
                            action_bufs[p][slot * 3 + 2] = ships;
                        }
                    }
                    for p in 0..num_agents {
                        env.append_v3_comet_evacuations(p, &mut action_bufs[p]);
                    }
                    let mut action_refs: [&[f64]; 4] = [&[]; 4];
                    for p in 0..num_agents {
                        action_refs[p] = &action_bufs[p][..];
                    }
                    let learner_launches = (0..V3_MAX_NORMAL_PLANETS)
                        .filter(|src_slot| learner_nn[src_slot * 3] > 0.5)
                        .count() as u32;
                    let learner_no_op = if learner_launches == 0 { 1 } else { 0 };
                    let pre_owners = snapshot_planet_owners(env);
                    let phi_prev = env.phi_prev[learner_idx];
                    env.step(&action_refs[..num_agents]);
                    if env.done {
                        rule_agents.reset_all();
                    }
                    let post_caches = if return_opp_obs {
                        env.compute_v3_step_caches(board_spec)
                    } else {
                        env.compute_v3_step_caches_for_player(board_spec, learner_idx)
                    };
                    if env.done {
                        env.write_v3_observation(learner_idx as i32, terminal_slot, &post_caches);
                    }
                    let (captures, losses, captured_production, lost_production) =
                        count_owner_changes(&pre_owners, env, learner_idx as i32);
                    metrics_slot[0] = learner_invalid;
                    metrics_slot[1] = learner_no_op;
                    metrics_slot[2] = learner_launches;
                    metrics_slot[3] = captures;
                    metrics_slot[4] = losses;
                    let mut phi_next_arr = [0.0_f64; 4];
                    for p in 0..num_agents {
                        phi_next_arr[p] = env.potential_with_caches(p as i32, &post_caches.base);
                    }
                    let phi_next = phi_next_arr[learner_idx];
                    let terminal = if env.done {
                        env.rewards[learner_idx]
                    } else {
                        0.0
                    };
                    *rew_slot = assemble_v3_reward(
                        num_agents,
                        terminal,
                        phi_prev,
                        phi_next,
                        learner_invalid,
                        captures,
                        losses,
                        captured_production,
                        lost_production,
                        shaping_scale,
                        _anti_drizzle_lambda,
                        post_caches.base.drizzle_weight_per[learner_idx],
                    );
                    *done_slot = env.done;
                    *trunc_slot = false;
                    *term_slot = env.done;
                    *succ_slot = env.done && env.unique_score_winner() == Some(learner_idx);
                    if auto_reset && env.done {
                        env.reset();
                        *board_spec = env.compute_board_spec_v3();
                        let caches = if return_opp_obs {
                            env.compute_v3_step_caches(board_spec)
                        } else {
                            env.compute_v3_step_caches_for_player(board_spec, reset_learner_idx)
                        };
                        env.write_v3_observation(reset_learner_idx as i32, obs_slot, &caches);
                        if return_opp_obs {
                            let mut opi = 0usize;
                            for p in 0..num_agents {
                                if p == reset_learner_idx {
                                    continue;
                                }
                                let base = opi * V3_OBS_DIM;
                                env.write_v3_observation(
                                    p as i32,
                                    &mut opp_slot[base..base + V3_OBS_DIM],
                                    &caches,
                                );
                                opi += 1;
                            }
                        }
                    } else {
                        for p in 0..num_agents {
                            env.phi_prev[p] = phi_next_arr[p];
                        }
                        env.write_v3_observation(learner_idx as i32, obs_slot, &post_caches);
                        if return_opp_obs {
                            let mut opi = 0usize;
                            for p in 0..num_agents {
                                if p == learner_idx {
                                    continue;
                                }
                                let base = opi * V3_OBS_DIM;
                                env.write_v3_observation(
                                    p as i32,
                                    &mut opp_slot[base..base + V3_OBS_DIM],
                                    &post_caches,
                                );
                                opi += 1;
                            }
                        }
                    }
                });
        });

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(
            "obs",
            obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        if return_opp_obs {
            dict.set_item(
                "opp_obs",
                opp_obs_out
                    .into_pyarray(py)
                    .reshape([num_envs, num_opps, V3_OBS_DIM])
                    .unwrap(),
            )?;
        }
        dict.set_item("reward", reward_out.into_pyarray(py))?;
        dict.set_item("done", done_out.clone().into_pyarray(py))?;
        dict.set_item("terminated", terminated_out.into_pyarray(py))?;
        dict.set_item("truncated", truncated_out.into_pyarray(py))?;
        dict.set_item("is_success", is_success_out.into_pyarray(py))?;
        dict.set_item(
            "terminal_obs",
            terminal_obs_out
                .into_pyarray(py)
                .reshape([num_envs, V3_OBS_DIM])
                .unwrap(),
        )?;
        self.finalize_step_dict(py, &dict, &metrics_out, &done_out)?;
        dict.set_item(
            "learner_metrics",
            metrics_out.into_pyarray(py).reshape([num_envs, 5]).unwrap(),
        )?;
        set_v3_batch_stats(
            &dict,
            &self.envs,
            &done_out,
            generated_actions.load(Ordering::Relaxed),
        )?;
        self.next_seed = self.next_seed.wrapping_add(num_envs as u64);
        Ok(dict.into())
    }

    /// Run MCTS-style single-depth lookahead for one environment.
    ///
    /// Returns a dict with:
    ///   "best_action": (44, 3) float32 array (V3 NN action format)
    ///   "best_value": float32
    ///   "best_candidate_idx": int
    ///   "candidate_values": list of float32
    #[pyo3(signature = (env_idx, player_id, logits, target_mask,
                        num_candidates=5, num_rollouts=100, rollout_horizon=0,
                        rollout_type=0, opponent_agent="bleed_advanced", seed=42,
                        candidate_rule_agent="", rollout_agent="", rollout_aggregate="min"))]
    pub fn mcts_step<'py>(
        &self,
        py: Python<'py>,
        env_idx: usize,
        player_id: usize,
        logits: PyReadonlyArray2<f32>,
        target_mask: PyReadonlyArray2<f32>,
        num_candidates: usize,
        num_rollouts: usize,
        rollout_horizon: usize,
        rollout_type: u8,
        opponent_agent: &str,
        seed: u64,
        candidate_rule_agent: &str,
        rollout_agent: &str,
        rollout_aggregate: &str,
    ) -> PyResult<PyObject> {
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        if player_id >= env.num_agents {
            return Err(PyValueError::new_err("player_id out of range"));
        }
        let logits_shape = logits.shape();
        if logits_shape != [V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET] {
            return Err(PyValueError::new_err(format!(
                "logits must be ({}, {}) float32, got {:?}",
                V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET, logits_shape
            )));
        }
        let mask_shape = target_mask.shape();
        if mask_shape != [V3_MAX_NORMAL_PLANETS, V3_TARGET_INDEX_DIM] {
            return Err(PyValueError::new_err(format!(
                "target_mask must be ({}, {}) float32, got {:?}",
                V3_MAX_NORMAL_PLANETS, V3_TARGET_INDEX_DIM, mask_shape
            )));
        }
        let logits_slice = logits
            .as_slice()
            .map_err(|_| PyValueError::new_err("logits must be C-contiguous float32"))?;
        let mask_slice = target_mask
            .as_slice()
            .map_err(|_| PyValueError::new_err("target_mask must be C-contiguous float32"))?;
        let board_spec = &self.board_specs[env_idx];
        let opponent_agent_owned = opponent_agent.to_string();
        let rollout_agents = parse_rollout_agents(rollout_agent)?;
        let rollout_aggregate = parse_rollout_aggregate(rollout_aggregate)?;

        let config = mcts::MctsConfig {
            num_candidates,
            num_rollouts,
            rollout_horizon,
            rollout_type,
            seed,
            opponent_agent: opponent_agent_owned,
            rollout_agents,
            rollout_aggregate,
            candidate_rule_agent: candidate_rule_agent.to_string(),
            dedup_candidates: false,
        };

        let result = py.allow_threads(|| {
            mcts::mcts_lookahead(
                env,
                board_spec,
                player_id as i32,
                logits_slice,
                mask_slice,
                &config,
            )
        });

        let dict = pyo3::types::PyDict::new(py);
        let best_action_arr: Vec<f32> = result.best_action;
        dict.set_item(
            "best_action",
            numpy::PyArray1::from_vec(py, best_action_arr)
                .reshape([V3_MAX_NORMAL_PLANETS, 3])
                .unwrap(),
        )?;
        dict.set_item("best_value", result.best_value)?;
        dict.set_item("best_candidate_idx", result.best_candidate_idx)?;
        dict.set_item(
            "candidate_values",
            numpy::PyArray1::from_vec(py, result.candidate_values),
        )?;
        Ok(dict.into())
    }

    /// Generate V3.2 search candidates and return Rust-built observations for
    /// learned win-value scoring in Python.
    #[pyo3(signature = (env_idx, player_id, logits, target_mask,
                        num_candidates=5, rollout_horizon=0,
                        rollout_type=0, opponent_agent="bleed_03h", seed=42,
                        candidate_rule_agent="", dedup_candidates=false,
                        rollout_agent="", rollout_aggregate="min"))]
    pub fn v32_candidate_observations<'py>(
        &self,
        py: Python<'py>,
        env_idx: usize,
        player_id: usize,
        logits: PyReadonlyArray2<f32>,
        target_mask: PyReadonlyArray2<f32>,
        num_candidates: usize,
        rollout_horizon: usize,
        rollout_type: u8,
        opponent_agent: &str,
        seed: u64,
        candidate_rule_agent: &str,
        dedup_candidates: bool,
        rollout_agent: &str,
        rollout_aggregate: &str,
    ) -> PyResult<PyObject> {
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        if player_id >= env.num_agents {
            return Err(PyValueError::new_err("player_id out of range"));
        }
        let logits_shape = logits.shape();
        if logits_shape != [V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET] {
            return Err(PyValueError::new_err(format!(
                "logits must be ({}, {}) float32, got {:?}",
                V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET, logits_shape
            )));
        }
        let mask_shape = target_mask.shape();
        if mask_shape != [V3_MAX_NORMAL_PLANETS, V3_TARGET_INDEX_DIM] {
            return Err(PyValueError::new_err(format!(
                "target_mask must be ({}, {}) float32, got {:?}",
                V3_MAX_NORMAL_PLANETS, V3_TARGET_INDEX_DIM, mask_shape
            )));
        }
        let logits_slice = logits
            .as_slice()
            .map_err(|_| PyValueError::new_err("logits must be C-contiguous float32"))?;
        let mask_slice = target_mask
            .as_slice()
            .map_err(|_| PyValueError::new_err("target_mask must be C-contiguous float32"))?;
        let board_spec = &self.board_specs[env_idx];
        let rollout_agents = parse_rollout_agents(rollout_agent)?;
        let rollout_aggregate = parse_rollout_aggregate(rollout_aggregate)?;
        let config = mcts::MctsConfig {
            num_candidates,
            num_rollouts: 1,
            rollout_horizon,
            rollout_type,
            seed,
            opponent_agent: opponent_agent.to_string(),
            rollout_agents,
            rollout_aggregate,
            candidate_rule_agent: candidate_rule_agent.to_string(),
            dedup_candidates,
        };

        let result = py.allow_threads(|| {
            mcts::candidate_observations(
                env,
                board_spec,
                player_id as i32,
                logits_slice,
                mask_slice,
                &config,
            )
        });

        Ok(candidate_observation_result_to_pydict(py, result)?.into())
    }

    /// Integrated deploy-time selector for the budgeted subfinal search.
    ///
    /// This keeps candidate generation / rollout / heuristic scoring / aggressive
    /// opponent mixing / verify rollout / extra candidate acceptance inside Rust
    /// and returns both the selected dense action and compiled Kaggle moves.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (env_idx, player_id, logits, target_mask,
                        num_candidates=2, rollout_horizon=50,
                        rollout_type=0, opponent_agent="producer", seed=42,
                        candidate_rule_agent="producer", selection_margin=0.007,
                        immediate_value_weight=0.2, remaining_sec=-1.0,
                        opening_active=false, opening_factor=2.0,
                        aggressive_opp=true, aggressive_2p_only=true,
                        aggressive_min_remaining_sec=0.35,
                        aggressive_step_min=80, aggressive_step_max=430,
                        aggressive_w_quiet_ahead=0.25,
                        aggressive_w_quiet_even=0.45,
                        aggressive_w_quiet_behind=0.60,
                        aggressive_w_attack=0.20,
                        aggressive_w_attack_behind=0.15,
                        budgeted_search=true, budgeted_2p_only=true,
                        budgeted_step_min=80, budgeted_step_max=430,
                        budgeted_always_review=true,
                        budgeted_review_gap=0.030,
                        budgeted_pressure_lookback=0.025,
                        verify_horizon=140, verify_weight=0.45,
                        verify_min_remaining_sec=0.42,
                        extra_candidates=8, extra_horizon=70,
                        extra_rounds=2, extra_min_remaining_sec=0.30,
                        extra_seed_delta=101, extra_use_alt_seed=true,
                        extra_aggressive=true,
                        extra_accept_margin=0.024,
                        extra_pressure_margin=0.014,
                        extra_conservative_margin=0.045,
                        extra_mode_margin=true,
                        bundle_meta=true, bundle_arrival_slack=8.0,
                        bundle_bonus_scale=1.0,
                        bundle_exposure_penalty=0.015,
                        underkill_penalty=true,
                        underkill_scale_2p=0.010,
                        underkill_scale_4p=0.007,
                        underkill_cap=0.035,
                        underkill_min_margin=3.0,
                        underkill_high_value_relief=0.45,
                        underkill_repair_mutations=false,
                        bundle_completion_mutations=false,
                        move_audit=true,
                        move_audit_horizon=45,
                        move_audit_min_remaining_sec=0.24,
                        move_audit_max_candidates=4,
                        move_audit_accept_margin=0.010,
                        iterative_budget=true,
                        extra_max_rounds=3,
                        local_mutations=true,
                        local_mutation_limit=4,
                        opportunity_map=true,
                        raw_launch_mutations=true,
                        kingmaking_penalty=false,
                        kingmaking_scale_4p=0.010,
                        kingmaking_cap=0.035))]
    pub fn v32_budgeted_select_action<'py>(
        &self,
        py: Python<'py>,
        env_idx: usize,
        player_id: usize,
        logits: PyReadonlyArray2<f32>,
        target_mask: PyReadonlyArray2<f32>,
        num_candidates: usize,
        rollout_horizon: usize,
        rollout_type: u8,
        opponent_agent: &str,
        seed: u64,
        candidate_rule_agent: &str,
        selection_margin: f32,
        immediate_value_weight: f32,
        remaining_sec: f64,
        opening_active: bool,
        opening_factor: f64,
        aggressive_opp: bool,
        aggressive_2p_only: bool,
        aggressive_min_remaining_sec: f64,
        aggressive_step_min: usize,
        aggressive_step_max: usize,
        aggressive_w_quiet_ahead: f32,
        aggressive_w_quiet_even: f32,
        aggressive_w_quiet_behind: f32,
        aggressive_w_attack: f32,
        aggressive_w_attack_behind: f32,
        budgeted_search: bool,
        budgeted_2p_only: bool,
        budgeted_step_min: usize,
        budgeted_step_max: usize,
        budgeted_always_review: bool,
        budgeted_review_gap: f32,
        budgeted_pressure_lookback: f32,
        verify_horizon: usize,
        verify_weight: f32,
        verify_min_remaining_sec: f64,
        extra_candidates: usize,
        extra_horizon: usize,
        extra_rounds: usize,
        extra_min_remaining_sec: f64,
        extra_seed_delta: u64,
        extra_use_alt_seed: bool,
        extra_aggressive: bool,
        extra_accept_margin: f32,
        extra_pressure_margin: f32,
        extra_conservative_margin: f32,
        extra_mode_margin: bool,
        bundle_meta: bool,
        bundle_arrival_slack: f64,
        bundle_bonus_scale: f32,
        bundle_exposure_penalty: f32,
        underkill_penalty: bool,
        underkill_scale_2p: f32,
        underkill_scale_4p: f32,
        underkill_cap: f32,
        underkill_min_margin: f32,
        underkill_high_value_relief: f32,
        underkill_repair_mutations: bool,
        bundle_completion_mutations: bool,
        move_audit: bool,
        move_audit_horizon: usize,
        move_audit_min_remaining_sec: f64,
        move_audit_max_candidates: usize,
        move_audit_accept_margin: f32,
        iterative_budget: bool,
        extra_max_rounds: usize,
        local_mutations: bool,
        local_mutation_limit: usize,
        opportunity_map: bool,
        raw_launch_mutations: bool,
        kingmaking_penalty: bool,
        kingmaking_scale_4p: f32,
        kingmaking_cap: f32,
    ) -> PyResult<PyObject> {
        let env = self
            .envs
            .get(env_idx)
            .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
        if player_id >= env.num_agents {
            return Err(PyValueError::new_err("player_id out of range"));
        }
        let logits_shape = logits.shape();
        if logits_shape != [V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET] {
            return Err(PyValueError::new_err(format!(
                "logits must be ({}, {}) float32, got {:?}",
                V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET, logits_shape
            )));
        }
        let mask_shape = target_mask.shape();
        if mask_shape != [V3_MAX_NORMAL_PLANETS, V3_TARGET_INDEX_DIM] {
            return Err(PyValueError::new_err(format!(
                "target_mask must be ({}, {}) float32, got {:?}",
                V3_MAX_NORMAL_PLANETS, V3_TARGET_INDEX_DIM, mask_shape
            )));
        }
        let logits_slice = logits
            .as_slice()
            .map_err(|_| PyValueError::new_err("logits must be C-contiguous float32"))?;
        let mask_slice = target_mask
            .as_slice()
            .map_err(|_| PyValueError::new_err("target_mask must be C-contiguous float32"))?;
        let cfg = mcts::BudgetedSearchConfig {
            num_candidates,
            rollout_horizon,
            rollout_type,
            opponent_agent: opponent_agent.to_string(),
            seed,
            candidate_rule_agent: candidate_rule_agent.to_string(),
            selection_margin,
            immediate_value_weight,
            remaining_sec,
            opening_active,
            opening_factor,
            aggressive_opp,
            aggressive_2p_only,
            aggressive_min_remaining_sec,
            aggressive_step_min,
            aggressive_step_max,
            aggressive_w_quiet_ahead,
            aggressive_w_quiet_even,
            aggressive_w_quiet_behind,
            aggressive_w_attack,
            aggressive_w_attack_behind,
            budgeted_search,
            budgeted_2p_only,
            budgeted_step_min,
            budgeted_step_max,
            budgeted_always_review,
            budgeted_review_gap,
            budgeted_pressure_lookback,
            verify_horizon,
            verify_weight,
            verify_min_remaining_sec,
            extra_candidates,
            extra_horizon,
            extra_rounds,
            extra_max_rounds,
            extra_min_remaining_sec,
            extra_seed_delta,
            extra_use_alt_seed,
            extra_aggressive,
            extra_accept_margin,
            extra_pressure_margin,
            extra_conservative_margin,
            extra_mode_margin,
            bundle_meta,
            bundle_arrival_slack,
            bundle_bonus_scale,
            bundle_exposure_penalty,
            underkill_penalty,
            underkill_scale_2p,
            underkill_scale_4p,
            underkill_cap,
            underkill_min_margin,
            underkill_high_value_relief,
            underkill_repair_mutations,
            bundle_completion_mutations,
            move_audit,
            move_audit_horizon,
            move_audit_min_remaining_sec,
            move_audit_max_candidates,
            move_audit_accept_margin,
            iterative_budget,
            local_mutations,
            local_mutation_limit,
            opportunity_map,
            raw_launch_mutations,
            kingmaking_penalty,
            kingmaking_scale_4p,
            kingmaking_cap,
        };
        let board_spec = &self.board_specs[env_idx];
        let result = py.allow_threads(|| {
            mcts::budgeted_select_action(
                env,
                board_spec,
                player_id as i32,
                logits_slice,
                mask_slice,
                &cfg,
            )
        });

        let selected_action = result.selected_action.clone();
        let caches = env.compute_v3_step_caches(board_spec);
        let mut out_buf = [0.0f64; ACTION_DIM];
        env.compile_v3_action_row_with_caches(
            player_id as i32,
            &selected_action,
            &mut out_buf,
            &caches,
        );
        env.append_v3_comet_evacuations(player_id, &mut out_buf);

        let moves = PyList::empty(py);
        for chunk in out_buf.chunks_exact(3) {
            if chunk[0] < 0.0 || chunk[2] <= 0.0 {
                continue;
            }
            moves.append(PyTuple::new(
                py,
                &[
                    (chunk[0] as usize).into_py(py),
                    chunk[1].into_py(py),
                    (chunk[2] as i64).into_py(py),
                ],
            )?)?;
        }

        let dict = PyDict::new(py);
        dict.set_item(
            "selected_action",
            numpy::PyArray1::from_vec(py, selected_action)
                .reshape([V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS])
                .unwrap(),
        )?;
        dict.set_item("selected_moves", moves)?;
        dict.set_item("selected_idx", result.selected_idx)?;
        dict.set_item("selected_score", result.selected_score)?;
        dict.set_item("used_aggressive", result.used_aggressive)?;
        dict.set_item("used_verify", result.used_verify)?;
        dict.set_item("used_extra", result.used_extra)?;
        dict.set_item("used_local_mutation", result.used_local_mutation)?;
        dict.set_item("used_move_audit", result.used_move_audit)?;
        dict.set_item("budget_rounds", result.budget_rounds)?;
        dict.set_item("reviewed", result.reviewed)?;
        dict.set_item("mode", result.mode)?;
        dict.set_item("phase", result.phase)?;
        dict.set_item("scores", numpy::PyArray1::from_vec(py, result.scores))?;
        dict.set_item(
            "base_scores",
            numpy::PyArray1::from_vec(py, result.base_scores),
        )?;
        let k = result.candidate_actions.len() / V3_ACTION_DIM;
        dict.set_item(
            "candidate_actions",
            numpy::PyArray1::from_vec(py, result.candidate_actions)
                .reshape([k, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS])
                .unwrap(),
        )?;
        Ok(dict.into())
    }

    /// Batched form of `v32_candidate_observations`: runs the candidate
    /// search for several envs in one call, parallelised across envs with
    /// rayon. Per-env seeds are `seed + env_idx`, matching the per-env loop.
    /// Returns a list with one result dict per entry in `env_indices`.
    #[pyo3(signature = (env_indices, player_id, logits, target_masks,
                        num_candidates=5, rollout_horizon=0,
                        rollout_type=0, opponent_agent="bleed_03h", seed=42,
                        candidate_rule_agent="", dedup_candidates=false,
                        rollout_agent="", rollout_aggregate="min"))]
    pub fn v32_candidate_observations_batch<'py>(
        &self,
        py: Python<'py>,
        env_indices: Vec<usize>,
        player_id: usize,
        logits: PyReadonlyArray3<f32>,
        target_masks: PyReadonlyArray3<f32>,
        num_candidates: usize,
        rollout_horizon: usize,
        rollout_type: u8,
        opponent_agent: &str,
        seed: u64,
        candidate_rule_agent: &str,
        dedup_candidates: bool,
        rollout_agent: &str,
        rollout_aggregate: &str,
    ) -> PyResult<PyObject> {
        let n = env_indices.len();
        for &env_idx in &env_indices {
            let env = self
                .envs
                .get(env_idx)
                .ok_or_else(|| PyIndexError::new_err("env index out of range"))?;
            if player_id >= env.num_agents {
                return Err(PyValueError::new_err("player_id out of range"));
            }
        }
        let logits_shape = logits.shape();
        if logits_shape != [n, V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET] {
            return Err(PyValueError::new_err(format!(
                "logits must be ({}, {}, {}) float32, got {:?}",
                n, V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET, logits_shape
            )));
        }
        let masks_shape = target_masks.shape();
        if masks_shape != [n, V3_MAX_NORMAL_PLANETS, V3_TARGET_INDEX_DIM] {
            return Err(PyValueError::new_err(format!(
                "target_masks must be ({}, {}, {}) float32, got {:?}",
                n, V3_MAX_NORMAL_PLANETS, V3_TARGET_INDEX_DIM, masks_shape
            )));
        }
        let logits_slice = logits
            .as_slice()
            .map_err(|_| PyValueError::new_err("logits must be C-contiguous float32"))?;
        let masks_slice = target_masks
            .as_slice()
            .map_err(|_| PyValueError::new_err("target_masks must be C-contiguous float32"))?;
        let logits_stride = V3_MAX_NORMAL_PLANETS * V3_ACTION_LOGITS_PER_PLANET;
        let mask_stride = V3_MAX_NORMAL_PLANETS * V3_TARGET_INDEX_DIM;
        let rollout_agents = parse_rollout_agents(rollout_agent)?;
        let rollout_aggregate = parse_rollout_aggregate(rollout_aggregate)?;

        let results: Vec<mcts::CandidateObservationResult> = py.allow_threads(|| {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let env_idx = env_indices[i];
                    let config = mcts::MctsConfig {
                        num_candidates,
                        num_rollouts: 1,
                        rollout_horizon,
                        rollout_type,
                        seed: seed.wrapping_add(env_idx as u64),
                        opponent_agent: opponent_agent.to_string(),
                        rollout_agents: rollout_agents.clone(),
                        rollout_aggregate: rollout_aggregate.clone(),
                        candidate_rule_agent: candidate_rule_agent.to_string(),
                        dedup_candidates,
                    };
                    mcts::candidate_observations(
                        &self.envs[env_idx],
                        &self.board_specs[env_idx],
                        player_id as i32,
                        &logits_slice[i * logits_stride..(i + 1) * logits_stride],
                        &masks_slice[i * mask_stride..(i + 1) * mask_stride],
                        &config,
                    )
                })
                .collect()
        });

        let out = pyo3::types::PyList::empty(py);
        for result in results {
            out.append(candidate_observation_result_to_pydict(py, result)?)?;
        }
        Ok(out.into())
    }

    /// Get actions from a Rust rule agent for specific (env_idx, seat) pairs.
    ///
    /// Returns an (N, V3_MAX_NORMAL_PLANETS, 3) float64 array of direct actions.
    pub fn rule_agent_actions<'py>(
        &self,
        py: Python<'py>,
        agent_name: &str,
        env_indices: Vec<usize>,
        seat: usize,
    ) -> PyResult<pyo3::Bound<'py, PyArray3<f64>>> {
        let n = env_indices.len();
        let mut out = vec![0.0f64; n * V3_MAX_NORMAL_PLANETS * V3_ACTION_CHANNELS];

        for (i, &env_idx) in env_indices.iter().enumerate() {
            let env = self.get_env(env_idx)?;
            let board_spec = &self.board_specs[env_idx];
            let caches = env.compute_v3_step_caches(board_spec);
            let mut agents = self.arena_rule_agents[env_idx]
                .lock()
                .map_err(|_| PyValueError::new_err("arena rule-agent mutex poisoned"))?;
            let rule_agent = agents
                .entry((seat, agent_name.to_owned()))
                .or_insert_with(|| crate::rule_agents::get_rule_agent(agent_name));
            let moves = rule_agent.act(env, seat as i32, &caches.base);
            let base = i * V3_MAX_NORMAL_PLANETS * V3_ACTION_CHANNELS;
            // Initialise all slots to "no launch" (-1 in slot 0)
            for slot in 0..V3_MAX_NORMAL_PLANETS {
                out[base + slot * V3_ACTION_CHANNELS] = -1.0;
            }
            for (slot, (src_id, angle, ships)) in
                moves.into_iter().take(V3_MAX_NORMAL_PLANETS).enumerate()
            {
                out[base + slot * V3_ACTION_CHANNELS] = src_id as f64;
                out[base + slot * V3_ACTION_CHANNELS + 1] =
                    crate::rule_agents::canonicalize_action_angle(env, seat, angle);
                out[base + slot * V3_ACTION_CHANNELS + 2] = ships;
            }
        }

        Ok(numpy::PyArray1::from_vec(py, out)
            .reshape([n, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS])
            .unwrap())
    }

    /// Deterministically play a full rule-vs-rule match from the CURRENT state
    /// of env `idx` to the end, WITHOUT mutating the stored env.
    ///
    /// `agent_names[seat]` is the rule-agent key (see `rule_agents::mod.rs`)
    /// controlling that seat; its length must equal the env's agent count. The
    /// match runs from the env's current `step_count` until the engine
    /// terminates, or for at most `max_extra_steps` additional steps when that
    /// is non-zero.
    ///
    /// Returns `(winner_seat, steps_played, final_scores)` where `winner_seat`
    /// is the unique strongest seat by (alive, ships, planets), or `-1` on a
    /// tie / no decisive winner. This is the lookahead primitive used by the
    /// king-of-the-hill producer tournament submission: place the current
    /// champion on our seat and a challenger on the opponent seat, play to the
    /// end, and trust the winner's policy for the live move.
    #[pyo3(signature = (idx, agent_names, max_extra_steps=0))]
    pub fn play_rule_match(
        &self,
        py: Python<'_>,
        idx: usize,
        agent_names: Vec<String>,
        max_extra_steps: usize,
    ) -> PyResult<(i64, usize, Vec<f64>)> {
        let num_agents = self.get_env(idx)?.num_agents;
        if agent_names.len() != num_agents {
            return Err(PyValueError::new_err(format!(
                "play_rule_match: agent_names has length {} but env idx {} has {} agents",
                agent_names.len(),
                idx,
                num_agents
            )));
        }
        let board_spec = self.board_specs[idx].clone();
        let mut env = self.get_env(idx)?.clone();
        let mut agents: Vec<Box<dyn crate::rule_agents::RuleAgent>> = agent_names
            .iter()
            .map(|name| crate::rule_agents::get_rule_agent(name))
            .collect();

        let start_step = env.step_count;
        let step_cap = if max_extra_steps == 0 {
            crate::env::EPISODE_STEPS
        } else {
            start_step.saturating_add(max_extra_steps)
        };

        py.allow_threads(|| {
            let mut moves: Vec<(usize, f64, f64)> = Vec::with_capacity(MAX_ACTIONS);
            let mut action_bufs: Vec<[f64; ACTION_DIM]> = vec![[0.0; ACTION_DIM]; num_agents];
            while !env.done && env.step_count < step_cap {
                let caches = env.compute_v3_step_caches_no_expansions(&board_spec);
                for buf in action_bufs.iter_mut() {
                    for a in 0..MAX_ACTIONS {
                        buf[a * 3] = -1.0;
                        buf[a * 3 + 1] = 0.0;
                        buf[a * 3 + 2] = 0.0;
                    }
                }
                for p in 0..num_agents {
                    agents[p].act_into(&env, p as i32, &caches.base, &mut moves);
                    for (slot, (src_id, angle, ships)) in
                        moves.iter().copied().take(MAX_ACTIONS).enumerate()
                    {
                        action_bufs[p][slot * 3] = src_id as f64;
                        action_bufs[p][slot * 3 + 1] =
                            crate::rule_agents::canonicalize_action_angle(&env, p, angle);
                        action_bufs[p][slot * 3 + 2] = ships;
                    }
                    env.append_v3_comet_evacuations(p, &mut action_bufs[p]);
                }
                let action_refs: Vec<&[f64]> = action_bufs.iter().map(|b| b.as_slice()).collect();
                env.step(&action_refs);
            }
        });

        let scores = env.player_scores();
        let steps_played = env.step_count.saturating_sub(start_step);
        let winner = unique_winner_seat(&env, &scores);
        Ok((winner, steps_played, scores))
    }
}

/// Pick the unique strongest seat by (alive, ships, planets); -1 on a tie.
/// Mirrors the arena's `compute_winner_seats` ordering so rollout verdicts
/// agree with how real matches are scored.
fn unique_winner_seat(env: &OrbitEnv, scores: &[f64]) -> i64 {
    let n = scores.len();
    if n == 0 {
        return -1;
    }
    let mut planet_counts = vec![0i64; n];
    let mut alive = vec![false; n];
    for p in &env.planets {
        if p.owner >= 0 && (p.owner as usize) < n {
            planet_counts[p.owner as usize] += 1;
            alive[p.owner as usize] = true;
        }
    }
    for f in &env.fleets {
        if f.owner >= 0 && (f.owner as usize) < n {
            alive[f.owner as usize] = true;
        }
    }
    let better = |a: usize, b: usize| -> std::cmp::Ordering {
        (alive[a] as i32)
            .cmp(&(alive[b] as i32))
            .then(scores[a].total_cmp(&scores[b]))
            .then(planet_counts[a].cmp(&planet_counts[b]))
    };
    let mut best = 0usize;
    for i in 1..n {
        if better(i, best) == std::cmp::Ordering::Greater {
            best = i;
        }
    }
    // Unique only if no other seat ties the best on the full key.
    let unique = (0..n).all(|i| i == best || better(i, best) == std::cmp::Ordering::Less);
    if unique {
        best as i64
    } else {
        -1
    }
}

#[pyfunction]
fn convert_v2_action_to_v3(launch: f32, target: f32, bucket: f32) -> [f32; 3] {
    env_v3::convert_v2_triplet_to_v3(launch, target, bucket)
}

#[pyfunction]
fn convert_v3_action_to_v2(launch_mode: f32, target: f32, bucket: f32) -> [f32; 3] {
    env_v3::convert_v3_triplet_to_v2(launch_mode, target, bucket)
}

#[derive(Clone, Copy)]
struct OfflineFleetRec {
    last_present: usize,
    last_xy: (f64, f64),
    prev_xy: Option<(f64, f64)>,
    ships: f64,
    angle: f64,
    from_id: i64,
}

#[pyclass]
pub struct OfflineFleetIndex {
    n: usize,
    fleets: HashMap<i64, OfflineFleetRec>,
    new_at: HashMap<usize, HashMap<i64, Vec<i64>>>,
    planets_by_step: Vec<Vec<(i64, f64, f64)>>,
    dest_cache: HashMap<i64, Option<i64>>,
    fleet_angle_tol: f64,
    fleet_ship_tol: f64,
    max_arrival_dist2: f64,
    max_rows: usize,
}

fn py_dict_get<'py>(
    obj: &pyo3::Bound<'py, PyAny>,
    key: &str,
) -> PyResult<Option<pyo3::Bound<'py, PyAny>>> {
    let v = obj.call_method1("get", (key,))?;
    if v.is_none() {
        Ok(None)
    } else {
        Ok(Some(v))
    }
}

fn replay_global_obs<'py>(
    step_cells: &pyo3::Bound<'py, PyAny>,
) -> PyResult<Option<pyo3::Bound<'py, PyAny>>> {
    let n = step_cells.len()?;
    for i in 0..n {
        let cell = step_cells.get_item(i)?;
        let Some(obs) = py_dict_get(&cell, "observation")? else {
            continue;
        };
        let Some(planets) = py_dict_get(&obs, "planets")? else {
            continue;
        };
        if planets.len()? > 0 {
            return Ok(Some(obs));
        }
    }
    Ok(None)
}

fn row_f64(row: &pyo3::Bound<'_, PyAny>, idx: usize) -> PyResult<f64> {
    row.get_item(idx)?.extract::<f64>()
}

fn row_i64(row: &pyo3::Bound<'_, PyAny>, idx: usize) -> PyResult<i64> {
    let item = row.get_item(idx)?;
    if let Ok(v) = item.extract::<i64>() {
        Ok(v)
    } else {
        Ok(item.extract::<f64>()? as i64)
    }
}

#[pymethods]
impl OfflineFleetIndex {
    #[new]
    #[pyo3(signature = (steps, fleet_angle_tol=0.05, fleet_ship_tol=1.0, max_arrival_dist=8.0, max_rows=600))]
    fn new(
        steps: &pyo3::Bound<'_, PyAny>,
        fleet_angle_tol: f64,
        fleet_ship_tol: f64,
        max_arrival_dist: f64,
        max_rows: usize,
    ) -> PyResult<Self> {
        let n = steps.len()?;
        let mut fleets: HashMap<i64, OfflineFleetRec> = HashMap::new();
        let mut new_at: HashMap<usize, HashMap<i64, Vec<i64>>> = HashMap::new();
        let mut planets_by_step: Vec<Vec<(i64, f64, f64)>> = Vec::with_capacity(n);

        for j in 0..n {
            let step_cells = steps.get_item(j)?;
            let obs_opt = replay_global_obs(&step_cells)?;
            let Some(obs) = obs_opt else {
                planets_by_step.push(Vec::new());
                continue;
            };

            let mut planets = Vec::new();
            if let Some(py_planets) = py_dict_get(&obs, "planets")? {
                let pn = py_planets.len()?;
                planets.reserve(pn);
                for pi in 0..pn {
                    let p = py_planets.get_item(pi)?;
                    planets.push((row_i64(&p, 0)?, row_f64(&p, 2)?, row_f64(&p, 3)?));
                }
            }
            planets_by_step.push(planets);

            let Some(py_fleets) = py_dict_get(&obs, "fleets")? else {
                continue;
            };
            let fn_ = py_fleets.len()?;
            for fi in 0..fn_ {
                let f = py_fleets.get_item(fi)?;
                let fid = row_i64(&f, 0)?;
                let pos = (row_f64(&f, 2)?, row_f64(&f, 3)?);
                if let Some(rec) = fleets.get_mut(&fid) {
                    rec.prev_xy = Some(rec.last_xy);
                    rec.last_xy = pos;
                    rec.last_present = j;
                } else {
                    let from_id = row_i64(&f, 5)?;
                    fleets.insert(
                        fid,
                        OfflineFleetRec {
                            last_present: j,
                            last_xy: pos,
                            prev_xy: None,
                            ships: row_f64(&f, 6)?,
                            angle: row_f64(&f, 4)?,
                            from_id,
                        },
                    );
                    new_at
                        .entry(j)
                        .or_default()
                        .entry(from_id)
                        .or_default()
                        .push(fid);
                }
            }
        }

        Ok(Self {
            n,
            fleets,
            new_at,
            planets_by_step,
            dest_cache: HashMap::new(),
            fleet_angle_tol,
            fleet_ship_tol,
            max_arrival_dist2: max_arrival_dist * max_arrival_dist,
            max_rows,
        })
    }

    pub fn dest(&mut self, launch_row: usize, from_id: i64, angle: f64, ships: f64) -> Option<i64> {
        if launch_row == 0 || launch_row >= self.n {
            return None;
        }
        let mut matched: Option<i64> = None;
        let Some(by_src) = self.new_at.get(&launch_row) else {
            return None;
        };
        let Some(cands) = by_src.get(&from_id) else {
            return None;
        };
        for &fid in cands {
            let Some(rec) = self.fleets.get(&fid) else {
                continue;
            };
            if rec.from_id != from_id {
                continue;
            }
            let angle_delta = ((rec.angle - angle + std::f64::consts::PI)
                .rem_euclid(2.0 * std::f64::consts::PI)
                - std::f64::consts::PI)
                .abs();
            if (rec.ships - ships).abs() <= self.fleet_ship_tol
                && angle_delta <= self.fleet_angle_tol
            {
                if matched.is_some() {
                    return None;
                }
                matched = Some(fid);
            }
        }
        let fid = matched?;
        if let Some(cached) = self.dest_cache.get(&fid) {
            return *cached;
        }
        let rec = *self.fleets.get(&fid)?;
        let arrival = rec.last_present + 1;
        if arrival >= self.n || arrival >= launch_row + self.max_rows {
            self.dest_cache.insert(fid, None);
            return None;
        }
        let (px, py) = if let Some((x0, y0)) = rec.prev_xy {
            (2.0 * rec.last_xy.0 - x0, 2.0 * rec.last_xy.1 - y0)
        } else {
            rec.last_xy
        };
        let mut best_pid: Option<i64> = None;
        let mut best_d2 = f64::INFINITY;
        for &(pid, x, y) in &self.planets_by_step[arrival] {
            let dx = x - px;
            let dy = y - py;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_pid = Some(pid);
            }
        }
        let out = if best_d2 <= self.max_arrival_dist2 {
            best_pid
        } else {
            None
        };
        self.dest_cache.insert(fid, out);
        out
    }
}

fn offline_seat_transform(
    num_agents: usize,
    player_id: usize,
    board_size: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    if num_agents == 2 {
        if player_id == 0 {
            (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        } else {
            (-1.0, 0.0, 0.0, -1.0, board_size, board_size)
        }
    } else {
        match player_id {
            0 => (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
            1 => (0.0, 1.0, -1.0, 0.0, 0.0, board_size),
            2 => (0.0, -1.0, 1.0, 0.0, board_size, 0.0),
            3 => (-1.0, 0.0, 0.0, -1.0, board_size, board_size),
            _ => (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        }
    }
}

fn offline_ordered_planets(
    planet_rows: &[[f64; 7]],
    initial_rows: &[[f64; 7]],
    seat: usize,
    num_agents: usize,
) -> (Vec<usize>, Vec<usize>) {
    let mut init_lookup: HashMap<i64, (f64, f64)> = HashMap::new();
    for p in initial_rows {
        init_lookup.insert(p[0] as i64, (p[2], p[3]));
    }
    let (xx, xy, yx, yy, ox, oy) = offline_seat_transform(num_agents, seat, 100.0);
    let key = |idx: &usize| -> (u64, u64, i64) {
        let p = &planet_rows[*idx];
        let (ix, iy) = init_lookup
            .get(&(p[0] as i64))
            .copied()
            .unwrap_or((p[2], p[3]));
        (
            (ox + xx * ix + xy * iy).to_bits(),
            (oy + yx * ix + yy * iy).to_bits(),
            p[0] as i64,
        )
    };
    let mut mine = Vec::new();
    let mut enemy = Vec::new();
    for (idx, p) in planet_rows.iter().enumerate() {
        if p[1] as i64 == seat as i64 {
            mine.push(idx);
        } else {
            enemy.push(idx);
        }
    }
    mine.sort_by_key(key);
    enemy.sort_by_key(key);
    (mine, enemy)
}

fn json_row_f64(row: &Value, idx: usize) -> Option<f64> {
    row.as_array()?.get(idx)?.as_f64()
}

fn json_row_i64(row: &Value, idx: usize) -> Option<i64> {
    let v = row.as_array()?.get(idx)?;
    v.as_i64().or_else(|| v.as_f64().map(|x| x as i64))
}

fn json_global_obs(step_cells: &Value) -> Option<&Value> {
    for cell in step_cells.as_array()? {
        let obs = cell.get("observation")?;
        if obs
            .get("planets")
            .and_then(Value::as_array)
            .map(|p| !p.is_empty())
            .unwrap_or(false)
        {
            return Some(obs);
        }
    }
    None
}

fn json_action_moves(cell: Option<&Value>) -> Vec<(i64, f64, f64)> {
    let mut out = Vec::new();
    let Some(action) = cell.and_then(|c| c.get("action")).and_then(Value::as_array) else {
        return out;
    };
    out.reserve(action.len());
    for mv in action {
        let Some(from_id) = json_row_i64(mv, 0) else {
            continue;
        };
        let Some(angle) = json_row_f64(mv, 1) else {
            continue;
        };
        let Some(ships) = json_row_f64(mv, 2) else {
            continue;
        };
        out.push((from_id, angle, ships));
    }
    out
}

fn json_status_active(cell: Option<&Value>) -> bool {
    match cell.and_then(|c| c.get("status")) {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s == "ACTIVE" || s == "DONE",
        _ => false,
    }
}

struct OfflineState {
    planets: Vec<Planet>,
    initial_planets: Vec<Planet>,
    fleets: Vec<Fleet>,
    comets: Vec<CometGroup>,
    angular_velocity: f64,
    step_count: usize,
    next_fleet_id: usize,
    next_planet_id: usize,
    planet_rows: Vec<[f64; 7]>,
    initial_rows: Vec<[f64; 7]>,
}

fn parse_planet_row(p: &Value) -> PyResult<[f64; 7]> {
    Ok([
        json_row_i64(p, 0).ok_or_else(|| PyValueError::new_err("planet id missing"))? as f64,
        json_row_i64(p, 1).ok_or_else(|| PyValueError::new_err("planet owner missing"))? as f64,
        json_row_f64(p, 2).ok_or_else(|| PyValueError::new_err("planet x missing"))?,
        json_row_f64(p, 3).ok_or_else(|| PyValueError::new_err("planet y missing"))?,
        json_row_f64(p, 4).ok_or_else(|| PyValueError::new_err("planet radius missing"))?,
        json_row_f64(p, 5).ok_or_else(|| PyValueError::new_err("planet ships missing"))?,
        json_row_f64(p, 6).ok_or_else(|| PyValueError::new_err("planet production missing"))?,
    ])
}

fn parse_offline_state(obs: &Value, _prior_num_agents: usize) -> PyResult<OfflineState> {
    let raw_planets = obs
        .get("planets")
        .and_then(Value::as_array)
        .ok_or_else(|| PyValueError::new_err("observation.planets missing"))?;
    let raw_initial = obs
        .get("initial_planets")
        .and_then(Value::as_array)
        .unwrap_or(raw_planets);
    let comet_ids: std::collections::HashSet<i64> = obs
        .get("comet_planet_ids")
        .and_then(Value::as_array)
        .map(|xs| xs.iter().filter_map(|x| x.as_i64()).collect())
        .unwrap_or_default();

    let mut init_xy: HashMap<i64, (f64, f64)> = HashMap::new();
    for p in raw_initial {
        let row = parse_planet_row(p)?;
        init_xy.insert(row[0] as i64, (row[2], row[3]));
    }

    let mut planets = Vec::with_capacity(raw_planets.len());
    let mut planet_rows = Vec::with_capacity(raw_planets.len());
    let mut max_id: i64 = -1;
    for p in raw_planets {
        let row = parse_planet_row(p)?;
        let pid = row[0] as i64;
        max_id = max_id.max(pid);
        let (ix, iy) = init_xy.get(&pid).copied().unwrap_or((row[2], row[3]));
        let is_comet = comet_ids.contains(&pid);
        planets.push(Planet {
            id: pid as usize,
            owner: row[1] as i32,
            x: row[2],
            y: row[3],
            radius: row[4],
            ships: row[5],
            production: row[6],
            init_x: ix,
            init_y: iy,
            is_comet,
            vx: 0.0,
            vy: 0.0,
        });
        if !is_comet {
            planet_rows.push(row);
        }
    }

    let mut initial_planets = Vec::with_capacity(raw_initial.len());
    let mut initial_rows = Vec::with_capacity(raw_initial.len());
    for p in raw_initial {
        let row = parse_planet_row(p)?;
        let pid = row[0] as i64;
        max_id = max_id.max(pid);
        initial_planets.push(Planet {
            id: pid as usize,
            owner: row[1] as i32,
            x: row[2],
            y: row[3],
            radius: row[4],
            ships: row[5],
            production: row[6],
            init_x: row[2],
            init_y: row[3],
            is_comet: false,
            vx: 0.0,
            vy: 0.0,
        });
        initial_rows.push(row);
    }

    let mut fleets = Vec::new();
    if let Some(raw_fleets) = obs.get("fleets").and_then(Value::as_array) {
        fleets.reserve(raw_fleets.len());
        for f in raw_fleets {
            fleets.push(Fleet {
                id: json_row_i64(f, 0).unwrap_or(0) as usize,
                owner: json_row_i64(f, 1).unwrap_or(-1) as i32,
                x: json_row_f64(f, 2).unwrap_or(0.0),
                y: json_row_f64(f, 3).unwrap_or(0.0),
                angle: json_row_f64(f, 4).unwrap_or(0.0),
                from_planet_id: json_row_i64(f, 5).unwrap_or(0) as usize,
                ships: json_row_f64(f, 6).unwrap_or(0.0),
            });
        }
    }

    let mut comets = Vec::new();
    if let Some(raw_comets) = obs.get("comets").and_then(Value::as_array) {
        comets.reserve(raw_comets.len());
        for g in raw_comets {
            let planet_ids = g
                .get("planet_ids")
                .and_then(Value::as_array)
                .map(|xs| {
                    xs.iter()
                        .filter_map(|x| x.as_i64().map(|v| v as usize))
                        .collect()
                })
                .unwrap_or_default();
            let mut paths = Vec::new();
            if let Some(raw_paths) = g.get("paths").and_then(Value::as_array) {
                for path in raw_paths {
                    let mut pts = Vec::new();
                    if let Some(raw_pts) = path.as_array() {
                        for pt in raw_pts {
                            let Some(x) = json_row_f64(pt, 0) else {
                                continue;
                            };
                            let Some(y) = json_row_f64(pt, 1) else {
                                continue;
                            };
                            pts.push((x, y));
                        }
                    }
                    paths.push(pts);
                }
            }
            comets.push(CometGroup {
                planet_ids,
                paths,
                path_index: g.get("path_index").and_then(Value::as_i64).unwrap_or(0),
            });
        }
    }

    Ok(OfflineState {
        planets,
        initial_planets,
        fleets,
        comets,
        angular_velocity: obs
            .get("angular_velocity")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        step_count: obs.get("step").and_then(Value::as_u64).unwrap_or(0) as usize,
        next_fleet_id: obs
            .get("next_fleet_id")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize,
        next_planet_id: (max_id + 1).max(0) as usize,
        planet_rows,
        initial_rows,
    })
}

type DebugPlanetTuple = (usize, i32, f64, f64, f64, f64, f64, f64, f64, bool);
type DebugFleetTuple = (usize, i32, f64, f64, f64, usize, f64);
type DebugCometTuple = (Vec<usize>, Vec<Vec<(f64, f64)>>, i64);

fn debug_planet_tuples(planets: &[Planet]) -> Vec<DebugPlanetTuple> {
    planets
        .iter()
        .map(|p| {
            (
                p.id,
                p.owner,
                p.x,
                p.y,
                p.radius,
                p.ships,
                p.production,
                p.init_x,
                p.init_y,
                p.is_comet,
            )
        })
        .collect()
}

fn debug_fleet_tuples(fleets: &[Fleet]) -> Vec<DebugFleetTuple> {
    fleets
        .iter()
        .map(|f| (f.id, f.owner, f.x, f.y, f.angle, f.from_planet_id, f.ships))
        .collect()
}

fn debug_comet_tuples(comets: &[CometGroup]) -> Vec<DebugCometTuple> {
    comets
        .iter()
        .map(|g| (g.planet_ids.clone(), g.paths.clone(), g.path_index))
        .collect()
}

struct JsonFleetIndex {
    inner: OfflineFleetIndex,
}

impl JsonFleetIndex {
    fn new(steps: &[Value]) -> Self {
        let mut fleets: HashMap<i64, OfflineFleetRec> = HashMap::new();
        let mut new_at: HashMap<usize, HashMap<i64, Vec<i64>>> = HashMap::new();
        let mut planets_by_step: Vec<Vec<(i64, f64, f64)>> = Vec::with_capacity(steps.len());
        for (j, step) in steps.iter().enumerate() {
            let Some(obs) = json_global_obs(step) else {
                planets_by_step.push(Vec::new());
                continue;
            };
            let mut planets = Vec::new();
            if let Some(raw_planets) = obs.get("planets").and_then(Value::as_array) {
                planets.reserve(raw_planets.len());
                for p in raw_planets {
                    let Some(pid) = json_row_i64(p, 0) else {
                        continue;
                    };
                    let Some(x) = json_row_f64(p, 2) else {
                        continue;
                    };
                    let Some(y) = json_row_f64(p, 3) else {
                        continue;
                    };
                    planets.push((pid, x, y));
                }
            }
            planets_by_step.push(planets);
            let Some(raw_fleets) = obs.get("fleets").and_then(Value::as_array) else {
                continue;
            };
            for f in raw_fleets {
                let Some(fid) = json_row_i64(f, 0) else {
                    continue;
                };
                let pos = (
                    json_row_f64(f, 2).unwrap_or(0.0),
                    json_row_f64(f, 3).unwrap_or(0.0),
                );
                if let Some(rec) = fleets.get_mut(&fid) {
                    rec.prev_xy = Some(rec.last_xy);
                    rec.last_xy = pos;
                    rec.last_present = j;
                } else {
                    let from_id = json_row_i64(f, 5).unwrap_or(0);
                    fleets.insert(
                        fid,
                        OfflineFleetRec {
                            last_present: j,
                            last_xy: pos,
                            prev_xy: None,
                            ships: json_row_f64(f, 6).unwrap_or(0.0),
                            angle: json_row_f64(f, 4).unwrap_or(0.0),
                            from_id,
                        },
                    );
                    new_at
                        .entry(j)
                        .or_default()
                        .entry(from_id)
                        .or_default()
                        .push(fid);
                }
            }
        }
        Self {
            inner: OfflineFleetIndex {
                n: steps.len(),
                fleets,
                new_at,
                planets_by_step,
                dest_cache: HashMap::new(),
                fleet_angle_tol: 0.05,
                fleet_ship_tol: 1.0,
                max_arrival_dist2: 8.0 * 8.0,
                max_rows: 600,
            },
        }
    }

    fn dest(&mut self, launch_row: usize, from_id: i64, angle: f64, ships: f64) -> Option<i64> {
        self.inner.dest(launch_row, from_id, angle, ships)
    }
}

#[derive(Clone)]
struct RustSeatLabels {
    launch: [i8; V3_MAX_NORMAL_PLANETS],
    target: [i16; V3_MAX_NORMAL_PLANETS],
    slot_mask: [i8; V3_MAX_NORMAL_PLANETS],
    target_mask: [i8; V3_MAX_NORMAL_PLANETS],
    n_recorded_moves: i64,
    n_clean: i64,
    n_launch_only: i64,
    n_masked_partial: i64,
    n_masked_insufficient: i64,
    n_masked_unrepresentable: i64,
    n_masked_duplicate: i64,
}

impl Default for RustSeatLabels {
    fn default() -> Self {
        Self {
            launch: [0; V3_MAX_NORMAL_PLANETS],
            target: [0; V3_MAX_NORMAL_PLANETS],
            slot_mask: [0; V3_MAX_NORMAL_PLANETS],
            target_mask: [0; V3_MAX_NORMAL_PLANETS],
            n_recorded_moves: 0,
            n_clean: 0,
            n_launch_only: 0,
            n_masked_partial: 0,
            n_masked_insufficient: 0,
            n_masked_unrepresentable: 0,
            n_masked_duplicate: 0,
        }
    }
}

fn offline_invert_labels_internal(
    planet_rows: &[[f64; 7]],
    initial_rows: &[[f64; 7]],
    obs: &[f32],
    seat: usize,
    num_agents: usize,
    moves: &[(i64, f64, f64)],
    target_overrides: &HashMap<i64, i64>,
    ship_rel_tol: f64,
    ship_abs_tol: f64,
) -> RustSeatLabels {
    let target_mask_offset = 2 * V3_MY_PLANET_BLOCK
        + 4 * V3_PLAYER_FEATS
        + 4 * V3_QUADRANT_FEATS
        + V3_BOARDSPEC_FEATS
        + V3_MAX_EXPANSION_CANDIDATES * V3_EXPANSION_FEATS
        + V3_GLOBAL_FEATS;
    let (mine_idx, enemy_idx) =
        offline_ordered_planets(planet_rows, initial_rows, seat, num_agents);
    let mut pid_to_slot: HashMap<i64, usize> = HashMap::new();
    let mut pid_to_target: HashMap<i64, usize> = HashMap::new();
    for (slot, &idx) in mine_idx.iter().take(V3_MAX_NORMAL_PLANETS).enumerate() {
        let pid = planet_rows[idx][0] as i64;
        pid_to_slot.insert(pid, slot);
        pid_to_target.insert(pid, slot);
    }
    for (k, &idx) in enemy_idx.iter().take(V3_MAX_NORMAL_PLANETS).enumerate() {
        pid_to_target.insert(planet_rows[idx][0] as i64, V3_MAX_NORMAL_PLANETS + k);
    }
    let mut source_ships: HashMap<i64, f64> = HashMap::new();
    for p in planet_rows {
        source_ships.insert(p[0] as i64, p[5]);
    }
    let mut target_active = [false; V3_TARGET_INDEX_DIM];
    for i in 0..V3_MAX_NORMAL_PLANETS {
        target_active[i] = obs[i * V3_PLANET_FEATS] > 0.0;
        target_active[V3_MAX_NORMAL_PLANETS + i] =
            obs[V3_MY_PLANET_BLOCK + i * V3_PLANET_FEATS] > 0.0;
    }
    let mut target_valid = [[false; V3_TARGET_INDEX_DIM]; V3_MAX_NORMAL_PLANETS];
    let mut can_launch = [false; V3_MAX_NORMAL_PLANETS];
    for src in 0..V3_MAX_NORMAL_PLANETS {
        for tgt in 0..V3_TARGET_INDEX_DIM {
            let valid = obs[target_mask_offset + src * V3_TARGET_INDEX_DIM + tgt] > 0.0
                && target_active[tgt]
                && !(tgt < V3_MAX_NORMAL_PLANETS && tgt == src);
            target_valid[src][tgt] = valid;
            can_launch[src] |= valid;
        }
    }
    let mut labels = RustSeatLabels::default();
    for &slot in pid_to_slot.values() {
        if can_launch[slot] {
            labels.slot_mask[slot] = 1;
        }
    }
    let mut from_counts: HashMap<i64, usize> = HashMap::new();
    for &(from_id, _, _) in moves {
        *from_counts.entry(from_id).or_default() += 1;
    }
    for &(from_id, _, rec_ships) in moves {
        labels.n_recorded_moves += 1;
        let Some(&slot) = pid_to_slot.get(&from_id) else {
            continue;
        };
        if from_counts.get(&from_id).copied().unwrap_or(0) > 1 {
            labels.slot_mask[slot] = 0;
            labels.n_masked_duplicate += 1;
            continue;
        }
        if !can_launch[slot] {
            labels.slot_mask[slot] = 0;
            labels.n_masked_insufficient += 1;
            continue;
        }
        let send_all = source_ships.get(&from_id).copied().unwrap_or(0.0);
        let ship_tol = ship_abs_tol.max(ship_rel_tol * send_all);
        if (rec_ships - send_all).abs() > ship_tol {
            labels.slot_mask[slot] = 0;
            labels.n_masked_partial += 1;
            continue;
        }
        labels.launch[slot] = 1;
        let Some(&dest_pid) = target_overrides.get(&from_id) else {
            labels.n_launch_only += 1;
            continue;
        };
        let Some(&t_traj) = pid_to_target.get(&dest_pid) else {
            labels.slot_mask[slot] = 0;
            labels.launch[slot] = 0;
            labels.n_masked_unrepresentable += 1;
            continue;
        };
        if !target_valid[slot][t_traj] {
            labels.slot_mask[slot] = 0;
            labels.launch[slot] = 0;
            labels.n_masked_unrepresentable += 1;
            continue;
        }
        labels.target[slot] = t_traj as i16;
        labels.target_mask[slot] = 1;
        labels.n_clean += 1;
    }
    labels
}

fn traceable_sources_internal(
    planet_rows: &[[f64; 7]],
    initial_rows: &[[f64; 7]],
    seat: usize,
    num_agents: usize,
    moves: &[(i64, f64, f64)],
    ship_rel_tol: f64,
    ship_abs_tol: f64,
) -> std::collections::HashSet<i64> {
    let (mine_idx, _) = offline_ordered_planets(planet_rows, initial_rows, seat, num_agents);
    let mine_pids: std::collections::HashSet<i64> = mine_idx
        .iter()
        .take(V3_MAX_NORMAL_PLANETS)
        .map(|&idx| planet_rows[idx][0] as i64)
        .collect();
    let source_ships: HashMap<i64, f64> = planet_rows.iter().map(|p| (p[0] as i64, p[5])).collect();
    let mut from_counts: HashMap<i64, usize> = HashMap::new();
    for &(from_id, _, _) in moves {
        *from_counts.entry(from_id).or_default() += 1;
    }
    let mut out = std::collections::HashSet::new();
    for &(from_id, _, rec_ships) in moves {
        if from_counts.get(&from_id).copied().unwrap_or(0) != 1 || !mine_pids.contains(&from_id) {
            continue;
        }
        let send_all = source_ships.get(&from_id).copied().unwrap_or(0.0);
        let ship_tol = ship_abs_tol.max(ship_rel_tol * send_all);
        if (rec_ships - send_all).abs() <= ship_tol {
            out.insert(from_id);
        }
    }
    out
}

fn py_rows7(arr: PyReadonlyArray2<f64>, name: &str) -> PyResult<Vec<[f64; 7]>> {
    let shape = arr.shape();
    if shape.len() != 2 || shape[1] < 7 {
        return Err(PyValueError::new_err(format!(
            "{name} must be shaped (N, >=7), got {:?}",
            shape
        )));
    }
    let view = arr.as_array();
    let mut out = Vec::with_capacity(shape[0]);
    for r in 0..shape[0] {
        out.push([
            view[[r, 0]],
            view[[r, 1]],
            view[[r, 2]],
            view[[r, 3]],
            view[[r, 4]],
            view[[r, 5]],
            view[[r, 6]],
        ]);
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    planet_rows,
    initial_planet_rows,
    obs,
    seat,
    num_agents,
    moves,
    target_overrides,
    ship_rel_tol=0.10,
    ship_abs_tol=1.0
))]
fn offline_invert_seat_action<'py>(
    py: Python<'py>,
    planet_rows: PyReadonlyArray2<f64>,
    initial_planet_rows: PyReadonlyArray2<f64>,
    obs: PyReadonlyArray1<f32>,
    seat: usize,
    num_agents: usize,
    moves: &pyo3::Bound<'py, PyAny>,
    target_overrides: &pyo3::Bound<'py, PyAny>,
    ship_rel_tol: f64,
    ship_abs_tol: f64,
) -> PyResult<pyo3::Bound<'py, PyDict>> {
    let planet_rows = py_rows7(planet_rows, "planet_rows")?;
    let initial_rows = py_rows7(initial_planet_rows, "initial_planet_rows")?;
    let obs_shape = obs.shape();
    if obs_shape.len() != 1 || obs_shape[0] != V3_OBS_DIM {
        return Err(PyValueError::new_err(format!(
            "obs must be shaped ({},), got {:?}",
            V3_OBS_DIM, obs_shape
        )));
    }
    let obs = obs.as_slice()?;
    let target_mask_offset = 2 * V3_MY_PLANET_BLOCK
        + 4 * V3_PLAYER_FEATS
        + 4 * V3_QUADRANT_FEATS
        + V3_BOARDSPEC_FEATS
        + V3_MAX_EXPANSION_CANDIDATES * V3_EXPANSION_FEATS
        + V3_GLOBAL_FEATS;

    let (mine_idx, enemy_idx) =
        offline_ordered_planets(&planet_rows, &initial_rows, seat, num_agents);
    let mut pid_to_slot: HashMap<i64, usize> = HashMap::new();
    let mut pid_to_target: HashMap<i64, usize> = HashMap::new();
    for (slot, &idx) in mine_idx.iter().take(V3_MAX_NORMAL_PLANETS).enumerate() {
        let pid = planet_rows[idx][0] as i64;
        pid_to_slot.insert(pid, slot);
        pid_to_target.insert(pid, slot);
    }
    for (k, &idx) in enemy_idx.iter().take(V3_MAX_NORMAL_PLANETS).enumerate() {
        pid_to_target.insert(planet_rows[idx][0] as i64, V3_MAX_NORMAL_PLANETS + k);
    }

    let mut source_ships: HashMap<i64, f64> = HashMap::new();
    for p in &planet_rows {
        source_ships.insert(p[0] as i64, p[5]);
    }

    let mut target_active = [false; V3_TARGET_INDEX_DIM];
    for i in 0..V3_MAX_NORMAL_PLANETS {
        target_active[i] = obs[i * V3_PLANET_FEATS] > 0.0;
        target_active[V3_MAX_NORMAL_PLANETS + i] =
            obs[V3_MY_PLANET_BLOCK + i * V3_PLANET_FEATS] > 0.0;
    }
    let mut target_valid = [[false; V3_TARGET_INDEX_DIM]; V3_MAX_NORMAL_PLANETS];
    let mut can_launch = [false; V3_MAX_NORMAL_PLANETS];
    for src in 0..V3_MAX_NORMAL_PLANETS {
        for tgt in 0..V3_TARGET_INDEX_DIM {
            let valid = obs[target_mask_offset + src * V3_TARGET_INDEX_DIM + tgt] > 0.0
                && target_active[tgt]
                && !(tgt < V3_MAX_NORMAL_PLANETS && tgt == src);
            target_valid[src][tgt] = valid;
            can_launch[src] |= valid;
        }
    }

    let mut launch = vec![0i8; V3_MAX_NORMAL_PLANETS];
    let mut target = vec![0i16; V3_MAX_NORMAL_PLANETS];
    let mut slot_mask = vec![0i8; V3_MAX_NORMAL_PLANETS];
    let mut tmask = vec![0i8; V3_MAX_NORMAL_PLANETS];
    for (&_pid, &slot) in &pid_to_slot {
        if can_launch[slot] {
            slot_mask[slot] = 1;
        }
    }

    let mut parsed_moves: Vec<(i64, f64, f64)> = Vec::new();
    let n_moves = moves.len()?;
    parsed_moves.reserve(n_moves);
    let mut from_counts: HashMap<i64, usize> = HashMap::new();
    for i in 0..n_moves {
        let mv = moves.get_item(i)?;
        if mv.len().unwrap_or(0) < 3 {
            continue;
        }
        let from_id = row_i64(&mv, 0)?;
        let angle = row_f64(&mv, 1)?;
        let ships = row_f64(&mv, 2)?;
        parsed_moves.push((from_id, angle, ships));
        *from_counts.entry(from_id).or_default() += 1;
    }

    let mut n_recorded_moves = 0i64;
    let mut n_clean = 0i64;
    let mut n_launch_only = 0i64;
    let mut n_masked_partial = 0i64;
    let mut n_masked_insufficient = 0i64;
    let mut n_masked_unrepresentable = 0i64;
    let mut n_masked_duplicate = 0i64;

    for (from_id, _angle, rec_ships) in parsed_moves {
        n_recorded_moves += 1;
        let Some(&slot) = pid_to_slot.get(&from_id) else {
            continue;
        };
        if from_counts.get(&from_id).copied().unwrap_or(0) > 1 {
            slot_mask[slot] = 0;
            n_masked_duplicate += 1;
            continue;
        }
        if !can_launch[slot] {
            slot_mask[slot] = 0;
            n_masked_insufficient += 1;
            continue;
        }
        let send_all = source_ships.get(&from_id).copied().unwrap_or(0.0);
        let ship_tol = ship_abs_tol.max(ship_rel_tol * send_all);
        if (rec_ships - send_all).abs() > ship_tol {
            slot_mask[slot] = 0;
            n_masked_partial += 1;
            continue;
        }
        launch[slot] = 1;
        let dest_obj = target_overrides.call_method1("get", (from_id,))?;
        if dest_obj.is_none() {
            n_launch_only += 1;
            continue;
        }
        let dest_pid = if let Ok(v) = dest_obj.extract::<i64>() {
            v
        } else {
            dest_obj.extract::<f64>()? as i64
        };
        let Some(&t_traj) = pid_to_target.get(&dest_pid) else {
            slot_mask[slot] = 0;
            launch[slot] = 0;
            n_masked_unrepresentable += 1;
            continue;
        };
        if !target_valid[slot][t_traj] {
            slot_mask[slot] = 0;
            launch[slot] = 0;
            n_masked_unrepresentable += 1;
            continue;
        }
        target[slot] = t_traj as i16;
        tmask[slot] = 1;
        n_clean += 1;
    }

    let dict = PyDict::new(py);
    dict.set_item("launch_label", launch.into_pyarray(py))?;
    dict.set_item("target_label", target.into_pyarray(py))?;
    dict.set_item("slot_mask", slot_mask.into_pyarray(py))?;
    dict.set_item("target_mask", tmask.into_pyarray(py))?;
    dict.set_item("n_recorded_moves", n_recorded_moves)?;
    dict.set_item("n_clean", n_clean)?;
    dict.set_item("n_launch_only", n_launch_only)?;
    dict.set_item("n_masked_partial", n_masked_partial)?;
    dict.set_item("n_masked_insufficient", n_masked_insufficient)?;
    dict.set_item("n_masked_unrepresentable", n_masked_unrepresentable)?;
    dict.set_item("n_masked_duplicate", n_masked_duplicate)?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (
    replay_path,
    num_agents,
    episode_id,
    seats,
    rewards,
    ship_rel_tol=0.10,
    ship_abs_tol=1.0
))]
fn offline_extract_episode_v31<'py>(
    py: Python<'py>,
    replay_path: &str,
    num_agents: usize,
    episode_id: i64,
    seats: Vec<usize>,
    rewards: Vec<f32>,
    ship_rel_tol: f64,
    ship_abs_tol: f64,
) -> PyResult<pyo3::Bound<'py, PyDict>> {
    let text = std::fs::read_to_string(replay_path)
        .map_err(|e| PyValueError::new_err(format!("read replay failed: {e}")))?;
    let root: Value = serde_json::from_str(&text)
        .map_err(|e| PyValueError::new_err(format!("parse replay JSON failed: {e}")))?;
    let steps_v = root
        .get("steps")
        .and_then(Value::as_array)
        .ok_or_else(|| PyValueError::new_err("replay.steps missing"))?;
    if steps_v.is_empty() {
        let dict = PyDict::new(py);
        dict.set_item("transitions", 0i64)?;
        return Ok(dict);
    }

    let mut wrapper = VectorizedOrbitWarsV3::new(py, 1, num_agents, 0, false, false, false)?;
    let mut fidx = JsonFleetIndex::new(steps_v);

    let mut obs_out: Vec<f32> = Vec::new();
    let mut launch_out: Vec<i8> = Vec::new();
    let mut target_out: Vec<i16> = Vec::new();
    let mut slot_mask_out: Vec<i8> = Vec::new();
    let mut target_mask_out: Vec<i8> = Vec::new();
    let mut reward_out: Vec<f32> = Vec::new();
    let mut done_out: Vec<bool> = Vec::new();
    let mut episode_out: Vec<i64> = Vec::new();
    let mut seat_out: Vec<i16> = Vec::new();
    let mut step_out: Vec<i32> = Vec::new();

    let n_episodes = 1i64;
    let mut transitions = 0i64;
    let mut recorded_moves = 0i64;
    let mut clean = 0i64;
    let mut launch_only = 0i64;
    let mut masked_partial = 0i64;
    let mut masked_insufficient = 0i64;
    let mut masked_unrepresentable = 0i64;
    let mut masked_duplicate = 0i64;
    let mut launch_supervised_slots = 0i64;
    let mut target_supervised_slots = 0i64;
    let mut positive_launch_slots = 0i64;
    let mut steps_no_active_slot = 0i64;

    for i in 1..steps_v.len() {
        let prev_cells = &steps_v[i - 1];
        let cur_cells = &steps_v[i];
        let Some(global_pre) = json_global_obs(prev_cells) else {
            continue;
        };
        let state = parse_offline_state(global_pre, num_agents)?;
        let planet_rows = state.planet_rows.clone();
        let initial_rows = state.initial_rows.clone();
        let initial_planets = debug_planet_tuples(&state.initial_planets);
        let real_planets = debug_planet_tuples(&state.planets);
        let real_fleets = debug_fleet_tuples(&state.fleets);
        let real_comets = debug_comet_tuples(&state.comets);
        wrapper.debug_set_state(
            0,
            initial_planets,
            Vec::new(),
            Vec::new(),
            state.angular_velocity,
            0,
            0,
            state.initial_planets.len(),
        )?;
        wrapper.debug_set_state(
            0,
            real_planets,
            real_fleets,
            real_comets,
            state.angular_velocity,
            state.step_count,
            state.next_fleet_id,
            state.next_planet_id,
        )?;
        let env = &wrapper.envs[0];
        let caches = env.compute_v3_step_caches(&wrapper.board_specs[0]);
        let done = i == steps_v.len() - 1;
        let mut all_obs = vec![0.0f32; num_agents * V3_OBS_DIM];
        for p in 0..num_agents {
            env.write_v3_observation(
                p as i32,
                &mut all_obs[p * V3_OBS_DIM..(p + 1) * V3_OBS_DIM],
                &caches,
            );
        }

        for (seat_pos, &seat) in seats.iter().enumerate() {
            let prev_cell = prev_cells.as_array().and_then(|xs| xs.get(seat));
            if !json_status_active(prev_cell) {
                continue;
            }
            let cur_cell = cur_cells.as_array().and_then(|xs| xs.get(seat));
            let moves = json_action_moves(cur_cell);
            let mut target_overrides: HashMap<i64, i64> = HashMap::new();
            let trace_candidates = traceable_sources_internal(
                &planet_rows,
                &initial_rows,
                seat,
                num_agents,
                &moves,
                ship_rel_tol,
                ship_abs_tol,
            );
            for &(from_id, angle, ships) in &moves {
                if !trace_candidates.contains(&from_id) {
                    continue;
                }
                if let Some(dest) = fidx.dest(i, from_id, angle, ships) {
                    target_overrides.insert(from_id, dest);
                }
            }
            let obs_slice = &all_obs[seat * V3_OBS_DIM..(seat + 1) * V3_OBS_DIM];
            let labels = offline_invert_labels_internal(
                &planet_rows,
                &initial_rows,
                obs_slice,
                seat,
                num_agents,
                &moves,
                &target_overrides,
                ship_rel_tol,
                ship_abs_tol,
            );
            let slot_sum: i64 = labels.slot_mask.iter().map(|&v| v as i64).sum();
            if slot_sum == 0 {
                steps_no_active_slot += 1;
                continue;
            }

            obs_out.extend_from_slice(obs_slice);
            launch_out.extend_from_slice(&labels.launch);
            target_out.extend_from_slice(&labels.target);
            slot_mask_out.extend_from_slice(&labels.slot_mask);
            target_mask_out.extend_from_slice(&labels.target_mask);
            reward_out.push(rewards.get(seat_pos).copied().unwrap_or(0.0));
            done_out.push(done);
            episode_out.push(episode_id);
            seat_out.push(seat as i16);
            step_out.push((i - 1) as i32);

            transitions += 1;
            recorded_moves += labels.n_recorded_moves;
            clean += labels.n_clean;
            launch_only += labels.n_launch_only;
            masked_partial += labels.n_masked_partial;
            masked_insufficient += labels.n_masked_insufficient;
            masked_unrepresentable += labels.n_masked_unrepresentable;
            masked_duplicate += labels.n_masked_duplicate;
            launch_supervised_slots += slot_sum;
            target_supervised_slots += labels.target_mask.iter().map(|&v| v as i64).sum::<i64>();
            positive_launch_slots += labels
                .launch
                .iter()
                .zip(labels.slot_mask.iter())
                .map(|(&a, &m)| (a as i64) * (m as i64))
                .sum::<i64>();
        }
    }

    let n = transitions as usize;
    let dict = PyDict::new(py);
    dict.set_item(
        "obs",
        obs_out.into_pyarray(py).reshape([n, V3_OBS_DIM]).unwrap(),
    )?;
    dict.set_item(
        "launch_label",
        launch_out
            .into_pyarray(py)
            .reshape([n, V3_MAX_NORMAL_PLANETS])
            .unwrap(),
    )?;
    dict.set_item(
        "target_label",
        target_out
            .into_pyarray(py)
            .reshape([n, V3_MAX_NORMAL_PLANETS])
            .unwrap(),
    )?;
    dict.set_item(
        "slot_mask",
        slot_mask_out
            .into_pyarray(py)
            .reshape([n, V3_MAX_NORMAL_PLANETS])
            .unwrap(),
    )?;
    dict.set_item(
        "target_mask",
        target_mask_out
            .into_pyarray(py)
            .reshape([n, V3_MAX_NORMAL_PLANETS])
            .unwrap(),
    )?;
    dict.set_item("reward", reward_out.into_pyarray(py))?;
    dict.set_item("done", done_out.into_pyarray(py))?;
    dict.set_item("episode_id", episode_out.into_pyarray(py))?;
    dict.set_item("seat", seat_out.into_pyarray(py))?;
    dict.set_item("step", step_out.into_pyarray(py))?;
    dict.set_item("_n_episodes", n_episodes)?;
    dict.set_item("transitions", transitions)?;
    dict.set_item("recorded_moves", recorded_moves)?;
    dict.set_item("clean", clean)?;
    dict.set_item("launch_only", launch_only)?;
    dict.set_item("masked_partial", masked_partial)?;
    dict.set_item("masked_insufficient", masked_insufficient)?;
    dict.set_item("masked_unrepresentable", masked_unrepresentable)?;
    dict.set_item("masked_duplicate", masked_duplicate)?;
    dict.set_item("launch_supervised_slots", launch_supervised_slots)?;
    dict.set_item("target_supervised_slots", target_supervised_slots)?;
    dict.set_item("positive_launch_slots", positive_launch_slots)?;
    dict.set_item("steps_no_active_slot", steps_no_active_slot)?;
    dict.set_item("_rt_checked", 0i64)?;
    dict.set_item("_rt_mismatch", 0i64)?;
    Ok(dict)
}

fn candidate_observation_result_to_pydict(
    py: Python<'_>,
    result: mcts::CandidateObservationResult,
) -> PyResult<pyo3::Bound<'_, PyDict>> {
    let k = result.immediate_terminal.len();
    let rollout_count = result.rollout_count;
    let dict = PyDict::new(py);
    dict.set_item(
        "candidate_actions",
        numpy::PyArray1::from_vec(py, result.candidate_actions)
            .reshape([k, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS])
            .unwrap(),
    )?;
    dict.set_item(
        "immediate_obs",
        numpy::PyArray1::from_vec(py, result.immediate_obs)
            .reshape([k, V3_OBS_DIM])
            .unwrap(),
    )?;
    dict.set_item(
        "rollout_obs",
        numpy::PyArray1::from_vec(py, result.rollout_obs)
            .reshape([k * rollout_count, V3_OBS_DIM])
            .unwrap(),
    )?;
    dict.set_item(
        "immediate_terminal",
        numpy::PyArray1::from_vec(py, result.immediate_terminal),
    )?;
    dict.set_item(
        "rollout_terminal",
        numpy::PyArray1::from_vec(py, result.rollout_terminal),
    )?;
    dict.set_item(
        "immediate_rewards",
        numpy::PyArray1::from_vec(py, result.immediate_rewards),
    )?;
    dict.set_item(
        "rollout_rewards",
        numpy::PyArray1::from_vec(py, result.rollout_rewards),
    )?;
    let immediate_eval = PyList::empty(py);
    for row in &result.immediate_eval {
        immediate_eval.append(advanced_eval_to_pydict(py, row)?)?;
    }
    dict.set_item("immediate_eval", immediate_eval)?;
    let rollout_eval = PyList::empty(py);
    for row in &result.rollout_eval {
        rollout_eval.append(advanced_eval_to_pydict(py, row)?)?;
    }
    dict.set_item("rollout_eval", rollout_eval)?;
    dict.set_item("rollout_count", rollout_count)?;
    dict.set_item("rollout_agents", result.rollout_agents)?;
    Ok(dict)
}

fn advanced_eval_to_pydict(py: Python<'_>, result: &eval::EvalBreakdown) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("player", result.player)?;
    dict.set_item("value_01", result.value_01)?;
    dict.set_item("raw_score", result.raw_score)?;
    dict.set_item("confidence", result.confidence)?;

    let terms = PyList::empty(py);
    for term in &result.terms {
        let item = PyDict::new(py);
        item.set_item("name", term.name)?;
        item.set_item("value", term.value)?;
        item.set_item("weight", term.weight)?;
        item.set_item("contribution", term.contribution)?;
        terms.append(item)?;
    }
    dict.set_item("terms", terms)?;

    let quiet = PyList::empty(py);
    for h in &result.quiet {
        let item = PyDict::new(py);
        item.set_item("horizon", h.horizon)?;
        item.set_item("value_01", h.value_01)?;
        item.set_item("ship_margin", h.ship_margin)?;
        item.set_item("prod_margin", h.prod_margin)?;
        item.set_item("planet_margin", h.planet_margin)?;
        item.set_item("terminal", h.terminal)?;
        quiet.append(item)?;
    }
    dict.set_item("quiet", quiet)?;
    dict.set_item("omitted", result.omitted.clone())?;
    Ok(dict.into())
}

#[pymodule]
fn orbit_wars_rs(_py: Python, m: &pyo3::Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VectorizedOrbitWars>()?;
    m.add_class::<VectorizedOrbitWarsV3>()?;
    m.add_class::<OfflineFleetIndex>()?;
    m.add_function(wrap_pyfunction!(offline_invert_seat_action, m)?)?;
    m.add_function(wrap_pyfunction!(offline_extract_episode_v31, m)?)?;
    m.add_function(wrap_pyfunction!(point_to_segment_distance, m)?)?;
    m.add_function(wrap_pyfunction!(convert_v2_action_to_v3, m)?)?;
    m.add_function(wrap_pyfunction!(convert_v3_action_to_v2, m)?)?;
    m.add("OBS_DIM", OBS_DIM)?;
    m.add("ACTION_DIM", ACTION_DIM)?;
    m.add("MAX_PLANETS", MAX_PLANETS)?;
    m.add("MAX_ACTIONS", MAX_ACTIONS)?;
    m.add("PLANET_FEATS", PLANET_FEATS)?;
    m.add("GLOBAL_FEATS", GLOBAL_FEATS)?;
    m.add("MY_PLANET_BLOCK", MY_PLANET_BLOCK)?;
    m.add("ENEMY_PLANET_BLOCK", ENEMY_PLANET_BLOCK)?;
    m.add("TARGET_INDEX_DIM", TARGET_INDEX_DIM)?;
    m.add("SHAPING_SCALE", SHAPING_SCALE)?;
    m.add("SHAPING_GAMMA", SHAPING_GAMMA)?;
    m.add("INVALID_PENALTY", INVALID_PENALTY)?;
    m.add("REWARD_CLIP", REWARD_CLIP)?;
    m.add("V3_SHAPING_SCALE", V3_SHAPING_SCALE)?;
    m.add("V3_SHAPING_GAMMA", V3_SHAPING_GAMMA)?;
    m.add("V3_INVALID_PENALTY", V3_INVALID_PENALTY)?;
    m.add("V3_REWARD_CLIP", V3_REWARD_CLIP)?;
    m.add("BOARD_SIZE", env::BOARD_SIZE)?;
    m.add("CENTER", env::CENTER)?;
    m.add("SUN_RADIUS", env::SUN_RADIUS)?;
    m.add("ROTATION_RADIUS_LIMIT", env::ROTATION_RADIUS_LIMIT)?;
    m.add("COMET_RADIUS", env::COMET_RADIUS)?;
    m.add("COMET_PRODUCTION", env::COMET_PRODUCTION)?;
    m.add("PLANET_CLEARANCE", env::PLANET_CLEARANCE)?;
    m.add("EPISODE_STEPS", env::EPISODE_STEPS)?;
    m.add("SHIP_SPEED", env::SHIP_SPEED)?;
    m.add("COMET_SPEED", env::COMET_SPEED)?;
    m.add("COMET_SPAWN_STEPS", env::COMET_SPAWN_STEPS.to_vec())?;
    m.add("V3_OBS_DIM", V3_OBS_DIM)?;
    m.add("V3_MAX_NORMAL_PLANETS", V3_MAX_NORMAL_PLANETS)?;
    m.add("V3_PLANET_FEATS", V3_PLANET_FEATS)?;
    m.add("V3_GLOBAL_FEATS", V3_GLOBAL_FEATS)?;
    m.add("V3_LAUNCH_CHOICES", V3_LAUNCH_CHOICES)?;
    m.add("V3_SHIP_BUCKETS", V3_SHIP_BUCKETS)?;
    m.add("V3_TARGET_INDEX_DIM", V3_TARGET_INDEX_DIM)?;
    m.add("V3_TARGET_MASK_BLOCK", V3_TARGET_MASK_BLOCK)?;
    m.add("V3_ACTION_DIM", V3_ACTION_DIM)?;
    m.add("V3_ACTION_LOGITS_PER_PLANET", V3_ACTION_LOGITS_PER_PLANET)?;
    m.add("V3_PLAYER_FEATS", V3_PLAYER_FEATS)?;
    m.add("V3_QUADRANT_FEATS", V3_QUADRANT_FEATS)?;
    m.add("V3_BOARDSPEC_FEATS", V3_BOARDSPEC_FEATS)?;
    m.add("V3_EXPANSION_FEATS", V3_EXPANSION_FEATS)?;
    m.add("V3_MAX_EXPANSION_CANDIDATES", V3_MAX_EXPANSION_CANDIDATES)?;
    m.add("V3_MY_PLANET_BLOCK", V3_MY_PLANET_BLOCK)?;
    m.add("V3_ENEMY_PLANET_BLOCK", V3_ENEMY_PLANET_BLOCK)?;
    m.add(
        "V3_USE_START_AWARE_BOARD_SPEC",
        V3_USE_START_AWARE_BOARD_SPEC,
    )?;
    Ok(())
}
