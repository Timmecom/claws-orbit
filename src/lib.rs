mod env;
mod gen;

use env::{
    CometGroup, Fleet, OrbitEnv, Planet, RolloutScratch, ACTION_DIM, ENEMY_PLANET_BLOCK,
    GLOBAL_FEATS, INVALID_PENALTY, MAX_ACTIONS, MAX_PLANETS, MY_PLANET_BLOCK, OBS_DIM,
    PLANET_FEATS, REWARD_CLIP, SHAPING_GAMMA, SHAPING_SCALE, TARGET_INDEX_DIM,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArray4,
};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::cell::RefCell;

// One `RolloutScratch` per Rayon worker thread — allocated once, reused forever.
thread_local! {
    static ROLLOUT_SCRATCH: RefCell<RolloutScratch> = RefCell::new(RolloutScratch::new());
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
    pub fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<&'py PyArray3<f32>> {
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
        let rew_arr: &PyArray2<f32> = reward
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
    ) -> PyResult<&'py PyArray3<f32>> {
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
            );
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
            );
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
            );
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
                    path.append(PyTuple::new(py, &[x.into_py(py), y.into_py(py)]))?;
                }
                paths.append(path)?;
            }
            let ids = PyList::new(py, g.planet_ids.iter().map(|i| i.into_py(py)));
            let tup = PyTuple::new(py, &[ids.into(), paths.into(), g.path_index.into_py(py)]);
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
        Ok(obs.into_pyarray(py).to_owned())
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
            ))?;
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
                            *succ_slot = env.rewards[learner_idx] > 0.0;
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
                            *succ_slot = env.done && env.rewards[learner_idx] > 0.0;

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
                            *succ_slot = env.done && env.rewards[learner_idx] > 0.0;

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
                            *succ_slot = env.done && env.rewards[learner_idx] > 0.0;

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
                            *succ_slot = env.done && env.rewards[learner_idx] > 0.0;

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
    ) -> PyResult<&'py numpy::PyArray4<f32>> {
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
    ) -> PyResult<&'py numpy::PyArray4<f32>> {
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

/// Compute predicted planet positions for each timestep in [0, horizon].
///
/// Returns a (horizon+1, P, 2) C-contiguous float64 array.
/// Mirrors `_predict_planet_positions` in submissions/_main_template.py exactly.
#[pyfunction]
fn rs_predict_planet_positions<'py>(
    py: Python<'py>,
    p_x: PyReadonlyArray1<f64>,
    p_y: PyReadonlyArray1<f64>,
    init_xy: PyReadonlyArray2<f64>,
    is_comet: PyReadonlyArray1<bool>,
    p_radius: PyReadonlyArray1<f64>,
    comet_paths: Vec<Option<Vec<(f64, f64)>>>,
    comet_base_indices: Vec<i64>,
    angular_velocity: f64,
    horizon: usize,
) -> PyResult<&'py PyArray3<f64>> {
    use env::{CENTER, ROTATION_RADIUS_LIMIT};

    let px = p_x.as_array();
    let py_arr = p_y.as_array();
    let init = init_xy.as_array();
    let comet = is_comet.as_array();
    let radius = p_radius.as_array();
    let n_planets = px.len();

    // Precompute per-planet rotation state (matches Python's vectorised check)
    let mut rotates = vec![false; n_planets];
    let mut cur_angle = vec![0.0f64; n_planets];
    let mut orbit_r = vec![0.0f64; n_planets];

    for i in 0..n_planets {
        if comet[i] {
            continue;
        }
        let init_dx = init[[i, 0]] - CENTER;
        let init_dy = init[[i, 1]] - CENTER;
        let init_r = (init_dx * init_dx + init_dy * init_dy).sqrt();
        if init_r + radius[i] < ROTATION_RADIUS_LIMIT {
            let cx_now = px[i] - CENTER;
            let cy_now = py_arr[i] - CENTER;
            let r_now = (cx_now * cx_now + cy_now * cy_now).sqrt();
            if r_now > 1e-6 {
                rotates[i] = true;
                cur_angle[i] = cy_now.atan2(cx_now);
                orbit_r[i] = r_now;
            }
        }
    }

    // Output in C-contiguous order: out[t, i, coord] = out[t*n*2 + i*2 + coord]
    let mut out = vec![0.0f64; (horizon + 1) * n_planets * 2];

    for t in 0..=(horizon) {
        let t_base = t * n_planets * 2;
        for i in 0..n_planets {
            let base = t_base + i * 2;
            if comet[i] {
                match comet_paths.get(i).and_then(|opt| opt.as_deref()) {
                    Some(path) if !path.is_empty() => {
                        let bi = comet_base_indices.get(i).copied().unwrap_or(0);
                        let future_idx =
                            (bi + t as i64).clamp(0, path.len() as i64 - 1) as usize;
                        out[base] = path[future_idx].0;
                        out[base + 1] = path[future_idx].1;
                    }
                    _ => {
                        out[base] = px[i];
                        out[base + 1] = py_arr[i];
                    }
                }
            } else if rotates[i] {
                let angle_t = cur_angle[i] + angular_velocity * t as f64;
                out[base] = CENTER + orbit_r[i] * angle_t.cos();
                out[base + 1] = CENTER + orbit_r[i] * angle_t.sin();
            } else {
                out[base] = px[i];
                out[base + 1] = py_arr[i];
            }
        }
    }

    Ok(out
        .into_pyarray(py)
        .reshape([(horizon + 1), n_planets, 2])
        .unwrap())
}

/// Compute per-planet inbound fleet counts for each owner slot [0..5].
///
/// `planet_pos` must be the C-contiguous (horizon+1, P, 2) array returned by
/// `rs_predict_planet_positions`. Returns (P, 5) int64 inbound counts.
/// Mirrors the inbound fleet simulation loop in submissions/_main_template.py.
#[pyfunction]
fn rs_inbound_counts<'py>(
    py: Python<'py>,
    f_x: PyReadonlyArray1<f64>,
    f_y: PyReadonlyArray1<f64>,
    f_angle: PyReadonlyArray1<f64>,
    f_ships: PyReadonlyArray1<f64>,
    f_owner: PyReadonlyArray1<i64>,
    planet_pos: PyReadonlyArray3<f64>,
    p_radius: PyReadonlyArray1<f64>,
    horizon: usize,
) -> PyResult<&'py PyArray2<i64>> {
    let fx_s = f_x.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("f_x must be C-contiguous")
    })?;
    let fy_s = f_y.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("f_y must be C-contiguous")
    })?;
    let fa_s = f_angle.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("f_angle must be C-contiguous")
    })?;
    let fs_s = f_ships.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("f_ships must be C-contiguous")
    })?;
    let fo_s = f_owner.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("f_owner must be C-contiguous")
    })?;
    let pos_s = planet_pos.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("planet_pos must be C-contiguous")
    })?;
    let rad_s = p_radius.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("p_radius must be C-contiguous")
    })?;

    let n_fleets = fx_s.len();
    let n_planets = rad_s.len();
    let sun_r2 = env::SUN_RADIUS * env::SUN_RADIUS;

    // Output: inbound[pi * 5 + o_i]
    let mut inbound = vec![0i64; n_planets * 5];

    for fi in 0..n_fleets {
        let sp = env::fleet_speed(fs_s[fi]);
        let mut fx = fx_s[fi];
        let mut fy = fy_s[fi];
        let dx_step = fa_s[fi].cos() * sp;
        let dy_step = fa_s[fi].sin() * sp;
        let o_i = fo_s[fi].clamp(0, 4) as usize;
        let mut seen = vec![false; n_planets];

        for t in 1..=horizon {
            let nx = fx + dx_step;
            let ny = fy + dy_step;

            if nx < 0.0 || nx > env::BOARD_SIZE || ny < 0.0 || ny > env::BOARD_SIZE {
                break;
            }
            if env::point_segment_dist_sq(env::CENTER, env::CENTER, fx, fy, nx, ny) < sun_r2 {
                break;
            }

            // pos_s layout: (horizon+1, n_planets, 2) C-contiguous
            let prev_t = t - 1;
            for pi in 0..n_planets {
                if seen[pi] {
                    continue;
                }
                let p0_base = prev_t * n_planets * 2 + pi * 2;
                let p1_base = t * n_planets * 2 + pi * 2;
                let p0x = pos_s[p0_base];
                let p0y = pos_s[p0_base + 1];
                let p1x = pos_s[p1_base];
                let p1y = pos_s[p1_base + 1];
                if env::swept_pair_hit(fx, fy, nx, ny, p0x, p0y, p1x, p1y, rad_s[pi]) {
                    seen[pi] = true;
                    inbound[pi * 5 + o_i] += 1;
                }
            }

            fx = nx;
            fy = ny;
        }
    }

    Ok(inbound
        .into_pyarray(py)
        .reshape([n_planets, 5])
        .unwrap())
}

/// Run `n_steps` random-action steps from `base` and return the rollout score.
/// `check1` and `check2` are absolute simulation-step indices (1-indexed, step 1 =
/// the candidate-action step that was already applied before this call).
fn run_random_rollout(
    base: &OrbitEnv,
    player_id: usize,
    n_steps: usize,
    weighted: bool,
    check1: usize,
    check2: usize,
    rng: &mut ChaCha8Rng,
    scratch: &mut RolloutScratch,
) -> f64 {
    let mut env = base.clone();
    let n_agents = env.num_agents;
    // Action buffers: heap-allocated once per rollout, not per step.
    let mut bufs: Vec<Vec<f64>> = (0..n_agents).map(|_| vec![0.0f64; ACTION_DIM]).collect();
    let mut v1 = -1.0f64;
    let mut v2 = -1.0f64;
    let mut v3 = env::binary_score(&env, player_id);

    for step in 1..=n_steps {
        if env.done {
            break;
        }
        for pid in 0..n_agents {
            env::fill_random_raw_actions(&env, pid, rng, &mut bufs[pid]);
        }
        // Stack-allocated array of slice refs — zero heap allocation.
        // All mutable borrows of bufs ended above; immutable borrows here are valid.
        let refs: [&[f64]; 4] = [
            bufs.get(0).map(|v| v.as_slice()).unwrap_or(&[]),
            bufs.get(1).map(|v| v.as_slice()).unwrap_or(&[]),
            bufs.get(2).map(|v| v.as_slice()).unwrap_or(&[]),
            bufs.get(3).map(|v| v.as_slice()).unwrap_or(&[]),
        ];
        env.step_fast(&refs[..n_agents], scratch);

        let score = if env.done {
            if env.rewards[player_id] > 0.0 {
                1.0
            } else {
                0.0
            }
        } else {
            env::binary_score(&env, player_id)
        };

        if weighted {
            // step here is 1-indexed relative to this random phase; absolute sim-step = step + 1
            let abs_step = step + 1;
            if abs_step == check1 && v1 < 0.0 {
                v1 = score;
            }
            if abs_step == check2 && v2 < 0.0 {
                v2 = score;
            }
        }
        v3 = score;

        if env.done {
            break;
        }
    }

    // Fill unset checkpoints with last score
    if v1 < 0.0 {
        v1 = v3;
    }
    if v2 < 0.0 {
        v2 = v3;
    }

    if weighted {
        0.2 * v1 + 0.3 * v2 + 0.4 * v3
    } else {
        v3
    }
}

/// MCTS-style rollout evaluation for packaged Kaggle submissions.
///
/// For each of `my_candidates` actions (M actions for `player_id`):
///   1. Apply the candidate action + `opponent_actions` simultaneously (one step).
///   2. Run `n_rollouts` independent random-play continuations for `horizon - 1` more steps.
///   3. Return the mean rollout score across all `n_rollouts`.
///
/// Scoring (per rollout): binary win/loss (1.0/0.0) at step `horizon` unless
/// `weighted_scoring` is set, in which case `0.2·V(Y/3) + 0.3·V(2Y/3) + 0.4·V(Y)`.
///
/// All M×X rollouts run in parallel via Rayon (GIL released for the full computation).
#[pyfunction]
#[pyo3(signature = (
    planets, init_xy, fleets, comet_groups,
    step_count, angular_velocity, num_agents, player_id,
    my_candidates, opponent_actions,
    n_rollouts, horizon, weighted_scoring, base_seed
))]
#[allow(clippy::too_many_arguments)]
fn rs_mcts_rollout(
    py: Python<'_>,
    planets: Vec<(usize, i32, f64, f64, f64, f64, f64)>,
    init_xy: PyReadonlyArray2<f64>,
    fleets: Vec<(usize, i32, f64, f64, f64, usize, f64)>,
    comet_groups: Vec<(Vec<usize>, Vec<Vec<(f64, f64)>>, i64)>,
    step_count: usize,
    angular_velocity: f64,
    num_agents: usize,
    player_id: usize,
    my_candidates: Vec<Vec<(f64, f64, f64)>>,
    opponent_actions: Vec<(usize, Vec<(f64, f64, f64)>)>,
    n_rollouts: usize,
    horizon: usize,
    weighted_scoring: bool,
    base_seed: u64,
) -> PyResult<Py<PyArray1<f64>>> {
    let init_xy_s = init_xy.as_slice()?;
    // Safety: reshape raw f64 slice into &[[f64; 2]] view
    let n_planets = planets.len();
    if init_xy_s.len() != n_planets * 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "init_xy must have shape (n_planets, 2)",
        ));
    }
    let init_xy_pairs: Vec<[f64; 2]> = init_xy_s
        .chunks_exact(2)
        .map(|c| [c[0], c[1]])
        .collect();

    let m = my_candidates.len();
    if m == 0 {
        let scores: Vec<f64> = vec![];
        return Ok(Python::with_gil(|py| scores.into_pyarray(py).into()));
    }

    let horizon = horizon.max(1);
    let check1 = horizon / 3;
    let check2 = 2 * horizon / 3;

    let scores: Vec<f64> = py.allow_threads(|| {
        // Reconstruct base game state once
        let env_start = OrbitEnv::from_rollout_state(
            &planets,
            &init_xy_pairs,
            &fleets,
            &comet_groups,
            step_count,
            angular_velocity,
            num_agents,
            base_seed,
        );

        // Pre-build flat action buffers for each opponent (raw planet_id/angle/ships format)
        let opp_bufs: Vec<(usize, Vec<f64>)> = opponent_actions
            .iter()
            .map(|(opp_pid, moves)| {
                let mut buf = vec![-1.0f64; ACTION_DIM];
                for (k, &(planet_id, angle, ships)) in moves.iter().take(MAX_ACTIONS).enumerate() {
                    buf[k * 3] = planet_id;
                    buf[k * 3 + 1] = angle;
                    buf[k * 3 + 2] = ships;
                }
                (*opp_pid, buf)
            })
            .collect();

        // Step 1 per candidate: apply candidate + opponent actions → M post-step-1 states
        let after_step1: Vec<OrbitEnv> = my_candidates
            .par_iter()
            .map(|cand| {
                let mut env = env_start.clone();
                // Build per-player action arrays (all no-op sentinel to start)
                let mut all_actions: Vec<Vec<f64>> =
                    (0..num_agents).map(|_| vec![-1.0f64; ACTION_DIM]).collect();
                // Our candidate
                for (k, &(planet_id, angle, ships)) in cand.iter().take(MAX_ACTIONS).enumerate() {
                    all_actions[player_id][k * 3] = planet_id;
                    all_actions[player_id][k * 3 + 1] = angle;
                    all_actions[player_id][k * 3 + 2] = ships;
                }
                // Opponents
                for (opp_pid, buf) in &opp_bufs {
                    if *opp_pid < num_agents {
                        all_actions[*opp_pid].copy_from_slice(buf);
                    }
                }
                let refs: Vec<&[f64]> = all_actions.iter().map(|v| v.as_slice()).collect();
                env.step(&refs);
                env
            })
            .collect();

        // M × X rollout tasks in parallel
        let tasks: Vec<(usize, usize)> = (0..m)
            .flat_map(|ci| (0..n_rollouts).map(move |ri| (ci, ri)))
            .collect();

        let results: Vec<(usize, f64)> = tasks
            .par_iter()
            .map(|&(ci, ri)| {
                let seed = base_seed.wrapping_add(ci as u64 * 100_000 + ri as u64 + 1);
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                // Use the per-thread pre-allocated scratch — zero heap alloc per rollout.
                let score = ROLLOUT_SCRATCH.with(|s| {
                    let mut scratch = s.borrow_mut();
                    run_random_rollout(
                        &after_step1[ci],
                        player_id,
                        horizon.saturating_sub(1),
                        weighted_scoring,
                        check1,
                        check2,
                        &mut rng,
                        &mut scratch,
                    )
                });
                (ci, score)
            })
            .collect();

        // Average scores per candidate
        let mut sums = vec![0.0f64; m];
        let mut counts = vec![0usize; m];
        for (ci, score) in results {
            sums[ci] += score;
            counts[ci] += 1;
        }
        sums.iter()
            .zip(counts.iter())
            .map(|(&s, &c)| if c > 0 { s / c as f64 } else { 0.0 })
            .collect()
    });

    Ok(Python::with_gil(|py| scores.into_pyarray(py).into()))
}

#[pymodule]
fn orbit_wars_rs(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<VectorizedOrbitWars>()?;
    m.add_function(wrap_pyfunction!(point_to_segment_distance, m)?)?;
    m.add_function(wrap_pyfunction!(rs_predict_planet_positions, m)?)?;
    m.add_function(wrap_pyfunction!(rs_inbound_counts, m)?)?;
    m.add_function(wrap_pyfunction!(rs_mcts_rollout, m)?)?;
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
    Ok(())
}
