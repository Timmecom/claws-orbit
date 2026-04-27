use crate::env::{
    Planet, BOARD_SIZE, CENTER, COMET_RADIUS, PLANET_CLEARANCE, ROTATION_RADIUS_LIMIT,
    SUN_RADIUS,
};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use std::collections::HashSet;
use std::f64::consts::PI;

pub const MIN_PLANET_GROUPS: usize = 5;
pub const MAX_PLANET_GROUPS: usize = 10;
pub const MIN_STATIC_GROUPS: usize = 3;

#[inline]
fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

struct TmpPlanet {
    x: f64,
    y: f64,
    r: f64,
    ships: f64,
    prod: f64,
}

pub fn generate_planets(out: &mut Vec<Planet>, rng: &mut ChaCha8Rng) {
    out.clear();
    let num_q1 = rng.gen_range(MIN_PLANET_GROUPS..=MAX_PLANET_GROUPS);
    let mut id_counter: usize = 0;

    // Phase 1: static groups
    let mut static_groups = 0usize;
    for _ in 0..5000 {
        if static_groups >= MIN_STATIC_GROUPS {
            break;
        }
        let prod = rng.gen_range(1..=5) as f64;
        let r = 1.0 + prod.ln();
        let angle = rng.gen_range(0.0..(PI / 2.0));
        let min_orbital = ROTATION_RADIUS_LIMIT - r;
        let denom = angle.cos().max(angle.sin());
        let max_orbital = (BOARD_SIZE - CENTER - r) / denom;
        if min_orbital >= max_orbital {
            continue;
        }
        let orbital_r = rng.gen_range(min_orbital..max_orbital);
        let x = CENTER + orbital_r * angle.cos();
        let y = CENTER + orbital_r * angle.sin();

        if x + r > BOARD_SIZE || x - r < 0.0 || y + r > BOARD_SIZE || y - r < 0.0 {
            continue;
        }
        if (BOARD_SIZE - x) - r < 0.0 || (BOARD_SIZE - y) - r < 0.0 {
            continue;
        }
        if (x - CENTER) < r + 5.0 || (y - CENTER) < r + 5.0 {
            continue;
        }
        let s1 = rng.gen_range(5..=99);
        let s2 = rng.gen_range(5..=99);
        let ships = s1.min(s2) as f64;

        let tps = [
            TmpPlanet { x, y, r, ships, prod },
            TmpPlanet { x: BOARD_SIZE - x, y, r, ships, prod },
            TmpPlanet { x, y: BOARD_SIZE - y, r, ships, prod },
            TmpPlanet { x: BOARD_SIZE - x, y: BOARD_SIZE - y, r, ships, prod },
        ];

        let mut valid = true;
        'outer: for tp in &tps {
            for p in out.iter() {
                if dist((p.x, p.y), (tp.x, tp.y)) < p.radius + tp.r + PLANET_CLEARANCE {
                    valid = false;
                    break 'outer;
                }
            }
        }
        if valid {
            for tp in &tps {
                out.push(Planet {
                    id: id_counter,
                    owner: -1,
                    x: tp.x,
                    y: tp.y,
                    radius: tp.r,
                    ships: tp.ships,
                    production: tp.prod,
                    init_x: tp.x,
                    init_y: tp.y,
                    is_comet: false,
                    vx: 0.0,
                    vy: 0.0,
                });
                id_counter += 1;
            }
            static_groups += 1;
        }
    }

    // Phase 1.5: diagonal orbiting group
    for _ in 0..1000 {
        let prod = rng.gen_range(1..=5) as f64;
        let r = 1.0 + prod.ln();
        let min_orbital = SUN_RADIUS + r + 10.0;
        let max_orbital = ROTATION_RADIUS_LIMIT - r;
        if min_orbital >= max_orbital {
            continue;
        }
        let orbital_r = rng.gen_range(min_orbital..max_orbital);
        let x = CENTER + orbital_r * (PI / 4.0).cos();
        let y = CENTER + orbital_r * (PI / 4.0).sin();
        let s1 = rng.gen_range(5..=99);
        let s2 = rng.gen_range(5..=99);
        let ships = s1.min(s2) as f64;

        let tps = [
            TmpPlanet { x, y, r, ships, prod },
            TmpPlanet { x: BOARD_SIZE - x, y, r, ships, prod },
            TmpPlanet { x, y: BOARD_SIZE - y, r, ships, prod },
            TmpPlanet { x: BOARD_SIZE - x, y: BOARD_SIZE - y, r, ships, prod },
        ];

        let mut valid = true;
        'outer: for tp in &tps {
            let tp_orbital = dist((tp.x, tp.y), (CENTER, CENTER));
            for p in out.iter() {
                let p_orbital = dist((p.x, p.y), (CENTER, CENTER));
                let p_is_static = p_orbital + p.radius >= ROTATION_RADIUS_LIMIT;
                if dist((p.x, p.y), (tp.x, tp.y)) < p.radius + tp.r + PLANET_CLEARANCE {
                    valid = false;
                    break 'outer;
                }
                if p_is_static
                    && (tp_orbital - p_orbital).abs() < tp.r + p.radius + PLANET_CLEARANCE
                {
                    valid = false;
                    break 'outer;
                }
            }
        }
        if valid {
            for tp in &tps {
                out.push(Planet {
                    id: id_counter,
                    owner: -1,
                    x: tp.x,
                    y: tp.y,
                    radius: tp.r,
                    ships: tp.ships,
                    production: tp.prod,
                    init_x: tp.x,
                    init_y: tp.y,
                    is_comet: false,
                    vx: 0.0,
                    vy: 0.0,
                });
                id_counter += 1;
            }
            break;
        }
    }

    // Phase 2: random fill
    let mut attempts = 0usize;
    let max_attempts = 5000usize;
    let mut has_orbiting = false;
    while out.len() < num_q1 * 4 || (!has_orbiting && attempts < max_attempts) {
        attempts += 1;
        if attempts >= max_attempts {
            break;
        }
        let prod = rng.gen_range(1..=5) as f64;
        let r = 1.0 + prod.ln();
        let x = rng.gen_range((CENTER + 15.0)..(BOARD_SIZE - r - 5.0));
        let y = rng.gen_range((CENTER + 15.0)..(BOARD_SIZE - r - 5.0));
        let orbital_r = dist((x, y), (CENTER, CENTER));
        if orbital_r < SUN_RADIUS + r + 10.0 {
            continue;
        }
        if orbital_r + r >= ROTATION_RADIUS_LIMIT {
            if x + r > BOARD_SIZE || x - r < 0.0 || y + r > BOARD_SIZE || y - r < 0.0 {
                continue;
            }
        }
        let ships = rng.gen_range(5..=30) as f64;
        let tps = [
            TmpPlanet { x, y, r, ships, prod },
            TmpPlanet { x: BOARD_SIZE - x, y, r, ships, prod },
            TmpPlanet { x, y: BOARD_SIZE - y, r, ships, prod },
            TmpPlanet { x: BOARD_SIZE - x, y: BOARD_SIZE - y, r, ships, prod },
        ];
        let mut valid = true;
        'outer: for tp in &tps {
            let tp_orbital = dist((tp.x, tp.y), (CENTER, CENTER));
            let tp_rot = tp_orbital + tp.r < ROTATION_RADIUS_LIMIT;
            for p in out.iter() {
                let p_orbital = dist((p.x, p.y), (CENTER, CENTER));
                let p_rot = p_orbital + p.radius < ROTATION_RADIUS_LIMIT;
                if dist((p.x, p.y), (tp.x, tp.y)) < p.radius + tp.r + PLANET_CLEARANCE {
                    valid = false;
                    break 'outer;
                }
                if tp_rot != p_rot
                    && (tp_orbital - p_orbital).abs() < tp.r + p.radius + PLANET_CLEARANCE
                {
                    valid = false;
                    break 'outer;
                }
            }
        }
        if valid {
            if orbital_r + r < ROTATION_RADIUS_LIMIT {
                has_orbiting = true;
            }
            for tp in &tps {
                out.push(Planet {
                    id: id_counter,
                    owner: -1,
                    x: tp.x,
                    y: tp.y,
                    radius: tp.r,
                    ships: tp.ships,
                    production: tp.prod,
                    init_x: tp.x,
                    init_y: tp.y,
                    is_comet: false,
                    vx: 0.0,
                    vy: 0.0,
                });
                id_counter += 1;
            }
        }
    }
}

/// Returns 4 symmetric paths on success, each a Vec<(x,y)>.
/// `initial_planets` entries are (id, init_x, init_y, radius).
pub fn generate_comet_paths(
    initial_planets: &[(usize, f64, f64, f64)],
    angular_velocity: f64,
    spawn_step: usize,
    comet_ids: &HashSet<usize>,
    comet_speed: f64,
    rng: &mut ChaCha8Rng,
) -> Option<Vec<Vec<(f64, f64)>>> {
    // Classify planets once
    let mut stat: Vec<(f64, f64, f64)> = Vec::new();
    let mut orb: Vec<(f64, f64, f64)> = Vec::new();
    for (id, x, y, r) in initial_planets.iter() {
        if comet_ids.contains(id) {
            continue;
        }
        let pr = ((x - CENTER).powi(2) + (y - CENTER).powi(2)).sqrt();
        if pr + r < ROTATION_RADIUS_LIMIT {
            orb.push((*x, *y, *r));
        } else {
            stat.push((*x, *y, *r));
        }
    }
    let orb_info: Vec<(f64, f64, f64)> = orb
        .iter()
        .map(|(x, y, r)| {
            let rr = ((x - CENTER).powi(2) + (y - CENTER).powi(2)).sqrt();
            let ang = (y - CENTER).atan2(x - CENTER);
            (rr, ang, *r)
        })
        .collect();

    for _ in 0..300 {
        let e = rng.gen_range(0.75_f64..0.93);
        let a = rng.gen_range(60.0_f64..150.0);
        let perihelion = a * (1.0 - e);
        if perihelion < SUN_RADIUS + COMET_RADIUS {
            continue;
        }
        let b = a * (1.0 - e * e).sqrt();
        let c_val = a * e;
        let phi = rng.gen_range((PI / 6.0)..(PI / 3.0));
        let cos_phi = phi.cos();
        let sin_phi = phi.sin();

        let num = 5000usize;
        let mut dense_x = Vec::with_capacity(num);
        let mut dense_y = Vec::with_capacity(num);
        for i in 0..num {
            let t = 0.3 * PI + 1.4 * PI * (i as f64) / (num as f64 - 1.0);
            let ex = c_val + a * t.cos();
            let ey = b * t.sin();
            let dx = CENTER + ex * cos_phi - ey * sin_phi;
            let dy = CENTER + ex * sin_phi + ey * cos_phi;
            dense_x.push(dx);
            dense_y.push(dy);
        }

        // Arc-length resample
        let mut cumlen = vec![0.0f64; num];
        for i in 1..num {
            let seg = ((dense_x[i] - dense_x[i - 1]).powi(2)
                + (dense_y[i] - dense_y[i - 1]).powi(2))
            .sqrt();
            cumlen[i] = cumlen[i - 1] + seg;
        }
        let max_len = cumlen[num - 1];
        let mut path_idx: Vec<usize> = vec![0];
        if max_len >= comet_speed {
            let num_samples = (max_len / comet_speed).floor() as usize;
            // binary search cumlen for each target
            let mut start = 0;
            for k in 1..=num_samples {
                let target = comet_speed * k as f64;
                // left bisect
                let (mut lo, mut hi) = (start, num);
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if cumlen[mid] < target {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                path_idx.push(lo.min(num - 1));
                start = lo.saturating_sub(1);
            }
        }

        let path_x: Vec<f64> = path_idx.iter().map(|&i| dense_x[i]).collect();
        let path_y: Vec<f64> = path_idx.iter().map(|&i| dense_y[i]).collect();
        let n = path_x.len();
        let on_board: Vec<bool> = (0..n)
            .map(|i| {
                path_x[i] >= 0.0
                    && path_x[i] <= BOARD_SIZE
                    && path_y[i] >= 0.0
                    && path_y[i] <= BOARD_SIZE
            })
            .collect();
        if !on_board.iter().any(|&v| v) {
            continue;
        }
        let board_start = on_board.iter().position(|&v| v).unwrap();
        let board_end = n - 1 - on_board.iter().rev().position(|&v| v).unwrap();
        let visible_len = board_end - board_start + 1;
        if !(5..=40).contains(&visible_len) {
            continue;
        }
        let vx: Vec<f64> = path_x[board_start..=board_end].to_vec();
        let vy: Vec<f64> = path_y[board_start..=board_end].to_vec();
        let v = vx.len();

        // Sun check
        let mut hit_sun = false;
        for i in 0..v {
            let d2 = (vx[i] - CENTER).powi(2) + (vy[i] - CENTER).powi(2);
            if d2 < (SUN_RADIUS + COMET_RADIUS).powi(2) {
                hit_sun = true;
                break;
            }
        }
        if hit_sun {
            continue;
        }

        let buf = COMET_RADIUS + 0.5;
        // Static planets: 4 sym points per position
        let mut static_hit = false;
        'stat_loop: for i in 0..v {
            let sx = [vx[i], BOARD_SIZE - vx[i], vx[i], BOARD_SIZE - vx[i]];
            let sy = [vy[i], vy[i], BOARD_SIZE - vy[i], BOARD_SIZE - vy[i]];
            for k in 0..4 {
                for (px, py, pr) in &stat {
                    let d2 = (sx[k] - px).powi(2) + (sy[k] - py).powi(2);
                    if d2 < (pr + buf).powi(2) {
                        static_hit = true;
                        break 'stat_loop;
                    }
                }
            }
        }
        if static_hit {
            continue;
        }

        // Orbiting planets: positions change with game_step
        let mut orb_hit = false;
        if !orb_info.is_empty() {
            'orb_loop: for i in 0..v {
                let game_step = i as f64 + (spawn_step as f64 - 1.0);
                let sx = [vx[i], BOARD_SIZE - vx[i], vx[i], BOARD_SIZE - vx[i]];
                let sy = [vy[i], vy[i], BOARD_SIZE - vy[i], BOARD_SIZE - vy[i]];
                for (rr, ang0, pr) in &orb_info {
                    let cur_angle = ang0 + angular_velocity * game_step;
                    let opx = CENTER + rr * cur_angle.cos();
                    let opy = CENTER + rr * cur_angle.sin();
                    for k in 0..4 {
                        let d2 = (sx[k] - opx).powi(2) + (sy[k] - opy).powi(2);
                        if d2 < (pr + COMET_RADIUS).powi(2) {
                            orb_hit = true;
                            break 'orb_loop;
                        }
                    }
                }
            }
        }
        if orb_hit {
            continue;
        }

        // Build 4 symmetric paths
        let p1: Vec<(f64, f64)> = vx.iter().zip(vy.iter()).map(|(x, y)| (*x, *y)).collect();
        let p2: Vec<(f64, f64)> = vx
            .iter()
            .zip(vy.iter())
            .map(|(x, y)| (BOARD_SIZE - x, *y))
            .collect();
        let p3: Vec<(f64, f64)> = vx
            .iter()
            .zip(vy.iter())
            .map(|(x, y)| (*x, BOARD_SIZE - y))
            .collect();
        let p4: Vec<(f64, f64)> = vx
            .iter()
            .zip(vy.iter())
            .map(|(x, y)| (BOARD_SIZE - x, BOARD_SIZE - y))
            .collect();
        return Some(vec![p1, p2, p3, p4]);
    }
    None
}
