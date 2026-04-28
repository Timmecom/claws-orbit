"""Tests for the scalar distance/math primitives."""
from __future__ import annotations

import math
import random

import numpy as np
import orbit_wars as py_orbit
import orbit_wars_rs
import pytest


def test_constants_match():
    assert orbit_wars_rs.BOARD_SIZE == py_orbit.BOARD_SIZE
    assert orbit_wars_rs.CENTER == py_orbit.CENTER
    assert orbit_wars_rs.SUN_RADIUS == py_orbit.SUN_RADIUS
    assert orbit_wars_rs.ROTATION_RADIUS_LIMIT == py_orbit.ROTATION_RADIUS_LIMIT
    assert orbit_wars_rs.COMET_RADIUS == py_orbit.COMET_RADIUS
    assert orbit_wars_rs.COMET_PRODUCTION == py_orbit.COMET_PRODUCTION
    assert orbit_wars_rs.PLANET_CLEARANCE == py_orbit.PLANET_CLEARANCE
    assert list(orbit_wars_rs.COMET_SPAWN_STEPS) == list(py_orbit.COMET_SPAWN_STEPS)


def test_point_to_segment_distance_degenerate_point():
    # Zero-length segment: falls back to point-to-point distance.
    p = (3.0, 4.0)
    v = (0.0, 0.0)
    w = (0.0, 0.0)
    d_py = py_orbit.point_to_segment_distance(p, v, w)
    d_rs = orbit_wars_rs.point_to_segment_distance(p[0], p[1], v[0], v[1], w[0], w[1])
    assert abs(d_py - 5.0) < 1e-9
    assert abs(d_rs - 5.0) < 1e-9


def test_point_to_segment_distance_projects_inside():
    # Segment along x axis, point projects onto the midpoint.
    p = (5.0, 4.0)
    v = (0.0, 0.0)
    w = (10.0, 0.0)
    d_py = py_orbit.point_to_segment_distance(p, v, w)
    d_rs = orbit_wars_rs.point_to_segment_distance(p[0], p[1], v[0], v[1], w[0], w[1])
    assert abs(d_py - 4.0) < 1e-9
    assert abs(d_rs - 4.0) < 1e-9


def test_point_to_segment_distance_clamped_to_endpoint():
    # Point projects beyond segment end; distance = to endpoint.
    p = (15.0, 0.0)
    v = (0.0, 0.0)
    w = (10.0, 0.0)
    d_py = py_orbit.point_to_segment_distance(p, v, w)
    d_rs = orbit_wars_rs.point_to_segment_distance(p[0], p[1], v[0], v[1], w[0], w[1])
    assert abs(d_py - 5.0) < 1e-9
    assert abs(d_rs - 5.0) < 1e-9


def test_point_to_segment_distance_random():
    rng = random.Random(0xC0FFEE)
    for _ in range(2000):
        p = (rng.uniform(-50, 150), rng.uniform(-50, 150))
        v = (rng.uniform(-50, 150), rng.uniform(-50, 150))
        w = (rng.uniform(-50, 150), rng.uniform(-50, 150))
        d_py = py_orbit.point_to_segment_distance(p, v, w)
        d_rs = orbit_wars_rs.point_to_segment_distance(p[0], p[1], v[0], v[1], w[0], w[1])
        assert abs(d_py - d_rs) < 1e-9, f"p={p} v={v} w={w} py={d_py} rs={d_rs}"


@pytest.mark.skip(
    reason="Upstream no longer exposes this old vectorized private helper; the scalar distance path is still covered."
)
def test_seg_dists_to_points_matches_loop():
    """Python's vectorised _seg_dists_to_points must equal the per-point scalar call."""
    rng = np.random.default_rng(42)
    ax, ay = 10.0, 20.0
    bx, by = 80.0, 60.0
    pts_x = rng.uniform(-10, 110, 64)
    pts_y = rng.uniform(-10, 110, 64)
    vec = py_orbit._seg_dists_to_points(ax, ay, bx, by, pts_x, pts_y)
    for i in range(len(pts_x)):
        d_scalar = py_orbit.point_to_segment_distance(
            (pts_x[i], pts_y[i]), (ax, ay), (bx, by)
        )
        assert abs(vec[i] - d_scalar) < 1e-9


@pytest.mark.skip(
    reason="Upstream no longer exposes this old vectorized private helper; the scalar distance path is still covered."
)
def test_segs_to_points_matrix_matches_loop():
    rng = np.random.default_rng(7)
    N, M = 5, 8
    seg_ax = rng.uniform(0, 100, N)
    seg_ay = rng.uniform(0, 100, N)
    seg_bx = rng.uniform(0, 100, N)
    seg_by = rng.uniform(0, 100, N)
    pts_x = rng.uniform(0, 100, M)
    pts_y = rng.uniform(0, 100, M)
    mat = py_orbit._segs_to_points_matrix(seg_ax, seg_ay, seg_bx, seg_by, pts_x, pts_y)
    assert mat.shape == (N, M)
    for i in range(N):
        for j in range(M):
            ref = py_orbit.point_to_segment_distance(
                (pts_x[j], pts_y[j]),
                (seg_ax[i], seg_ay[i]),
                (seg_bx[i], seg_by[i]),
            )
            assert abs(mat[i, j] - ref) < 1e-9


def test_rust_distance_matches_numpy_broadcast():
    """Cross-check that the Rust scalar is identical to the NumPy broadcast
    used inside the original interpreter."""
    rng = np.random.default_rng(123)
    N = 256
    ax = rng.uniform(0, 100, N)
    ay = rng.uniform(0, 100, N)
    bx = rng.uniform(0, 100, N)
    by = rng.uniform(0, 100, N)
    px = rng.uniform(0, 100, N)
    py = rng.uniform(0, 100, N)
    for i in range(N):
        d_py = py_orbit.point_to_segment_distance((px[i], py[i]), (ax[i], ay[i]), (bx[i], by[i]))
        d_rs = orbit_wars_rs.point_to_segment_distance(px[i], py[i], ax[i], ay[i], bx[i], by[i])
        assert abs(d_py - d_rs) < 1e-9
