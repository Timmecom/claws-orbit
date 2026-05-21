"""
Geometry helpers for Orbit Wars.

Constants:
  SUN_CENTER, SUN_RADIUS: the star at the middle of the board
  BOARD_SIZE: 100 x 100 playing field

All coordinates follow the game convention:
  origin at top-left, x right, y down
  0 rad = +x (right), pi/2 rad = +y (down)
"""

import math

SUN_CENTER = (50.0, 50.0)
SUN_RADIUS = 10.0
BOARD_SIZE = 100.0


def distance(a, b):
    """Euclidean distance between two objects with .x and .y (or tuples)."""
    ax, ay = (a.x, a.y) if hasattr(a, "x") else a
    bx, by = (b.x, b.y) if hasattr(b, "x") else b
    return math.hypot(ax - bx, ay - by)


def angle_to(src, dst):
    """Angle in radians from src to dst (suitable for fleet launch)."""
    sx, sy = (src.x, src.y) if hasattr(src, "x") else src
    dx, dy = (dst.x, dst.y) if hasattr(dst, "x") else dst
    return math.atan2(dy - sy, dx - sx)


def crosses_sun(x1, y1, x2, y2, buffer=1.0):
    """Does the segment (x1,y1)->(x2,y2) come within SUN_RADIUS+buffer of the sun?

    Use a buffer > 0 to be conservative: fleets that graze the sun are destroyed.
    """
    cx, cy = SUN_CENTER
    dx, dy = x2 - x1, y2 - y1
    length_squared = dx * dx + dy * dy
    if length_squared == 0.0:
        return False
    # Closest point on segment to the sun
    t = max(0.0, min(1.0, ((cx - x1) * dx + (cy - y1) * dy) / length_squared))
    px, py = x1 + t * dx, y1 + t * dy
    closest_dist_squared = (px - cx) ** 2 + (py - cy) ** 2
    return closest_dist_squared < (SUN_RADIUS + buffer) ** 2


def rotate_point(x, y, angle, center=SUN_CENTER):
    """Rotate (x, y) by `angle` radians around `center`."""
    cx, cy = center
    ca, sa = math.cos(angle), math.sin(angle)
    dx, dy = x - cx, y - cy
    return cx + dx * ca - dy * sa, cy + dx * sa + dy * ca


def in_bounds(x, y, margin=0.0):
    """Is (x, y) inside the 100x100 playing field?"""
    return margin <= x <= BOARD_SIZE - margin and margin <= y <= BOARD_SIZE - margin


def distance_to_sun(obj):
    """Distance from an object's center to the sun's center."""
    x, y = (obj.x, obj.y) if hasattr(obj, "x") else obj
    return math.hypot(x - SUN_CENTER[0], y - SUN_CENTER[1])
