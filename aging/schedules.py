"""Random 8-week aging paths for simulated arms.

Each arm gets its own drift pattern (seeded), with maximum levels taken from
results/max_levels.json (written by scripts/01b_max_levels.py from the sensitivity sweep):
  weak      grows smoothly, W * (week/8)^p, W in [0.3, 1] x max, p in [1, 2] (wear speeds up)
  friction  grows linearly to F in [0, 1] x max
  offset    calibration bumps: each week, each of 3 joints jumps with probability 0.25 by
            N(0, max/2), cumulative, clipped to +-max
  lag       appears at a random week (2 to 12, so about half the arms never get it) and stays
  camera    random walk of the wrist mount, step N(0, max/3) per week per axis, clipped
"""
import numpy as np

WEEKS = list(range(9))   # week 0 to week 8


def arm_path(arm, mx):
    rng = np.random.default_rng(1000 + arm)
    W = rng.uniform(0.3, 1.0) * mx["weak"]
    p = rng.uniform(1.0, 2.0)
    F = rng.uniform(0.0, 1.0) * mx["friction"]
    lag_week = int(rng.integers(2, 13))
    off = np.zeros(3)
    cam = np.zeros(4)   # x mm, y mm, pitch deg, yaw deg
    path = []
    for w in WEEKS:
        if w > 0:
            jump = rng.random(3) < 0.25
            off = np.clip(off + jump * rng.normal(0, mx["offset"] / 2, 3), -mx["offset"], mx["offset"])
            cam = np.clip(cam + rng.normal(0, mx["camera"] / 3, 4), -mx["camera"], mx["camera"])
        o = np.deg2rad(off)
        path.append(dict(
            weak=float(W * (w / 8) ** p),
            friction=float(F * w / 8),
            offset=[0.0, float(o[0]), float(o[1]), float(o[2]), 0.0],
            lag=int(mx["lag"]) if w >= lag_week else 0,
            cam_pos=[float(cam[0]), float(cam[1]), 0.0],
            cam_rot=[0.0, float(cam[2]), float(cam[3])],
        ))
    return path


def restore(ag, factor):
    """Aging dict with one factor set back to new (used for attribution and recalibration)."""
    a = {k: (list(v) if isinstance(v, list) else v) for k, v in ag.items()}
    if factor == "weak":
        a["weak"] = 0.0
    elif factor == "friction":
        a["friction"] = 0.0
    elif factor == "offset":
        a["offset"] = [0.0] * 5
    elif factor == "lag":
        a["lag"] = 0
    elif factor == "camera":
        a["cam_pos"], a["cam_rot"] = [0.0] * 3, [0.0] * 3
    return a


FACTORS = ["weak", "friction", "offset", "lag", "camera"]
