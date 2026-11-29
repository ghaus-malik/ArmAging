"""Stage 1: each aging factor alone, at increasing levels, for the three frozen policies.
Also checks that week 0 of the aged env (robot gravity on) matches Squint's own env."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aging.common import RES, CKPT, evaluate, save_json, load_json, log  # noqa: E402

N_EP = int(os.environ.get("N_EP", "512"))
LOG = os.path.join(RES, "log_sensitivity.txt")
POLICIES = [os.path.join(CKPT, f"lift_s{s}.pt") for s in (1, 2, 3)]


def deg(x):
    return x * 3.14159265 / 180


LEVELS = {
    "weak": [(w, dict(weak=w)) for w in (0.0, 0.5, 0.8, 0.9, 0.95, 0.97, 0.99)],
    "friction": [(f, dict(friction=f)) for f in (0.0, 0.2, 0.5, 1.0, 2.0)],
    # offset on shoulder_lift, elbow_flex and wrist_flex (degrees)
    "offset": [(d, dict(offset=[0.0, deg(d), deg(d), deg(d), 0.0])) for d in (0, 1, 2, 3, 5, 8)],
    "lag": [(l, dict(lag=l)) for l in (0, 1, 2, 3)],
    # camera mount drift: d mm in x and y and d degrees in pitch and yaw
    "camera": [(d, dict(cam_pos=[d, d, 0.0], cam_rot=[0.0, d, d])) for d in (0, 1, 2, 4, 6, 10)],
}


def main():
    out_path = os.path.join(RES, "sensitivity.json")
    res = load_json(out_path) if os.path.exists(out_path) else {}
    for factor, levels in LEVELS.items():
        for lvl, ag in levels:
            for pi, ck in enumerate(POLICIES):
                key = f"{factor}|{lvl}|s{pi + 1}"
                if key in res:
                    continue
                r = evaluate(ck, ag, n_episodes=N_EP, seed=pi)
                res[key] = dict(factor=factor, level=lvl, policy=pi + 1, aging=ag, **r)
                save_json(res, out_path)
                log(f"{key}: success {r['success']:.3f} once {r['success_once']:.3f} "
                    f"track {r['tracking_error']:.4f}", LOG)


if __name__ == "__main__":
    main()
