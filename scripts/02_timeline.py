"""Stage 2: random 8-week aging paths for N_ARMS simulated arms.
Each week: success of the three frozen policies (N_EP episodes each) and the daily probe
(tracking error, lag, wrist-image change at the home pose vs week 0).
Week 8: restore one factor at a time (attribution: success gained by fixing that factor)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aging.common import RES, CKPT, evaluate, probe, save_json, load_json, log  # noqa: E402
from aging.schedules import arm_path, restore, FACTORS, WEEKS  # noqa: E402

N_ARMS = int(os.environ.get("N_ARMS", "20"))
N_EP = int(os.environ.get("N_EP", "256"))
LOG = os.path.join(RES, "log_timeline.txt")
POL = {f"s{s}": os.path.join(CKPT, f"lift_s{s}.pt") for s in (1, 2, 3)}


def main():
    mx = load_json(os.path.join(RES, "max_levels.json"))["max_levels"]
    os.makedirs(os.path.join(RES, "timeline"), exist_ok=True)
    ref_path = os.path.join(RES, "probe_week0.npz")
    if not os.path.exists(ref_path):
        imgs = [probe({}, seed=123)["home_image"] for _ in range(3)]
        p0 = probe({}, seed=123)
        noise = float(np.mean([np.abs(imgs[i] - imgs[j]).mean() for i in range(3) for j in range(i + 1, 3)]))
        np.savez(ref_path, img=imgs[0], noise=noise, track=p0["tracking_error"])
        log(f"week-0 probe: image noise floor {noise:.3f}, tracking {p0['tracking_error']:.4f}", LOG)
    ref = np.load(ref_path)
    for arm in range(N_ARMS):
        out = os.path.join(RES, "timeline", f"arm{arm:02d}.json")
        d = load_json(out) if os.path.exists(out) else dict(arm=arm, max_levels=mx, weeks=[])
        path = arm_path(arm, mx)
        for w in WEEKS:
            if w < len(d["weeks"]):
                continue
            ag = path[w]
            pr = probe(ag, seed=123)
            img = pr.pop("home_image")
            rec = dict(week=w, aging=ag, probe=dict(**pr, image_change=float(np.abs(img - ref["img"]).mean())),
                       success={k: evaluate(ck, ag, n_episodes=N_EP, seed=100 * arm + w) for k, ck in POL.items()})
            d["weeks"].append(rec)
            save_json(d, out)
            log(f"arm {arm} week {w}: success " + " ".join(f"{k} {v['success']:.2f}" for k, v in rec["success"].items())
                + f" | track {pr['tracking_error']:.4f} lag {pr['lag_steps']} img {rec['probe']['image_change']:.2f}", LOG)
        if "attribution" not in d:
            ag8 = path[-1]
            d["attribution"] = {f: {k: evaluate(ck, restore(ag8, f), n_episodes=N_EP, seed=100 * arm + 99)["success"]
                                    for k, ck in POL.items()} for f in FACTORS}
            save_json(d, out)
            log(f"arm {arm} attribution done", LOG)


if __name__ == "__main__":
    main()
