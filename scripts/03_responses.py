"""Stage 3: what to do about aging, on policy s1, for the first N_ARMS arms.

  none          frozen policy (from the timeline)
  recalibrate   weekly recalibration: the encoder offset is reset to zero every week
  refresh_2w    refresh every 2 weeks: fine-tune the current policy for FT_STEPS in that
                week's aged simulator (assumes the simulator has been re-identified to match the arm)
  refresh_alarm refresh only when the daily probe alarm fires (probe compared to the probe at the
                last refresh): tracking error up by 50 %, any lag, or image change above 4x noise
  robust        one policy trained from scratch with random aging up to the maximum levels
Cost is counted as refreshes and GPU-minutes of training."""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from aging.common import RES, CKPT, evaluate, probe, save_json, load_json, log  # noqa: E402
from aging.schedules import arm_path, restore, WEEKS  # noqa: E402
from aging.aged_env import SQUINT  # noqa: E402

N_ARMS = int(os.environ.get("N_ARMS", "10"))
N_EP = int(os.environ.get("N_EP", "256"))
FT_STEPS = int(os.environ.get("FT_STEPS", "100000"))
LOG = os.path.join(RES, "log_responses.txt")
BASE = os.path.join(CKPT, "lift_s1.pt")


def refresh(ckpt, ag, name):
    """Fine-tune ckpt in the aged env; returns (new ckpt path, minutes)."""
    dst = os.path.join(CKPT, "refresh", f"{name}.pt")
    if os.path.exists(dst):
        return dst, load_json(dst + ".json")["minutes"]
    t0 = time.time()
    env = dict(os.environ, AGING_JSON=json.dumps(ag), WANDB_MODE="disabled")
    cmd = [sys.executable, "-m", "aging.train_wrapper", "--env_id=SO101LiftCubeAged-v1", f"--checkpoint={ckpt}",
           f"--total_timesteps={FT_STEPS}", f"--exp_name=refresh_{name}", "--seed=1",
           # Squint saves the checkpoint only when it evaluates, so evaluate (and save) at the end
           f"--eval_freq={FT_STEPS}"]
    with open(os.path.join(RES, "refresh_logs", f"{name}.txt"), "w") as f:
        subprocess.run(cmd, cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT)
    src = os.path.join(SQUINT, "runs", f"refresh_{name}", "ckpt.pt")
    if not os.path.exists(src) or torch.load(src, map_location="cpu")["global_step"] < FT_STEPS:
        raise RuntimeError(f"refresh {name} failed, see results/refresh_logs/{name}.txt")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(src, dst)
    minutes = (time.time() - t0) / 60
    save_json(dict(minutes=minutes, aging=ag, base=ckpt), dst + ".json")
    return dst, minutes


def image_threshold():
    """Image-change alarm threshold. The week-0 probe renders without randomization, so its
    noise floor is 0 and '4 x noise' would fire every week. Instead use the image change
    caused by a 2 mm / 2 deg camera drift, the largest drift in the sensitivity sweep that
    costs under 5 % success."""
    path = os.path.join(RES, "probe_threshold.json")
    if os.path.exists(path):
        return load_json(path)["image_threshold"]
    ref = np.load(os.path.join(RES, "probe_week0.npz"))
    noise = float(ref["noise"])
    img = probe(dict(cam_pos=[2.0, 2.0, 0.0], cam_rot=[0.0, 2.0, 2.0]), seed=123)["home_image"]
    thr = max(4 * noise, float(np.abs(img - ref["img"]).mean()))
    save_json(dict(image_threshold=thr, noise_floor=noise, rule="image change of a 2 mm / 2 deg camera drift"), path)
    return thr


def alarm(p, ref, thr):
    return (p["tracking_error"] > 1.5 * ref["tracking_error"] or p["lag_steps"] > ref["lag_steps"]
            or abs(p["image_change"] - ref["image_change"]) > thr)


def main():
    mx = load_json(os.path.join(RES, "max_levels.json"))["max_levels"]
    thr = image_threshold()
    log(f"image alarm threshold {thr:.3f}", LOG)
    os.makedirs(os.path.join(RES, "refresh_logs"), exist_ok=True)
    robust = os.path.join(CKPT, "robust.pt")
    for arm in range(N_ARMS):
        out = os.path.join(RES, "responses", f"arm{arm:02d}.json")
        d = load_json(out) if os.path.exists(out) else dict(arm=arm)
        tl = load_json(os.path.join(RES, "timeline", f"arm{arm:02d}.json"))
        path = arm_path(arm, mx)
        probes = [wk["probe"] for wk in tl["weeks"]]
        d["none"] = dict(success=[wk["success"]["s1"]["success"] for wk in tl["weeks"]], refreshes=0, minutes=0.0)
        if "recalibrate" not in d:
            d["recalibrate"] = dict(success=[evaluate(BASE, restore(path[w], "offset"), N_EP, seed=100 * arm + w)["success"]
                                             for w in WEEKS], refreshes=0, minutes=0.0)
            save_json(d, out)
        if "refresh_2w" not in d:
            ck, succ, n, mins = BASE, [], 0, 0.0
            for w in WEEKS:
                if w > 0 and w % 2 == 0:
                    ck, m = refresh(ck, path[w], f"a{arm}_2w_w{w}"); n += 1; mins += m
                succ.append(evaluate(ck, path[w], N_EP, seed=100 * arm + w)["success"])
            d["refresh_2w"] = dict(success=succ, refreshes=n, minutes=mins)
            save_json(d, out)
        if "refresh_alarm" not in d:
            ck, succ, n, mins, ref, fired = BASE, [], 0, 0.0, probes[0], []
            for w in WEEKS:
                if w > 0 and alarm(probes[w], ref, thr):
                    ck, m = refresh(ck, path[w], f"a{arm}_alarm_w{w}"); n += 1; mins += m
                    ref = probes[w]; fired.append(w)
                succ.append(evaluate(ck, path[w], N_EP, seed=100 * arm + w)["success"])
            d["refresh_alarm"] = dict(success=succ, refreshes=n, minutes=mins, alarm_weeks=fired)
            save_json(d, out)
        if "robust" not in d and os.path.exists(robust):
            d["robust"] = dict(success=[evaluate(robust, path[w], N_EP, seed=100 * arm + w)["success"] for w in WEEKS],
                               refreshes=0, minutes=load_json(robust + ".json")["minutes"])
            save_json(d, out)
        log(f"arm {arm}: " + " ".join(f"{k} {np.mean(v['success']):.3f}" for k, v in d.items() if isinstance(v, dict)), LOG)


if __name__ == "__main__":
    main()
