"""Side-by-side video of one frozen Squint policy on three arms:
a healthy arm (week 0), a worn arm at week 8 without lag, and a worn arm at week 8 with lag.
All three use the same reset seed; cube placement can still differ because aging changes the random draws.
Writes docs/media/aging_side_by_side.mp4 and a GIF for the README.
Usage: python scripts/06_video.py [checkpoint]  (default checkpoints/lift_s1.pt)"""
import glob
import json
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aging.common import CKPT, HERE, RES, Policy, load_json, make_env  # noqa: E402
from aging.schedules import arm_path  # noqa: E402

N_EPISODES = 4
SEED = 7


def pick_arms():
    """First arm whose week-8 aging has no lag, and first arm with lag (from the timeline results)."""
    no_lag = lag = None
    for f in sorted(glob.glob(os.path.join(RES, "timeline", "arm*.json"))):
        d = json.load(open(f))
        a8 = d["weeks"][8]["aging"] if "aging" in d["weeks"][8] else None
        if a8 is None:
            continue
        if a8.get("lag", 0) > 0 and lag is None:
            lag = d["arm"]
        if a8.get("lag", 0) == 0 and no_lag is None:
            no_lag = d["arm"]
    return no_lag, lag


@torch.no_grad()
def rollout(ckpt, aging):
    env = make_env(aging, num_envs=N_EPISODES, dr=True, jitter=True)
    pol = Policy(ckpt, env)
    raw = env.unwrapped
    obs, _ = env.reset(seed=SEED)
    frames, once = [], torch.zeros(N_EPISODES, dtype=torch.bool)
    for t in range(50):
        img = raw.render_rgb_array()          # (N, H, W, 3) from the third-person render camera
        frames.append(img.cpu().numpy() if torch.is_tensor(img) else np.asarray(img))
        obs, _, _, _, info = env.step(pol(obs))
        if "final_info" in info:
            info = info["final_info"]
        once |= info["success"].bool().cpu()
    env.close()
    return np.stack(frames), once.numpy()  # (T, N, H, W, 3), (N,)


def label(img, text, ok):
    im = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 22], fill=(255, 255, 255))
    d.text((6, 5), text, fill=(20, 20, 20))
    if ok is not None:
        d.rectangle([0, im.height - 22, im.width, im.height], fill=(30, 130, 60) if ok else (190, 40, 40))
        d.text((6, im.height - 17), "LIFTED" if ok else "FAILED", fill=(255, 255, 255))
    return np.asarray(im)


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CKPT, "lift_s1.pt")
    mx = load_json(os.path.join(RES, "max_levels.json"))["max_levels"]
    a_ok, a_lag = pick_arms()
    panels = [("healthy arm (week 0)", {}),
              (f"worn arm {a_ok}, week 8, no lag", arm_path(a_ok, mx)[8]),
              (f"worn arm {a_lag}, week 8, with lag", arm_path(a_lag, mx)[8])]
    runs = [(name,) + rollout(ckpt, ag) for name, ag in panels]
    print({name: once.tolist() for name, _, once in runs})
    video = []
    for ep in range(N_EPISODES):
        T = runs[0][1].shape[0]
        for t in range(T + 8):          # hold the last frame briefly so the outcome is readable
            tt = min(t, T - 1)
            row = [label(fr[tt, ep], f"{name} | episode {ep + 1}", once[ep] if t >= T - 1 else None)
                   for name, fr, once in runs]
            video.append(np.concatenate(row, axis=1))
    out = os.path.join(HERE, "docs", "media")
    os.makedirs(out, exist_ok=True)
    imageio.mimsave(os.path.join(out, "aging_side_by_side.mp4"), video, fps=10, macro_block_size=1)
    small = [Image.fromarray(v).resize((v.shape[1] * 3 // 8, v.shape[0] * 3 // 8)).quantize(64) for v in video[::3]]
    small[0].save(os.path.join(out, "aging_side_by_side.gif"), save_all=True, append_images=small[1:], duration=300, loop=0)
    json.dump({name: once.tolist() for name, _, once in runs}, open(os.path.join(out, "video_outcomes.json"), "w"))
    print("wrote", out)


if __name__ == "__main__":
    main()
