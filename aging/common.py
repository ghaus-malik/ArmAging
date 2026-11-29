"""Environment construction (same wrappers as Squint training), policy loading, success
evaluation and the cheap daily probe."""
import json
import os
import sys
import time

import gymnasium as gym
import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from aging import aged_env  # noqa: E402,F401  (registers SO101LiftCubeAged-v1)
from aging.aged_env import SQUINT  # noqa: E402

sys.path.insert(0, SQUINT)
import utils as squint_utils  # noqa: E402
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper  # noqa: E402
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv  # noqa: E402

RES = os.path.join(HERE, "results")
CKPT = os.path.join(HERE, "checkpoints")
ENV_ID = "SO101LiftCubeAged-v1"


def make_env(aging=None, num_envs=256, dr=True, jitter=True, reconfig=1, env_id=ENV_ID):
    kw = dict(aging=aging or {}) if env_id == ENV_ID else {}
    env = gym.make(env_id, num_envs=num_envs, obs_mode="rgb+segmentation", render_mode="all", sim_backend="gpu",
                   sensor_configs=dict(width=128, height=128), domain_randomization=dr,
                   reconfiguration_freq=reconfig, **kw)
    env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=True)
    env = squint_utils.DownsampleObsWrapper(env, target_size=16)
    if jitter:
        env = squint_utils.ColorJitterWrapper(env)
    return ManiSkillVectorEnv(env, num_envs, ignore_terminations=True, record_metrics=True)


class Policy:
    """Squint actor in eval mode (deterministic mean action)."""

    def __init__(self, ckpt_path, env, device="cuda"):
        import importlib.util
        spec = importlib.util.spec_from_file_location("train_squint", os.path.join(SQUINT, "train_squint.py"))
        ts = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ts)
        n_act = int(np.prod(env.unwrapped.single_action_space.shape))
        n_state = int(np.prod(env.unwrapped.single_observation_space["state"].shape))
        self.encoder = ts.CNNEncoder((16, 16, 3), device)
        self.actor = ts.Actor(env, n_obs=self.encoder.repr_dim, n_state=n_state, n_act=n_act, device=device)
        ck = torch.load(ckpt_path, map_location=device)
        self.encoder.load_state_dict(ck["encoder"]); self.actor.load_state_dict(ck["actor"])
        self.encoder.eval(); self.actor.eval()

    @torch.no_grad()
    def __call__(self, obs):
        return self.actor.get_eval_action(self.encoder(obs["rgb"]), obs["state"])


@torch.no_grad()
def evaluate(ckpt, aging, n_episodes=512, num_envs=256, seed=0, env=None, env_id=ENV_ID):
    """Success over n_episodes with the frozen policy. Returns dict of rates and telemetry."""
    own = env is None
    if own:
        env = make_env(aging, num_envs=num_envs, env_id=env_id)
    pol = Policy(ckpt, env)
    raw = env.unwrapped
    succ_end, succ_once, track = [], [], []
    for r in range(max(1, n_episodes // num_envs)):
        obs, _ = env.reset(seed=seed * 1000 + r)
        once = torch.zeros(num_envs, dtype=torch.bool, device=raw.device)
        te = []
        for t in range(50):
            obs, _, _, _, info = env.step(pol(obs))
            # the vector env auto-resets at step 50, so the last step's info lives in final_info
            if "final_info" in info:
                info = info["final_info"]
            once |= info["success"].bool()
            if hasattr(raw, "tracking_error"):
                te.append(raw.tracking_error())
            else:
                te.append(torch.zeros(num_envs, device=raw.device))
        succ_end.append(info["success"].float().cpu()); succ_once.append(once.float().cpu())
        track.append(torch.stack(te).mean(0).cpu())
    if own:
        env.close()
    se, so = torch.cat(succ_end), torch.cat(succ_once)
    return dict(success=float(se.mean()), success_once=float(so.mean()), n=len(se),
                tracking_error=float(torch.cat(track).mean()))


# --------------------------------------------------------------------------- daily probe
PROBE_HOME = [0.0, -0.4, 0.6, 0.9, 0.0]   # encoder-frame home pose for the camera check (rad)


@torch.no_grad()
def probe(aging, num_envs=4, seed=123):
    """Scripted, task-free check a lab could run every morning (no cube trials).
    1. tracking error and lag on a fixed square-wave motion of the arm joints
    2. wrist image at a commanded home pose (detects camera drift and calibration offset)
    Domain randomization off, fixed seed, so week-0 and week-k images are comparable."""
    env = make_env(aging, num_envs=num_envs, dr=False, jitter=False, reconfig=None)
    raw = env.unwrapped
    env.reset(seed=seed)
    cols = raw.arm_cols
    tgt, enc, cmd = [], [], []
    for t in range(40):
        a = torch.zeros(num_envs, 6, device=raw.device)
        a[:, cols[:4]] = 0.05 if (t // 10) % 2 == 0 else -0.05
        cmd.append(a[0, cols[:4]].mean().item())
        env.step(a)
        tgt.append(raw._ctrl._target_qpos[:, cols].clone())
        enc.append(raw.agent.robot.get_qpos()[:, cols] + raw.ag_offset)
    tgt, enc = torch.stack(tgt), torch.stack(enc)            # [T, N, 5]
    track = float((tgt - enc).abs().mean())
    # lag: shift (in steps) that best aligns encoder velocity with the commanded velocity
    # (the delay sits before the controller, so the controller target is delayed too)
    dt = np.array(cmd[1:])
    de = (enc[1:] - enc[:-1])[:, :, :4].mean((1, 2)).cpu().numpy()
    corr = [np.dot(dt[: len(dt) - k], de[k:]) for k in range(5)]
    lag = int(np.argmax(corr))
    # move to the encoder-frame home pose and grab the wrist image (fresh episode, so the
    # 50-step auto-reset never happens inside the move)
    env.reset(seed=seed)
    home = torch.tensor(PROBE_HOME, device=raw.device)
    for t in range(30):
        cur = raw._ctrl._target_qpos[:, cols]
        a = torch.zeros(num_envs, 6, device=raw.device)
        a[:, cols] = (home - cur).clamp(-0.1, 0.1)
        obs, *_ = env.step(a)
    img = raw.get_obs()["sensor_data"]["base_camera"]["rgb"][0].float().cpu().numpy()
    env.close()
    return dict(tracking_error=track, lag_steps=lag, home_image=img)


def save_json(d, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(d, f, indent=1)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def log(msg, path=None):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")
