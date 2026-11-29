"""Train the robust policy: Squint from scratch with every aging factor sampled at random up to
its maximum level (per env for servo and friction, per episode for offset, lag and camera)."""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from aging.common import RES, CKPT, load_json, save_json  # noqa: E402
from aging.aged_env import SQUINT  # noqa: E402

mx = load_json(os.path.join(RES, "max_levels.json"))["max_levels"]
o, c = mx["offset"] * 3.14159265 / 180, mx["camera"]
ag = dict(random=True, weak=mx["weak"], friction=mx["friction"], offset=[0.0, o, o, o, 0.0], lag=int(mx["lag"]),
          cam_pos=[c, c, 0.0], cam_rot=[0.0, c, c])
t0 = time.time()
env = dict(os.environ, AGING_JSON=json.dumps(ag), WANDB_MODE="disabled")
with open(os.path.join(RES, "train_robust.txt"), "w") as f:
    subprocess.run([sys.executable, "-m", "aging.train_wrapper", "--env_id=SO101LiftCubeAged-v1",
                    "--total_timesteps=1500000", "--exp_name=robust", "--seed=1"], cwd=HERE, env=env,
                   stdout=f, stderr=subprocess.STDOUT)
shutil.copy(os.path.join(SQUINT, "runs", "robust", "ckpt.pt"), os.path.join(CKPT, "robust.pt"))
save_json(dict(minutes=(time.time() - t0) / 60, aging=ag), os.path.join(CKPT, "robust.pt.json"))
