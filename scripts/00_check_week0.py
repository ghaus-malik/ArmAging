"""Week 0 of the aged env (robot gravity on, no aging) vs Squint's own SO101LiftCube-v1."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aging.common import RES, CKPT, evaluate, save_json, log  # noqa: E402

out = {}
for s in (1, 2, 3):
    ck = os.path.join(CKPT, f"lift_s{s}.pt")
    a = evaluate(ck, {}, n_episodes=512, seed=s, env_id="SO101LiftCube-v1")
    b = evaluate(ck, {}, n_episodes=512, seed=s)
    out[f"s{s}"] = dict(squint_env=a, aged_env_week0=b)
    log(f"policy s{s}: Squint env success {a['success']:.3f} (once {a['success_once']:.3f}), "
        f"aged env week 0 {b['success']:.3f} (once {b['success_once']:.3f})", os.path.join(RES, "log_check.txt"))
save_json(out, os.path.join(RES, "week0_check.json"))
