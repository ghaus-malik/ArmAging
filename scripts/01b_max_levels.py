"""Pick each factor's maximum drift level from the sensitivity sweep.
Rule (fixed before any timeline run): the smallest tested level at which mean success over the
three policies falls below half of the level-0 success. If no level does, the largest level."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aging.common import RES, load_json, save_json  # noqa: E402

res = load_json(os.path.join(RES, "sensitivity.json"))
mx, table = {}, {}
for factor in ("weak", "friction", "offset", "lag", "camera"):
    rows = [v for v in res.values() if v["factor"] == factor]
    levels = sorted({r["level"] for r in rows})
    mean = {l: float(np.mean([r["success"] for r in rows if r["level"] == l])) for l in levels}
    table[factor] = mean
    base = mean[levels[0]]
    pick = next((l for l in levels[1:] if mean[l] < 0.5 * base), levels[-1])
    mx[factor] = pick
    print(factor, {k: round(v, 3) for k, v in mean.items()}, "-> max", pick)
save_json(dict(max_levels=mx, mean_success_by_level=table), os.path.join(RES, "max_levels.json"))
