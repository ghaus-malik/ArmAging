"""Run Squint's trainer on the aged env. Aging comes from the AGING_JSON environment variable.
Usage: AGING_JSON='{...}' python -m aging.train_wrapper --env_id=SO101LiftCubeAged-v1 [squint args]"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from aging import aged_env  # noqa: E402,F401  registers SO101LiftCubeAged-v1
from aging.aged_env import SQUINT  # noqa: E402

os.chdir(SQUINT)
sys.path.insert(0, SQUINT)
sys.argv = [os.path.join(SQUINT, "train_squint.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
