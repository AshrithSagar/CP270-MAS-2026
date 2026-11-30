"""Check that agents/6_nn/main.py computes exactly the features used in training (nnpolicy.py).

python training/test_nn_features.py        (from migration-game/)
"""

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, GAME)
import numpy as np
from nnpolicy import features
from simcore import P

from env import load_params


class Struct(dict):
    __getattr__ = dict.__getitem__


cfg = load_params()
p = P(cfg)
NN = os.path.join(GAME, "agents", "6_nn")
cwd = os.getcwd()
os.chdir(NN)  # the agent loads model.onnx relative to its folder
spec = importlib.util.spec_from_file_location("nnmain", os.path.join(NN, "main.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
os.chdir(cwd)

rng = np.random.default_rng(0)
worst = 0.0
for _ in range(200):
    n = int(rng.integers(1, 9))
    x = rng.dirichlet(np.ones(n + 1))
    m = rng.uniform(-0.5, 4, n)
    bud = rng.uniform(0, 20, n)
    ld = rng.uniform(0, 5, n)
    k = int(rng.integers(0, int(cfg["turns"])))
    i = int(rng.integers(n))
    o = {
        "x": x[None],
        "m": m[None],
        "budgets": bud[None],
        "lastIncentives": ld[None],
        "turn": k,
    }
    a = features(o, i, p, int(cfg["turns"]))[0]
    so = Struct(
        x=x.tolist(),
        m=m.tolist(),
        budgets=bud.tolist(),
        lastIncentives=ld.tolist(),
        turn=k,
        agentIndex=i,
    )
    b = mod._features(so, Struct(cfg))[0]
    worst = max(worst, float(np.abs(a - b).max()))
print(f"max feature mismatch {worst:.2e}", "OK" if worst < 1e-5 else "MISMATCH")
