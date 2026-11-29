"""Check that agents/6_nn/main.py features == dev/nnpolicy.py features on random states."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, importlib.util, bench
sys.path.insert(0, bench.GAME)
from simcore import P
from nnpolicy import features
from env import load_params
cfg = load_params(); p = P(cfg)
NN = os.path.join(bench.GAME, "agents", "6_nn")
spec = importlib.util.spec_from_file_location("nnmain", os.path.join(NN, "main.py"))
cwd = os.getcwd(); os.chdir(NN); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); os.chdir(cwd)
rng = np.random.default_rng(0); worst = 0
for t in range(200):
    n = int(rng.integers(1, 9)); x = rng.dirichlet(np.ones(n + 1)); m = rng.uniform(-0.5, 4, n)
    bud = rng.uniform(0, 20, n); ld = rng.uniform(0, 5, n); k = int(rng.integers(0, 100)); i = int(rng.integers(n))
    o = {"x": x[None], "m": m[None], "budgets": bud[None], "lastIncentives": ld[None], "turn": k}
    a = features(o, i, p, 100)[0]
    so = bench.Struct(x=x.tolist(), m=m.tolist(), budgets=bud.tolist(), lastIncentives=ld.tolist(), turn=k, agentIndex=i)
    b = mod._features(so, bench.Struct(cfg))[0]
    worst = max(worst, float(np.abs(a - b).max()))
print("max feature mismatch", worst)
