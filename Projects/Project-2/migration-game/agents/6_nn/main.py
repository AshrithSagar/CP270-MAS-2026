"""Team 6: neural-network policy (ONNX), trained with evolution strategies.

A small MLP (16 -> 32 -> 32 -> 1, tanh, sigmoid output u) maps hand-made features of the
observation to an incentive d = maxIncentive * u^2 (clipped to the budget). The weights were
trained with OpenAI-style evolution strategies (antithetic sampling, rank fitness, Adam) on a
batched copy of the game dynamics, against a pool of scripted opponents (zero, proportional,
catch-up, rule-based, aggressive) and against itself / earlier versions of itself, in single,
pair and multi-player matches weighted like the tournament (dev/train_nn.py).

model.onnx is loaded once at import time; inference takes well under a millisecond.
"""

import numpy as np
import onnxruntime as ort

_sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
_inp = _sess.get_inputs()[0].name


def _fbar(c, s):
    return c["a"] * s * s + c["b"] * s + c["c"]


def _features(o, c):
    """Same 16 features as dev/nnpolicy.py:features (one row)."""
    i, k, N = o.agentIndex, o.turn, int(c["turns"])
    x, m, bud, ld = (
        np.asarray(v, float) for v in (o.x, o.m, o.budgets, o.lastIncentives)
    )
    n = len(m)
    xi = x[i + 1]
    myF = _fbar(c, xi)
    if n > 1:
        idx = [j for j in range(n) if j != i]
        rx = x[[j + 1 for j in idx]]
        rF = _fbar(c, rx) + ld[idx]
        best_rx, best_rF, rd, rm = rx.max(), rF.max(), ld[idx].max(), m[idx].max()
    else:
        best_rx = best_rF = rd = rm = 0.0
    gap = max(best_rF, 0.0) - myF
    return np.array(
        [
            [
                xi,
                np.clip(m[i], -1, 6) / 2,
                np.log1p(bud[i]) / 3,
                best_rx,
                x[0],
                myF,
                np.clip(best_rF, -1, 5),
                np.clip(gap, -2, 5),
                k / N,
                (N - k) / N,
                n / 8,
                np.clip(ld[i], 0, 20) / 5,
                np.clip(rd, 0, 20) / 5,
                np.clip(rm, -1, 6) / 2,
                float(k == 0),
                xi - best_rx,
            ]
        ],
        dtype=np.float32,
    )


def agent(observation, configuration, action=None):
    i = observation.agentIndex
    bud = float(observation.budgets[i])
    try:
        u = float(
            _sess.run(None, {_inp: _features(observation, configuration)})[0][0, 0]
        )
        d = min(float(configuration["maxIncentive"]) * u * u, bud)
    except Exception:  # noqa: BLE001 - never lose a turn to an error
        d = 0.0
    d = max(d, 0.0)
    if action is not None:
        action.value = d
    return d
