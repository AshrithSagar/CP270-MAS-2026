"""NN policy features, batched forward pass with per-row weights, and a tiny ONNX writer (training only; the agents do not import this)."""

import struct

import numpy as np

from .policies import fbar

NF = 16
H1, H2 = 32, 32
SHAPES = [(NF, H1), (H1,), (H1, H2), (H2,), (H2, 1), (1,)]
NPARAM = sum(int(np.prod(s)) for s in SHAPES)


def features(o, i, p, N):
    """(B, NF) features of seat i. MUST match agents/6_nn/main.py exactly."""
    x, m, bud, ld, k = o["x"], o["m"], o["budgets"], o["lastIncentives"], o["turn"]
    B, n = m.shape
    xi = x[:, i + 1]
    myF = fbar(p, xi)
    if n > 1:
        idx = [j for j in range(n) if j != i]
        rx = x[:, [j + 1 for j in idx]]
        rF = fbar(p, rx) + ld[:, idx]
        best_rx, best_rF = rx.max(1), rF.max(1)
        rd, rm = ld[:, idx].max(1), m[:, idx].max(1)
    else:
        best_rx = best_rF = rd = rm = np.zeros(B)
    gap = np.maximum(best_rF, 0.0) - myF
    f = np.stack(
        [
            xi,
            np.clip(m[:, i], -1, 6) / 2,
            np.log1p(bud[:, i]) / 3,
            best_rx,
            x[:, 0],
            myF,
            np.clip(best_rF, -1, 5),
            np.clip(gap, -2, 5),
            np.full(B, k / N),
            np.full(B, (N - k) / N),
            np.full(B, n / 8),
            np.clip(ld[:, i], 0, 20) / 5,
            np.clip(rd, 0, 20) / 5,
            np.clip(rm, -1, 6) / 2,
            np.full(B, float(k == 0)),
            xi - best_rx,
        ],
        axis=1,
    )
    return f


def unpack(theta):
    """theta: (R, NPARAM) -> list of arrays with leading R."""
    out, o = [], 0
    for s in SHAPES:
        sz = int(np.prod(s))
        out.append(theta[:, o : o + sz].reshape((theta.shape[0],) + s))
        o += sz
    return out


def forward(theta, F):
    """Per-row weights: theta (B, NPARAM), F (B, NF) -> u in (0,1), shape (B,)."""
    W1, b1, W2, b2, W3, b3 = unpack(theta)
    h = np.tanh(np.einsum("bi,bij->bj", F, W1) + b1)
    h = np.tanh(np.einsum("bi,bij->bj", h, W2) + b2)
    z = np.einsum("bi,bij->bj", h, W3)[:, 0] + b3[:, 0]
    return 1.0 / (1.0 + np.exp(-z))


def to_incentive(u, bud_i, p):
    return np.minimum(p.maxIncentive * u * u, bud_i)


def nn_policy(p, theta_rows, N):
    def f(o, i):
        u = forward(theta_rows, features(o, i, p, N))
        return to_incentive(u, o["budgets"][:, i], p)

    return f


def init(rng, scale=1.0):
    th = []
    for s in SHAPES:
        if len(s) == 2:
            th.append(rng.standard_normal(s).ravel() * scale / np.sqrt(s[0]))
        else:
            th.append(np.zeros(s).ravel())
    t = np.concatenate(th)
    t[-1] = -2.0  # start with small incentives
    return t


# ---------------------------------------------------------------- minimal ONNX protobuf writer
def _varint(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field, wire):
    return _varint((field << 3) | wire)


def _ld(field, payload):  # length-delimited
    if isinstance(payload, str):
        payload = payload.encode()
    return _key(field, 2) + _varint(len(payload)) + payload


def _vi(field, v):  # varint
    return _key(field, 0) + _varint(v)


def _tensor(name, arr):
    arr = np.asarray(arr, np.float32)
    msg = (
        b"".join(_vi(1, d) for d in arr.shape)
        + _vi(2, 1)
        + _ld(8, name)
        + _ld(9, arr.tobytes())
    )
    return msg


def _value_info(name, dims):
    dim_msgs = b"".join(
        _ld(1, _vi(1, d) if isinstance(d, int) else _ld(2, d)) for d in dims
    )
    tensor_type = _vi(1, 1) + _ld(2, dim_msgs)
    return _ld(1, name) + _ld(2, _ld(1, tensor_type))


def _node(op, inputs, outputs, name):
    return (
        b"".join(_ld(1, s) for s in inputs)
        + b"".join(_ld(2, s) for s in outputs)
        + _ld(3, name)
        + _ld(4, op)
    )


def export_onnx(theta, path):
    W1, b1, W2, b2, W3, b3 = [a[0] for a in unpack(np.asarray(theta)[None])]
    nodes = [
        _node("Gemm", ["features", "W1", "b1"], ["z1"], "gemm1"),
        _node("Tanh", ["z1"], ["h1"], "tanh1"),
        _node("Gemm", ["h1", "W2", "b2"], ["z2"], "gemm2"),
        _node("Tanh", ["z2"], ["h2"], "tanh2"),
        _node("Gemm", ["h2", "W3", "b3"], ["z3"], "gemm3"),
        _node("Sigmoid", ["z3"], ["u"], "sigmoid"),
    ]
    inits = [
        _tensor(n, a)
        for n, a in zip(["W1", "b1", "W2", "b2", "W3", "b3"], [W1, b1, W2, b2, W3, b3])
    ]
    graph = (
        b"".join(_ld(1, nd) for nd in nodes)
        + _ld(2, "migration_policy")
        + b"".join(_ld(5, t) for t in inits)
        + _ld(11, _value_info("features", ["batch", NF]))
        + _ld(12, _value_info("u", ["batch", 1]))
    )
    model = (
        _vi(1, 8)
        + _ld(2, "es-trainer")
        + _ld(7, graph)
        + _ld(8, _ld(1, "") + _vi(2, 13))
    )
    with open(path, "wb") as f:
        f.write(model)
