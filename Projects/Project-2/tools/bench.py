"""Fast in-process evaluator (dev tool, lives outside migration-game/): plays matches by calling agent() directly.

Each seat gets its own fresh import of the agent module, so module-level state is per seat
(like separate processes). Time per call is measured; no time limit is enforced here.

    python bench.py 3 0 1 2                 # one match
    python bench.py --tournament 0 1 2 3    # official schedule (single, pairs, 8 x all)
"""

import argparse
import importlib.util
import itertools
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = os.path.normpath(os.path.join(HERE, "..", "migration-game"))   # the course code (untouched)
sys.path.insert(0, GAME)
from env import Game, load_params  # noqa: E402

AGENTS = os.path.join(GAME, "agents")


class Struct(dict):
    __getattr__ = dict.__getitem__


class Action:
    def __init__(self):
        self.value = 0.0


_count = itertools.count()


def folder(digit):
    m = [n for n in os.listdir(AGENTS) if n.startswith(str(digit)) and os.path.isdir(os.path.join(AGENTS, n))]
    assert len(m) == 1, (digit, m)
    return m[0]


def load(name):
    path = os.path.join(AGENTS, name)
    cwd = os.getcwd()
    os.chdir(path)
    sys.path.insert(0, path)
    try:
        spec = importlib.util.spec_from_file_location(f"ag_{name}_{next(_count)}", os.path.join(path, "main.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(path)
        os.chdir(cwd)
    return mod


def play(names, params=None, verbose=False):
    params = params or load_params()
    mods = [load(n) for n in names]
    game = Game(len(names), params)
    conf = Struct(params)
    tmax = np.zeros(len(names))
    while not game.done:
        obs = game.observation()
        acts = []
        for i, mod in enumerate(mods):
            o = Struct(obs)
            o["agentIndex"] = i
            a = Action()
            t0 = time.perf_counter()
            try:
                try:
                    r = mod.agent(o, conf, a)
                except TypeError:
                    r = mod.agent(o, conf)
            except Exception as ex:  # noqa: BLE001
                print("ERROR", names[i], repr(ex))
                r = None
            tmax[i] = max(tmax[i], time.perf_counter() - t0)
            acts.append(r)
        game.step(acts)
    if verbose:
        for i, n in enumerate(names):
            print(f"{n:<22}{game.scores[i]:9.4f} x={game.x[i+1]:.3f} m={game.m[i]:.3f} tmax={tmax[i]*1000:.0f}ms")
    return game.scores.tolist(), tmax.tolist()


def _job(args):
    names, overrides = args
    return names, play(names, load_params(overrides=overrides))


def tournament(names, seed=0, allgames=8, workers=2, overrides=None):
    rng = random.Random(seed)
    sched = [[a] for a in names] + [list(p) for p in itertools.combinations(names, 2)]
    for _ in range(allgames):
        s = list(names)
        rng.shuffle(s)
        sched.append(s)
    tot = {n: 0.0 for n in names}
    parts = {n: {"single": 0.0, "pairs": 0.0, "all": 0.0} for n in names}
    tm = {n: 0.0 for n in names}
    with ProcessPoolExecutor(workers) as ex:
        for players, (scores, tmax) in ex.map(_job, [(s, overrides) for s in sched]):
            key = "single" if len(players) == 1 else ("pairs" if len(players) == 2 and len(names) > 2 else "all")
            for p, s, t in zip(players, scores, tmax):
                tot[p] += s
                parts[p][key] += s
                tm[p] = max(tm[p], t)
    rows = sorted(names, key=lambda n: -tot[n])
    print(f"{'player':<24}{'total':>9}{'single':>9}{'pairs':>9}{'all':>9}{'tmax ms':>9}")
    for n in rows:
        p = parts[n]
        print(f"{n:<24}{tot[n]:9.2f}{p['single']:9.2f}{p['pairs']:9.2f}{p['all']:9.2f}{tm[n]*1000:9.0f}")
    return tot, parts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("digits", nargs="+")
    ap.add_argument("--tournament", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    names = [folder(d) for d in a.digits]
    t0 = time.time()
    if a.tournament:
        tournament(names, a.seed, workers=a.workers)
    else:
        play(names, verbose=True)
    print(f"[{time.time()-t0:.1f}s]")
