"""Play matches and tournaments with the course code, saving results under exps/.

* match(...)       = run_match.play_match + match_log.save_match (the course functions),
                     saved in exps/<name>-match/.
* tournament(...)  = tournament.run_tournament (the course function, unchanged) with
                     base_dir=exps/, i.e. exps/<name>-tournament/. Identical to the official run.
  With jobs > 1 the matches of the schedule are played in parallel instead (same schedule,
  same course functions for every match, same output files). Faster, but the agents then share
  CPUs, so timing-dependent agents can behave differently than in the official run: use it for
  quick experiments, and jobs=1 for numbers you want to trust.

Extra options for experiments (all recorded in exp.json):
  overrides   change parameters from params.json for this run, e.g. {"turns": 20}
  quick       sets MG_TIME_BUDGET (seconds of search per turn) for our MPC agents
  sandbox     "off" (course default) / "limits" / "docker": run the agents under the official
              resource limits (1 CPU, 1 GB, read-only submission), see sandbox.py
"""

import csv
import datetime
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

from . import AGENTS_DIR, EXPS_DIR
from .sandbox import jobs_note, sandbox

import match_log as course_log  # noqa: E402  (course modules, see mglab/__init__.py)
import run_match as course_match  # noqa: E402
import tournament as course_tournament  # noqa: E402
from env import load_params  # noqa: E402


def timestamp():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def agent_names(digits=None):
    """Folder names in agents/ for the given digits (all submissions if None)."""
    if not digits:
        return course_tournament.list_agents()
    names = [course_match.find_agent(str(d)) for d in digits]
    if len(set(names)) != len(names):
        raise ValueError("list every submission once")
    return names


def _prepare(overrides, quick):
    """Parameters for this run, and the environment for the agent processes."""
    if quick is not None:
        os.environ["MG_TIME_BUDGET"] = str(quick)  # inherited by the agent processes
    else:
        os.environ.pop("MG_TIME_BUDGET", None)
    return load_params(overrides=overrides or None)


def _write_meta(
    folder, kind, name, names, overrides, quick, jobs, seed=None, extra=None, box=None
):
    meta = {
        "kind": kind,
        "name": name,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "players": names,
        "overrides": overrides or {},
        "quick": quick,
        "jobs": jobs,
        "seed": seed,
        "official_equivalent": jobs == 1 and quick is None and not overrides,
        "sandbox": box or {"sandbox": "off"},
    }
    meta.update(extra or {})
    with open(os.path.join(folder, "exp.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


# ---------------------------------------------------------------- one match
def match(
    digits,
    name=None,
    overrides=None,
    quick=None,
    sandbox_mode="off",
    memory_mb=1024,
    cpus=1,
):
    """Play one match with the course's play_match; save it in exps/<name>-match/."""
    names = agent_names(digits)
    name = name or timestamp()
    folder = os.path.join(EXPS_DIR, f"{name}-match")
    if os.path.exists(folder):
        raise FileExistsError(
            f"{os.path.relpath(folder)}/ already exists; choose another name"
        )
    params = _prepare(overrides, quick)
    with sandbox(sandbox_mode, cpus, memory_mb) as box:
        game, log = course_match.play_match(names, params)
    os.makedirs(folder)
    match_id, paths = course_log.save_match(
        log, log_dir=os.path.join(folder, "match-logs")
    )
    _write_meta(
        folder,
        "match",
        name,
        names,
        overrides,
        quick,
        1,
        extra={
            "scores": log["final"]["scores"],
            "timeouts": log["final"]["timeouts"],
            "errors": log["final"]["errors"],
        },
        box=box,
    )
    return folder, game, paths


# ---------------------------------------------------------------- tournament
def tournament(
    digits=None,
    name=None,
    seed=None,
    jobs=1,
    overrides=None,
    quick=None,
    sandbox_mode="off",
    memory_mb=1024,
    cpus=1,
):
    """Run a tournament; returns its folder exps/<name>-tournament/."""
    names = agent_names(digits)
    if not names:
        raise ValueError("no submissions found in agents/")
    name = name or timestamp()
    params = _prepare(overrides, quick)
    os.makedirs(EXPS_DIR, exist_ok=True)
    if jobs > 1 and sandbox_mode != "off":
        print(jobs_note())
    with sandbox(sandbox_mode, cpus, memory_mb) as box:
        if jobs <= 1:
            # the course function itself, only writing into exps/
            folder = course_tournament.run_tournament(
                name, names, params, base_dir=EXPS_DIR, seed=seed
            )
            with open(
                os.path.join(folder, "tournament-summary.json"), encoding="utf-8"
            ) as f:
                seed = json.load(f)["seed"]
        else:
            folder, seed = _parallel_tournament(name, names, params, seed, jobs)
    _write_meta(
        folder, "tournament", name, names, overrides, quick, jobs, seed, box=box
    )
    return folder


def _parallel_tournament(name, names, params, seed, jobs):
    """Same as tournament.run_tournament, but plays up to `jobs` matches at the same time.

    Uses the course's schedule, play_match, save_match, match_summary and total_scores;
    results are saved in schedule order, so the output files are the same as for run_tournament.
    """
    if not course_tournament.TOURNAMENT_NAME.match(name):
        raise ValueError(
            f"invalid tournament name {name!r}: use letters, digits, '_', '-' or '.'"
        )
    folder = os.path.join(EXPS_DIR, f"{name}-tournament")
    if os.path.exists(folder):
        raise FileExistsError(
            f"{os.path.relpath(folder)}/ already exists; choose another tournament name"
        )
    os.makedirs(folder)
    log_dir = os.path.join(folder, "match-logs")
    for player in names:
        os.makedirs(
            os.path.join(folder, f"{player}-match-logs", course_log.SUMMARY_SUBDIR)
        )

    started = course_match.now()
    start_clock = time.perf_counter()
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "big") % 1_000_000
    matches = course_tournament.schedule(names, seed)
    summaries = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(course_match.play_match, players, params)
            for _, players in matches
        ]
        for k, ((set_name, players), fut) in enumerate(zip(matches, futures), start=1):
            _, log = fut.result()
            match_id, paths = course_log.save_match(log, log_dir=log_dir)
            summaries.append(course_tournament.match_summary(match_id, set_name, log))
            for player in set(players):
                player_dir = os.path.join(folder, f"{player}-match-logs")
                shutil.copy2(paths["log"], player_dir)
                shutil.copy2(
                    paths["png"], os.path.join(player_dir, course_log.SUMMARY_SUBDIR)
                )
                shutil.copy2(
                    paths["csv"], os.path.join(player_dir, course_log.SUMMARY_SUBDIR)
                )
            scores = ", ".join(
                f"{p}={s:.3f}" for p, s in zip(players, summaries[-1]["scores"])
            )
            print(
                f"[{k}/{len(matches)}] match {match_id} ({set_name}): {scores}",
                flush=True,
            )

    summary = {
        "tournament": name,
        "started": started,
        "durationMs": round(1000 * (time.perf_counter() - start_clock)),
        "players": list(names),
        "seed": seed,
        "params": params,
        "matches": summaries,
    }
    with open(
        os.path.join(folder, "tournament-summary.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)
    with open(
        os.path.join(folder, "scores.csv"), "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["player", "totalScore", "matches", "timeouts", "errors"])
        writer.writerows(course_tournament.total_scores(names, summaries))
    return folder, seed


def list_agents():
    """(digit, folder name, has a model file) of every submission in agents/."""
    out = []
    for n in course_tournament.list_agents():
        files = os.listdir(os.path.join(AGENTS_DIR, n))
        out.append((n[0], n, any(f.endswith(".onnx") for f in files)))
    return out
