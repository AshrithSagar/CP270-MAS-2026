"""Saving the data of a match: match log, summary plot and summary csv.

Layout (in the root of the repository):

    match-logs/
        00000-match-log.jsonl            one file per match (match id = 5 digits)
        00001-match-log.jsonl
        match-summaries/
            00000-match-summary.png      shares, money, incentives and running score
            00000-match-summary.csv      final result of the match
            ...

The match log is in JSON Lines format: one JSON object per line, so every line
can be read on its own (json.loads(line)). The lines are, in this order:

    1. {"matchId": "00000", "started": <datetime>, "durationMs": <duration of the match in ms>}
    2. {"players": ["0_zero", "1_proportional", ...]}         (player order = agentIndex)
    3. {"params": {...}}                                       (all parameters used)
    4. one line per turn k = 0..N-1:
       {"turn": k,
        "observation": <observation shared with all agents at the start of turn k>,
        "actions": <raw actions returned by the agents>,
        "incentives": <clipped incentives d(k) actually applied>,
        "traj": {"t": [...], "x": [[...], ...], "m": [[...], ...]}}
       where traj is the trajectory: the state (x, m) during the turn, sampled at
       logSamplesPerTurn + 1 equally spaced times t in [kh, (k+1)h]
    5. {"turn": N, "observation": <final observation after the last turn>}

The start datetime is an ISO 8601 string in local time with the UTC offset; the
duration is a whole number of milliseconds (from loading the agents to the last turn).
"""

import csv
import json
import math
import os
import re

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
import numpy as np  # noqa: E402

# Directory of this file; match-logs/ is created next to it.
HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "match-logs")
SUMMARY_SUBDIR = "match-summaries"

# File names: <match id> + "-match-log.jsonl", e.g. 00000-match-log.jsonl
LOG_SUFFIX = "-match-log.jsonl"
LOG_NAME = re.compile(r"^(\d{5})-match-log")


def next_match_id(log_dir=LOG_DIR):
    """Return the next free match id as a 5-digit string ("00000" for the first match).

    It is one more than the largest id of the match logs already in `log_dir`.
    """
    ids = []
    if os.path.isdir(log_dir):
        for fname in os.listdir(log_dir):
            match = LOG_NAME.match(fname)
            if match:
                ids.append(int(match.group(1)))
    return f"{max(ids) + 1 if ids else 0:05d}"

####################################


def to_json_value(action):
    """Make a raw agent action storable in JSON.

    Numbers (including numpy numbers) are stored as floats, None as null, NaN and
    infinities as the strings "nan", "inf", "-inf", and anything else as its repr
    (e.g. "'abc'"), so that failed actions are still visible in the log.
    """
    if action is None:
        return None
    if isinstance(action, (int, float, np.integer, np.floating)) and not isinstance(action, bool):
        value = float(action)
        return value if math.isfinite(value) else str(value)
    return repr(action)

####################################


def turn_record(observation, actions, game):
    """Build the log line of one turn, right after game.step(actions) was played.

    `observation` is the shared observation at the start of the turn; the clipped
    incentives and the trajectory during the turn are taken from the game.
    """
    traj = game.last_traj
    return {
        "turn": observation["turn"],
        "observation": observation,
        "actions": [to_json_value(a) for a in actions],
        "incentives": game.last_d.tolist(),
        "traj": {"t": traj["t"].tolist(), "x": traj["x"].tolist(), "m": traj["m"].tolist()},
    }

####################################


def write_match_log(file_path, match_id, started, duration_ms, names, params, records, final_observation):
    """Write the match log in JSON Lines format (see the description of this module)."""
    lines = [
        {"matchId": match_id, "started": started, "durationMs": duration_ms},
        {"players": list(names)},
        {"params": params},
        *records,
        {"turn": final_observation["turn"], "observation": final_observation},
    ]
    with open(file_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")

####################################


def read_match_log(file_path):
    """Read a match log back into a dict.

    Returns {"matchId", "started", "durationMs", "players", "params", "turns", "final"}
    where "turns" is the list of turn records and "final" the final observation.
    """
    with open(file_path, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    header, players, params, *turns, final = lines
    return {**header, "players": players["players"], "params": params["params"],
            "turns": turns, "final": final["observation"]}

####################################


def ranks(scores):
    """Rank of every player by score: 1 = highest; equal scores share the same rank (1, 2, 2, 4)."""
    return [1 + sum(other > s for other in scores) for s in scores]

####################################


def write_summary_csv(file_path, match_id, names, final_observation):
    """Write the final result of the match: one row per player."""
    obs = final_observation
    rank = ranks(obs["scores"])
    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["matchId", "agentIndex", "player", "rank", "score",
                         "finalShare", "finalMoney", "timeouts", "errors"])
        for i, name in enumerate(names):
            writer.writerow([match_id, i, name, rank[i], obs["scores"][i],
                             obs["x"][i + 1], obs["m"][i], obs["timeouts"][i], obs["errors"][i]])
        writer.writerow([match_id, "", "outside option", "", "", obs["x"][0], "", "", ""])

####################################


def plot_summary(file_path, match_id, names, records, final_observation):
    """Save a png with four plots of the match.

    Top: population shares x_i(t) and money m_i(t) for all times t (the outside
    option x_0 is drawn dashed). Bottom: clipped incentives d_i(k) and running
    score vs turn k.
    """
    n = len(names)
    t = np.concatenate([r["traj"]["t"] for r in records])
    x = np.concatenate([r["traj"]["x"] for r in records])
    m = np.concatenate([r["traj"]["m"] for r in records])
    turns = [r["turn"] for r in records]                       # 0..N-1
    d = np.array([r["incentives"] for r in records])           # d(k), shape (N, n)
    observations = [r["observation"] for r in records] + [final_observation]
    score_turns = [o["turn"] for o in observations]             # 0..N
    scores = np.array([o["scores"] for o in observations])     # score at the start of turn k

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    ax = axes[0, 0]
    for i in range(n):
        ax.plot(t, x[:, i + 1], label=names[i])
    ax.plot(t, x[:, 0], "k--", label="outside option")
    ax.set(title="population shares", xlabel="time t", ylabel="x_i(t)")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for i in range(n):
        ax.plot(t, m[:, i], label=names[i])
    ax.set(title="money", xlabel="time t", ylabel="m_i(t)")

    ax = axes[1, 0]
    for i in range(n):
        # d(k) is constant during turn k: draw it as a step over [k, k+1)
        ax.step(turns + [turns[-1] + 1], list(d[:, i]) + [d[-1, i]], where="post", label=names[i])
    ax.set(title="clipped incentives", xlabel="turn k", ylabel="d_i(k)")

    ax = axes[1, 1]
    for i in range(n):
        ax.plot(score_turns, scores[:, i], label=names[i])
    ax.set(title="running score", xlabel="turn k (score at the start of the turn)", ylabel="score")

    fig.suptitle(f"match {match_id}: " + ", ".join(names))
    fig.tight_layout()
    fig.savefig(file_path, dpi=100)
    plt.close(fig)

####################################


def save_match(match_log, log_dir=LOG_DIR):
    """Save all data of a finished match and return the paths of the written files.

    `match_log` is the dict returned by run_match.play_match:
    {"started", "durationMs", "players", "params", "turns", "final"}.
    Creates log_dir and log_dir/match-summaries if needed, picks the next match id,
    and writes the match log, the summary png and the summary csv.
    """
    summary_dir = os.path.join(log_dir, SUMMARY_SUBDIR)
    os.makedirs(summary_dir, exist_ok=True)
    match_id = next_match_id(log_dir)
    paths = {
        "log": os.path.join(log_dir, match_id + LOG_SUFFIX),
        "png": os.path.join(summary_dir, match_id + "-match-summary.png"),
        "csv": os.path.join(summary_dir, match_id + "-match-summary.csv"),
    }
    names, final = match_log["players"], match_log["final"]
    write_match_log(paths["log"], match_id, match_log["started"], match_log["durationMs"],
                    names, match_log["params"], match_log["turns"], final)
    plot_summary(paths["png"], match_id, names, match_log["turns"], final)
    write_summary_csv(paths["csv"], match_id, names, final)
    return match_id, paths

####################################
