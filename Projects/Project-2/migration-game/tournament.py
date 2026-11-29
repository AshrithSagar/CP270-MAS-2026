"""Run a tournament between the submissions in the agents/ folder.

Usage (from the repository root):

    python tournament.py example                  # all submissions in agents/
    python tournament.py example --digits 0 1 2   # only these submissions
    python tournament.py example --turns 20       # override the number of turns
    python tournament.py example --seed 42        # repeat the seating of an earlier tournament

Every agent runs in its own process (see agent_worker.py).

A tournament has three sets of matches:

    1. single: every player plays a single-player game,
    2. pairs:  every pair of players plays a match,
    3. all:    8 matches with all players, each with a random seating (a random
               permutation of the players). The random seed is stored in
               tournament-summary.json, so the seating can be repeated with --seed.

Everything is saved in the folder <name>-tournament/ (in the root of the repository):

    <name>-tournament/
        tournament-summary.json    tournament info and the summary of every match
        scores.csv                 total score, timeouts and errors of every player over
                                   all their matches, sorted by total score (highest first)
        match-logs/                match logs of all matches, exactly as for single
                                   matches (see match_log.py), incl. match-summaries/
        <player>-match-logs/       one folder per player with copies of the match
                                   logs of all matches that player played in, and
                                   their summaries (png, csv) in match-summaries/

The folder must not exist yet, so a tournament is never mixed with an older one.
"""

import argparse
import csv
import itertools
import json
import os
import random
import re
import shutil
import time

from env import load_params
from match_log import SUMMARY_SUBDIR, ranks, save_match
from run_match import AGENTS_DIR, HERE, find_agent, now, play_match

# Number of matches with all players in set 3.
ALL_PLAYER_MATCHES = 8

# Allowed tournament names: letters, digits, "_", "-" and "." (no folders, no spaces).
TOURNAMENT_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def list_agents():
    """Return the names of all submission folders in agents/ (names starting with a digit), sorted.

    Raises ValueError if two folders start with the same digit.
    """
    names = sorted(name for name in os.listdir(AGENTS_DIR)
                   if name[:1].isdigit() and os.path.isdir(os.path.join(AGENTS_DIR, name)))
    digits = [name[0] for name in names]
    duplicates = sorted({d for d in digits if digits.count(d) > 1})
    if duplicates:
        raise ValueError(f"several folders in agents/ start with the same digit: {duplicates}")
    return names

####################################


def schedule(names, seed):
    """Return the list of matches of a tournament as (set name, players) pairs.

    1. "single": [a] for every player a,
    2. "pairs":  [a, b] for every pair of players (each pair once),
    3. "all":    all players, ALL_PLAYER_MATCHES times, each time in a random
                 seating order. The same seed always gives the same seatings.
    """
    rng = random.Random(seed)
    matches = [("single", [a]) for a in names]
    matches += [("pairs", [a, b]) for a, b in itertools.combinations(names, 2)]
    for _ in range(ALL_PLAYER_MATCHES):
        seating = list(names)
        rng.shuffle(seating)
        matches.append(("all", seating))
    return matches

####################################


def match_summary(match_id, set_name, match_log):
    """Summary of one finished match for tournament-summary.json."""
    final = match_log["final"]
    return {
        "matchId": match_id,
        "set": set_name,
        "players": match_log["players"],
        "started": match_log["started"],
        "durationMs": match_log["durationMs"],
        "scores": final["scores"],
        "ranks": ranks(final["scores"]),
        "finalShares": final["x"][1:],
        "finalMoney": final["m"],
        "timeouts": final["timeouts"],
        "errors": final["errors"],
        "outsideShare": final["x"][0],
    }

####################################


def total_scores(names, summaries):
    """Sum of the scores, timeouts and errors of every player over all its matches.

    Returns a list of (player, total score, number of matches, timeouts, errors),
    sorted by total score from highest to lowest.
    """
    totals = {name: 0.0 for name in names}
    counts = {name: 0 for name in names}
    timeouts = {name: 0 for name in names}
    errors = {name: 0 for name in names}
    for s in summaries:
        for player, score, t, e in zip(s["players"], s["scores"], s["timeouts"], s["errors"]):
            totals[player] += score
            counts[player] += 1
            timeouts[player] += t
            errors[player] += e
    rows = [(name, totals[name], counts[name], timeouts[name], errors[name]) for name in names]
    return sorted(rows, key=lambda row: row[1], reverse=True)

####################################


def run_tournament(name, names, params=None, base_dir=HERE, seed=None):
    """Play a full tournament between the submissions `names` and save everything.

    `seed` fixes the random seatings of the all-player matches; if it is None, a
    random seed is drawn. The seed used is stored in tournament-summary.json.
    The results go into base_dir/<name>-tournament/ (see the description of this
    module). Returns the path of the tournament folder.
    Raises ValueError for an invalid name and FileExistsError if the folder exists.
    """
    if not TOURNAMENT_NAME.match(name):
        raise ValueError(f"invalid tournament name {name!r}: use letters, digits, '_', '-' or '.'")
    params = params if params is not None else load_params()
    folder = os.path.join(base_dir, f"{name}-tournament")
    if os.path.exists(folder):
        raise FileExistsError(f"{os.path.relpath(folder)}/ already exists; choose another tournament name")
    os.makedirs(folder)
    log_dir = os.path.join(folder, "match-logs")
    for player in names:
        os.makedirs(os.path.join(folder, f"{player}-match-logs", SUMMARY_SUBDIR))

    started = now()
    start_clock = time.perf_counter()
    if seed is None:
        seed = random.randrange(1_000_000)
    matches = schedule(names, seed)
    summaries = []
    for k, (set_name, players) in enumerate(matches, start=1):
        _, match_log = play_match(players, params)
        match_id, paths = save_match(match_log, log_dir=log_dir)
        summaries.append(match_summary(match_id, set_name, match_log))
        # copy the match log and its summaries into the folder of every player of this match
        for player in set(players):
            player_dir = os.path.join(folder, f"{player}-match-logs")
            shutil.copy2(paths["log"], player_dir)
            shutil.copy2(paths["png"], os.path.join(player_dir, SUMMARY_SUBDIR))
            shutil.copy2(paths["csv"], os.path.join(player_dir, SUMMARY_SUBDIR))
        scores = ", ".join(f"{p}={s:.3f}" for p, s in zip(players, summaries[-1]["scores"]))
        print(f"[{k}/{len(matches)}] match {match_id} ({set_name}): {scores}")

    summary = {
        "tournament": name,
        "started": started,
        "durationMs": round(1000 * (time.perf_counter() - start_clock)),
        "players": list(names),
        "seed": seed,
        "params": params,
        "matches": summaries,
    }
    with open(os.path.join(folder, "tournament-summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(folder, "scores.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["player", "totalScore", "matches", "timeouts", "errors"])
        writer.writerows(total_scores(names, summaries))
    return folder

####################################


def main():
    """Command line entry point: run a tournament and print the totals of every player."""
    parser = argparse.ArgumentParser(description="Run a tournament between submissions in agents/.")
    parser.add_argument("name", help="tournament name; results go to <name>-tournament/")
    parser.add_argument("--digits", nargs="+", help="only these submissions (default: all in agents/)")
    parser.add_argument("--turns", type=int, help="override the number of turns from params.json")
    parser.add_argument("--seed", type=int, help="seed for the random seatings (default: random)")
    args = parser.parse_args()
    try:
        names = [find_agent(d) for d in args.digits] if args.digits else list_agents()
    except ValueError as err:
        parser.error(str(err))
    if len(set(names)) != len(names) or not names:
        parser.error("list every submission once")
    overrides = {"turns": args.turns} if args.turns is not None else None
    try:
        folder = run_tournament(args.name, names, load_params(overrides=overrides), seed=args.seed)
    except (ValueError, FileExistsError) as err:
        parser.error(str(err))

    print(f"\n{'player':<20}{'total score':>14}{'matches':>9}{'timeouts':>10}{'errors':>8}")
    with open(os.path.join(folder, "scores.csv"), encoding="utf-8") as f:
        for row in list(csv.reader(f))[1:]:
            print(f"{row[0]:<20}{float(row[1]):>14.4f}{row[2]:>9}{row[3]:>10}{row[4]:>8}")
    print(f"\nsaved in {os.path.relpath(folder)}/")

####################################


if __name__ == "__main__":
    main()
