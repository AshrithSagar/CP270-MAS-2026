"""Play one game between submissions from the agents/ folder.

Usage (from the repository root):

    python run_match.py 0 1 2
    python run_match.py 0 1 --turns 10

Every submission is a folder agents/<digit><rest of the name>/ (e.g. agents/1_proportional/)
with a main.py that defines agent(observation, configuration, action). A match is started
by listing the digits of the submissions. The same submission may appear more than
once. Player i (1-based in rules.md) is the i-th digit on the command line.

After the game, the match log, a summary plot and a summary csv are saved in
match-logs/ (see match_log.py).

Every submission runs in its own process (see agent_worker.py); its code is never
imported into this process. An agent that needs more than actTimeout seconds in a
turn is stopped for that turn and plays its action.value (0 if it did not set it).
"""

import argparse
import datetime
import os
import time
from concurrent.futures import ThreadPoolExecutor

from agent_worker import AgentProcess
from env import Game, load_params
from match_log import save_match, turn_record

# Directory of this file; the submissions are in agents/ next to it.
HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS_DIR = os.path.join(HERE, "agents")


def find_agent(digit):
    """Return the name of the folder in agents/ that starts with `digit` (0 to 9).

    Raises ValueError if `digit` is not a single digit, or if no folder or more
    than one folder starts with it.
    """
    if len(digit) != 1 or not digit.isdigit():
        raise ValueError(f"{digit!r} is not a single digit 0-9")
    matches = sorted(name for name in os.listdir(AGENTS_DIR)
                     if name.startswith(digit) and os.path.isdir(os.path.join(AGENTS_DIR, name)))
    if len(matches) != 1:
        found = ", ".join(matches) if matches else "none"
        raise ValueError(f"need exactly one folder in agents/ starting with {digit}, found: {found}")
    return matches[0]

####################################


def now():
    """Current local date and time as an ISO 8601 string with the UTC offset."""
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")

####################################


def play_match(names, params=None):
    """Play one full game between the submissions `names`.

    Every submission runs in its own process. Each turn all agents get the
    shared observation plus their own agentIndex, and the configuration (all
    parameters), at the same time; each has actTimeout seconds to answer. An
    agent that is too slow plays the value of its action.value (a timeout);
    an agent that raises an exception, returns no number, has crashed or failed
    to load plays d = 0 (an error). Problems are printed, and the game counts the
    timeouts and errors of every player.

    Returns (game, match_log): the finished Game and the data for the match log,
    {"started", "durationMs", "players", "params", "turns", "final"} (see match_log.py).
    Nothing is written to disk here; match_log.save_match does that.
    """
    params = params if params is not None else load_params()
    started = now()
    start_clock = time.perf_counter()   # monotonic clock for the duration
    def start(name):
        """Start the process of one submission."""
        return AgentProcess(os.path.join(AGENTS_DIR, name), name, params["importTimeout"])

    ####################################

    # start all agents at the same time
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        agents = list(pool.map(start, names))
    try:
        for agent in agents:
            if agent.load_error:
                print(f"[{agent.name}] failed to load:\n{agent.load_error}")
        game = Game(len(names), params)
        records = []
        while not game.done:
            shared = game.observation()
            # send all requests first, so all agents think at the same time
            for i, agent in enumerate(agents):
                agent.send(dict(shared, agentIndex=i), params)
            # each wrapper stops waiting for its agent after actTimeout seconds and then
            # reports; the grace period covers the time the report needs to arrive
            deadline = time.perf_counter() + params["actTimeout"] + params["actTimeoutGrace"]
            actions, timed_out = [], []
            for agent in agents:
                action = agent.receive(deadline - time.perf_counter())
                report_problem(agent, game.turn)
                actions.append(action)
                timed_out.append(agent.last_problem == "timeout")
            game.step(actions, timed_out)
            records.append(turn_record(shared, actions, game))
    finally:
        for agent in agents:
            agent.close()
    duration_ms = round(1000 * (time.perf_counter() - start_clock))
    match_log = {"started": started, "durationMs": duration_ms, "players": list(names), "params": params,
                 "turns": records, "final": game.observation()}
    return game, match_log

####################################


def report_problem(agent, turn):
    """Print what went wrong with an agent in this turn (nothing if it answered in time).

    A worker that never loaded is reported once, when it fails to load, not every turn.
    """
    problem = agent.last_problem
    if problem == "error":
        print(f"[{agent.name}] error in agent() in turn {turn}:\n{agent.last_error}")
    elif problem == "timeout" and agent.timeout_action is not None:
        print(f"[{agent.name}] no answer within actTimeout in turn {turn}: stopped, "
              f"plays its action.value = {agent.timeout_action!r}")
    elif problem == "timeout":
        print(f"[{agent.name}] no answer within actTimeout in turn {turn}: stopped, "
              f"wrapper did not report in time, plays d = 0")
    elif problem == "dead" and agent.load_error is None and not agent.crash_reported:
        print(f"[{agent.name}] process died in turn {turn}: plays d = 0 for the rest of the game")
        agent.crash_reported = True

####################################


def main():
    """Command line entry point: play one game and print the result."""
    parser = argparse.ArgumentParser(description="Play one game between submissions in agents/.")
    parser.add_argument("digits", nargs="+", help="first digit of each submission folder in agents/")
    parser.add_argument("--turns", type=int, help="override the number of turns from params.json")
    args = parser.parse_args()
    try:
        names = [find_agent(digit) for digit in args.digits]
    except ValueError as err:
        parser.error(str(err))
    overrides = {"turns": args.turns} if args.turns is not None else None
    game, match_log = play_match(names, load_params(overrides=overrides))
    match_id, paths = save_match(match_log)

    print(f"{'player':<20}{'score':>12}{'share':>10}{'money':>10}{'timeouts':>10}{'errors':>8}")
    for i, name in enumerate(names):
        print(f"{name:<20}{game.scores[i]:>12.4f}{game.x[i + 1]:>10.4f}{game.m[i]:>10.4f}"
              f"{game.timeouts[i]:>10d}{game.errors[i]:>8d}")
    print(f"{'outside option':<20}{'':>12}{game.x[0]:>10.4f}")
    print(f"\nmatch {match_id} saved:")
    for path in paths.values():
        print("  " + os.path.relpath(path))

####################################


if __name__ == "__main__":
    main()
