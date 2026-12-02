"""mglab: our experiment tools around the course code (the course files are never modified).

Everything here only *uses* the course modules (run_match, tournament, match_log, env):
matches and tournaments are played by the course's own play_match / run_tournament, so they
behave exactly like the official runs. What mglab adds:

* results go to exps/<name>-match/ or exps/<name>-tournament/ (the course runners write next
  to the code; we keep our experiments separate),
* an exp.json with the settings of every experiment, a listing and side-by-side comparison
  of experiments, and per-set (single / pairs / all) totals,
* optional speed-ups for quick experiments (parallel matches, shorter MPC search),
* the training code of our agents (mglab/training) and a textual TUI (mglab/tui.py).

Run from migration-game/:  python -m mglab --help
"""

import os
import sys

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
GAME_DIR = os.path.dirname(PACKAGE_DIR)              # migration-game/ (course code)
AGENTS_DIR = os.path.join(GAME_DIR, "agents")
EXPS_DIR = os.path.join(GAME_DIR, "exps")

# make the course modules importable however mglab is started
if GAME_DIR not in sys.path:
    sys.path.insert(0, GAME_DIR)
