"""Command line of mglab. Run from migration-game/ (or with uv: `uv run python -m mglab ...`).

  python -m mglab agents                               list the submissions in agents/
  python -m mglab match 4 5 6 [--name N]               one match  -> exps/N-match/
  python -m mglab tournament [--digits 0 3 4] [--name N] [--seed S] [--jobs J]
                                                        tournament -> exps/N-tournament/
  python -m mglab exps                                 list experiments
  python -m mglab show N [N2 ...]                      scores of one experiment / compare several
  python -m mglab tui                                  terminal UI (needs: uv sync --group tui)

Options for match / tournament:
  --set KEY=VALUE ...   override parameters from params.json for this run (e.g. --set turns=20)
  --quick SECONDS       search time per turn of our MPC agents (MG_TIME_BUDGET), for quick runs
  --jobs J              (tournament) play J matches at the same time; faster, not official timing

Without --jobs/--quick/--set the run is exactly the official one (course code, same settings).
"""

import argparse
import json
import os
import sys

from . import results, runner


def _parse_sets(items):
    out = {}
    for item in items or []:
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"--set expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m mglab", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("agents", help="list the submissions in agents/")

    p = sub.add_parser("match", help="play one match (course play_match) into exps/")
    p.add_argument("digits", nargs="+")
    p.add_argument("--name")
    p.add_argument("--set", nargs="+", metavar="KEY=VALUE")
    p.add_argument("--quick", type=float, metavar="SECONDS")

    p = sub.add_parser("tournament", help="run a tournament (course run_tournament) into exps/")
    p.add_argument("--digits", nargs="+")
    p.add_argument("--name")
    p.add_argument("--seed", type=int)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--set", nargs="+", metavar="KEY=VALUE")
    p.add_argument("--quick", type=float, metavar="SECONDS")

    sub.add_parser("exps", help="list experiments in exps/")
    p = sub.add_parser("show", help="scores of an experiment, or a comparison of several")
    p.add_argument("names", nargs="+")
    sub.add_parser("tui", help="terminal user interface (textual)")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "agents":
            for digit, name, has_model in runner.list_agents():
                print(f"{digit}  {name}{'  (model)' if has_model else ''}")
        elif args.cmd == "match":
            folder, game, _ = runner.match(args.digits, args.name, _parse_sets(args.set), args.quick)
            print(results.format_scores(folder))
            print(f"{'outside option':<20}{'':>10}{game.x[0]:>9.4f}")
            print(f"\nsaved in {os.path.relpath(folder)}/")
        elif args.cmd == "tournament":
            folder = runner.tournament(args.digits, args.name, args.seed, args.jobs,
                                       _parse_sets(args.set), args.quick)
            print("\n" + results.format_scores(folder))
            print(f"\nsaved in {os.path.relpath(folder)}/")
        elif args.cmd == "exps":
            rows = results.experiments()
            if not rows:
                print("no experiments yet")
            for r in rows:
                print(f"{r['created'][:19]:<21}{r['name']:<40}{len(r['players']):>3} players  {r['note']}")
        elif args.cmd == "show":
            folders = [results.find(n) for n in args.names]
            print(results.format_scores(folders[0]) if len(folders) == 1 else results.compare(folders))
        elif args.cmd == "tui":
            try:
                from .tui import run
            except ImportError as err:
                sys.exit(f"the TUI needs textual: uv sync --group tui  ({err})")
            run()
    except (ValueError, FileExistsError, FileNotFoundError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
