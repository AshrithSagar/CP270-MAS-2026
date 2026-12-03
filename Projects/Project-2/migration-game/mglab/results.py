"""Read experiments back from exps/: list them, show scores, compare them.

Works on the files the course code writes (scores.csv, tournament-summary.json, match summary
csv) plus our exp.json, so it also reads tournaments run with the plain course tournament.py
if their folder is moved into exps/.
"""

import csv
import json
import os

from . import EXPS_DIR

SETS = ("single", "pairs", "all")


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def experiments():
    """All experiments in exps/, newest first: dicts with name, kind, folder, created, players, note."""
    rows = []
    if not os.path.isdir(EXPS_DIR):
        return rows
    for entry in os.listdir(EXPS_DIR):
        folder = os.path.join(EXPS_DIR, entry)
        if not os.path.isdir(folder):
            continue
        kind = (
            "tournament"
            if entry.endswith("-tournament")
            else "match"
            if entry.endswith("-match")
            else None
        )
        if kind is None:
            continue
        meta = _read_json(os.path.join(folder, "exp.json")) or {}
        summary = _read_json(os.path.join(folder, "tournament-summary.json")) or {}
        created = meta.get("created") or summary.get("started") or ""
        note = []
        if meta.get("quick") is not None:
            note.append(f"quick={meta['quick']}")
        if meta.get("jobs", 1) > 1:
            note.append(f"jobs={meta['jobs']}")
        if meta.get("overrides"):
            note.append(" ".join(f"{k}={v}" for k, v in meta["overrides"].items()))
        box = (meta.get("sandbox") or {}).get("sandbox", "off")
        if box != "off":
            note.append(f"sandbox={box}")
        if summary.get("seed") is not None:
            note.append(f"seed={summary['seed']}")
        rows.append(
            {
                "name": entry,
                "kind": kind,
                "folder": folder,
                "created": created,
                "players": meta.get("players") or summary.get("players") or [],
                "note": ", ".join(note),
            }
        )
    return sorted(rows, key=lambda r: r["created"], reverse=True)


def find(name):
    """Folder of an experiment, by full folder name or by the name given when it was run."""
    for cand in (name, f"{name}-tournament", f"{name}-match"):
        folder = os.path.join(EXPS_DIR, cand)
        if os.path.isdir(folder):
            return folder
    if os.path.isdir(name):
        return os.path.abspath(name)
    raise FileNotFoundError(f"no experiment {name!r} in {os.path.relpath(EXPS_DIR)}/")


def scores(folder):
    """Per-player results of one experiment, best first.

    Each row: player, total, matches, timeouts, errors, and (tournaments) single/pairs/all totals.
    """
    summary = _read_json(os.path.join(folder, "tournament-summary.json"))
    if summary:
        rows = {
            p: {
                "player": p,
                "total": 0.0,
                "matches": 0,
                "timeouts": 0,
                "errors": 0,
                **{s: 0.0 for s in SETS},
            }
            for p in summary["players"]
        }
        for m in summary["matches"]:
            for p, sc, t, e in zip(
                m["players"], m["scores"], m["timeouts"], m["errors"]
            ):
                r = rows[p]
                r["total"] += sc
                r["matches"] += 1
                r["timeouts"] += t
                r["errors"] += e
                r[m["set"]] = r.get(m["set"], 0.0) + sc
        return sorted(rows.values(), key=lambda r: -r["total"])
    # a single match: the course's summary csv
    sdir = os.path.join(folder, "match-logs", "match-summaries")
    files = (
        sorted(f for f in os.listdir(sdir) if f.endswith(".csv"))
        if os.path.isdir(sdir)
        else []
    )
    out = []
    for f in files:
        with open(os.path.join(sdir, f), encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if not row.get("player") or row["player"] == "outside option":
                    continue
                out.append(
                    {
                        "player": row["player"],
                        "total": float(row["score"]),
                        "matches": 1,
                        "timeouts": int(row["timeouts"]),
                        "errors": int(row["errors"]),
                        "share": float(row["finalShare"]),
                        "money": float(row["finalMoney"]),
                    }
                )
    return sorted(out, key=lambda r: -r["total"])


def format_scores(folder):
    rows = scores(folder)
    if rows and "single" in rows[0]:
        head = f"{'player':<20}{'total':>10}{'single':>9}{'pairs':>9}{'all':>9}{'matches':>9}{'timeouts':>10}{'errors':>8}"
        lines = [head] + [
            f"{r['player']:<20}{r['total']:>10.2f}{r['single']:>9.2f}{r['pairs']:>9.2f}{r['all']:>9.2f}"
            f"{r['matches']:>9}{r['timeouts']:>10}{r['errors']:>8}"
            for r in rows
        ]
    else:
        head = f"{'player':<20}{'score':>10}{'share':>9}{'money':>9}{'timeouts':>10}{'errors':>8}"
        lines = [head] + [
            f"{r['player']:<20}{r['total']:>10.4f}{r['share']:>9.4f}{r['money']:>9.4f}"
            f"{r['timeouts']:>10}{r['errors']:>8}"
            for r in rows
        ]
    return "\n".join(lines)


def compare(folders):
    """Table player x experiment of total scores (and the rank in each experiment)."""
    tables = [
        {r["player"]: (r["total"], k + 1) for k, r in enumerate(scores(f))}
        for f in folders
    ]
    players = sorted(
        {p for t in tables for p in t},
        key=lambda p: -sum(t.get(p, (0, 0))[0] for t in tables),
    )
    names = [os.path.basename(f) for f in folders]
    width = max(14, *(len(n) + 2 for n in names))
    lines = [f"{'player':<20}" + "".join(f"{n:>{width}}" for n in names)]
    for p in players:
        cells = "".join(
            f"{t[p][0]:>{width - 5}.2f} (#{t[p][1]})" if p in t else f"{'-':>{width}}"
            for t in tables
        )
        lines.append(f"{p:<20}{cells}")
    return "\n".join(lines)
