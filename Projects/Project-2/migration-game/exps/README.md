# exps/: our experiment results

Written by `python -m mglab ...` (see `mglab/README.md`). The course scripts still write to
their usual places (`match-logs/`, `<name>-tournament/`); only our runs come here.

* `<name>-match/`, `<name>-tournament/`: same files as the course runners write, plus `exp.json`
  (settings of the run, `official_equivalent`)
* `training/<name>-nn/`, `training/<name>-rule/`: training runs

Only the small result files are committed (`exp.json`, `scores.csv`, `tournament-summary.json`,
match summary csv / png, training results); the full per-turn match logs are ignored
(see `.gitignore`), because a tournament writes tens of MB of them.
