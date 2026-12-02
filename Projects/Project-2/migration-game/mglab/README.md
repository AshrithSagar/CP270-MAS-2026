# mglab: our experiment tools around the course code

The course files (`run_match.py`, `tournament.py`, `match_log.py`, `agent_*.py`, `env/`) are
**never modified**. mglab imports them and calls the same functions the official runs use, so a
match or tournament here is played exactly like Sir's. The only difference is that results go to
`exps/` instead of next to the code. Run everything from `migration-game/`.

```bash
python -m mglab agents                                # list submissions
python -m mglab match 4 5 6 --name mpc-rule-nn        # -> exps/mpc-rule-nn-match/
python -m mglab tournament --name full --seed 2       # -> exps/full-tournament/  (= official)
python -m mglab exps                                  # list experiments
python -m mglab show full                             # totals + single/pairs/all split
python -m mglab show full quick1                      # compare experiments side by side
python -m mglab tui                                   # terminal UI (uv sync --group tui)
```

| option (match / tournament) | effect | official? |
|---|---|---|
| (none) | course `play_match` / `run_tournament` with `params.json` | yes |
| `--seed S` | fixed seatings of the all-player matches (as in `tournament.py`) | yes |
| `--jobs J` | play J tournament matches at the same time (same schedule and files) | no: agents share CPUs |
| `--quick SEC` | sets `MG_TIME_BUDGET` = search time per turn of our MPC agents | no |
| `--set turns=20 ...` | override parameters for this run (like `--turns` of the course scripts) | no |
| `--sandbox limits` | agents under (approximately) the official limits, see below | closer to it |
| `--sandbox docker` | every agent in a container with exactly the official limits | closest |

Every experiment folder also gets an `exp.json` with these settings and
`"official_equivalent": true/false`. Use `--jobs` / `--quick` / `--set` to explore quickly; check
final numbers with a plain run.

## Sandbox: the official resource limits

Officially every agent runs in its own container: **1 CPU, 1 GB RAM, no network, read-only file
system except `/tmp`**. The course runners do not enforce any of this locally (agents are normal
processes). Officially, too much memory gets the agent killed: a crash, so `d = 0` for the rest of
the game. Too little CPU is not killed but throttled, so slow turns become timeouts. Writing
outside `/tmp` raises an error.

| mode | CPU | memory | file system | network |
|---|---|---|---|---|
| `off` (default) | all cores | unlimited | writable | yes |
| `limits` | 1 thread per agent (BLAS/OpenMP); pinned to its own core on Linux | watched; killed above the limit, like the OOM killer | read-only copy of the submission | not blocked |
| `docker` | `--cpus 1` | `--memory 1g` | `--read-only`, `/tmp` writable, submission mounted read-only | `--network none` |

```bash
python -m mglab match 4 5 6 --sandbox limits          # prints the peak memory of every agent
python -m mglab sandbox-build                         # once: image with Python 3.14 + requirements.txt
python -m mglab tournament --name real --sandbox docker
```

How it works without touching the course code: for the run, `agent_worker.subprocess` (that
module's reference only) is replaced by a shim whose `Popen` starts the agent under the limits;
the course `AgentProcess` logic (protocol, timeouts, restarts) is unchanged. Use `--jobs 1` for
realistic timing: parallel matches share the cores. Peak memory per agent and any kills are
stored in `exp.json`.

Measured (`limits`, 8-player match, 100 turns): every agent is far below 1 GB
(`6_nn` 54 MB, MPC agents 36 MB, others 16–31 MB), with no timeouts.

## Layout

| path | what |
|---|---|
| `runner.py` | match / tournament wrappers around the course functions |
| `results.py` | read `exps/`: list, scores (with set split), compare |
| `__main__.py` | the command line above |
| `sandbox.py`, `sandbox.Dockerfile` | `--sandbox limits / docker` |
| `tui.py` | textual TUI: Run tab (agents, options, live output, progress) and Results tab (browse, compare) |
| `training/` | how our agents' parameters were made: batched simulator, ES rule search, NN training, ONNX export |

## Training

```bash
python -m mglab.training.es_rule --gens 30 --name r1         # -> exps/training/r1-rule/best_params.json
python -m mglab.training.train_nn --gens 700 --name nn1      # -> exps/training/nn1-nn/{theta.npy,model.onnx}
python -m mglab.training.train_nn --gens 400 --name ft --init mglab/training/nn_theta.npy --install
python -m mglab.training.test_nn_features                    # agent features == training features
```

`--install` copies the new `model.onnx` into `agents/6_nn/` and its weights to
`mglab/training/nn_theta.npy` (the weights behind the shipped model).

## TUI

```bash
uv sync --group tui
uv run python -m mglab tui
```

* **Run tab:** tick agents, choose Tournament or Match, set the options, then Run. It runs the same
  `python -m mglab ...` command as the CLI and streams its output, with a progress bar for
  tournaments. Stop sends Ctrl-C, so the course code closes the agent processes.
* **Results tab:** experiments, newest first. Enter shows the scores, space marks an experiment, and c compares the marked ones.
