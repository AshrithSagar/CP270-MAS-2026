# tools/ — our dev tools for the Migration game (not part of any submission)

These live outside `migration-game/`. They find the course
code and the agents at `../migration-game/` automatically, so run them from anywhere.

| file                  | what it does                                                                                               |
| --------------------- | ---------------------------------------------------------------------------------------------------------- |
| `bench.py`            | plays matches in-process (~10x faster than `run_match.py`); also the official tournament schedule          |
| `trace.py`            | turn-by-turn trace of one match (shares, money, incentives)                                                |
| `simcore.py`          | batched numpy copy of `env/dynamics.py` (RK4, many games at once); matches the env to ~1e-6                |
| `policies.py`         | batched opponent policies for training: zero, proportional, constant, catch-up, parametric rule, aggressor |
| `es_rule.py`          | evolution-strategy search of the rule parameters used in `agents/5_rule`                                   |
| `nnpolicy.py`         | NN features, batched MLP forward pass, small hand-written ONNX exporter (no `onnx` package needed)         |
| `train_nn.py`         | trains the NN with OpenAI-style evolution strategies vs an opponent pool + self-play                       |
| `test_nn_features.py` | checks `agents/6_nn/main.py` computes exactly the training features                                        |
| `runs/`               | trained NN weights (`nn_run1` = first training, `nn_run2` = fine-tuned, used in `6_nn`)                    |
| `logs/`               | logs of the training runs and tournaments behind `Notes/STRATEGIES.md`                                     |

```bash
python tools/bench.py 4 5 6                          # one match (digits of agents/ folders)
python tools/bench.py --tournament 0 1 2 3 4 5 6 7 8 # official schedule, in-process
MG_TIME_BUDGET=0.12 python tools/bench.py ...        # shorter MPC search for quick tests
python tools/trace.py 4 0 1 2
```

Retrain / fine-tune the NN and put it into the agent:

```bash
python tools/train_nn.py 700 tools/runs/nn_run1
NN_INIT=tools/runs/nn_run1/theta.npy python tools/train_nn.py 400 tools/runs/nn_run2
python -c "import sys; sys.path.insert(0,'tools'); import numpy as np; from nnpolicy import export_onnx; export_onnx(np.load('tools/runs/nn_run2/theta.npy'), 'migration-game/agents/6_nn/model.onnx')"
python tools/test_nn_features.py
```

Also run the official runner (separate processes, real time limits):
`cd migration-game && python run_match.py 4 5 6` / `python tournament.py <name>`.
