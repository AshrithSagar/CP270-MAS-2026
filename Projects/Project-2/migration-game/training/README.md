# Training

Not used by the agents at run time (each agent folder is self-contained). Run from `migration-game/`.

| file                  | purpose                                                                                            |
| --------------------- | -------------------------------------------------------------------------------------------------- |
| `simcore.py`          | batched numpy copy of `env/dynamics.py` (many games at once) for fast training                     |
| `policies.py`         | batched opponents for training: zero, proportional, constant, catch-up, parametric rule, aggressor |
| `es_rule.py`          | evolution-strategy search that produced the parameters of `agents/5_rule`                          |
| `nnpolicy.py`         | NN features, batched MLP, small ONNX exporter (no `onnx` package needed)                           |
| `train_nn.py`         | evolution-strategy training of the NN against the pool + self-play                                 |
| `nn_theta.npy`        | trained weights currently exported to `agents/6_nn/model.onnx`                                     |
| `test_nn_features.py` | checks the agent computes exactly the training features                                            |

```bash
python training/es_rule.py 30                                   # rule search (prints best parameters)
python training/train_nn.py 700 training/run                    # NN from scratch
NN_INIT=training/nn_theta.npy python training/train_nn.py 400 training/run   # fine-tune
python -c "import sys; sys.path.insert(0,'training'); import numpy as np; from nnpolicy import export_onnx; export_onnx(np.load('training/run/theta.npy'), 'agents/6_nn/model.onnx')"
python training/test_nn_features.py
```

Evaluation is always done with the official runners (`run_match.py`, `tournament.py`).
For quick runs, `MG_TIME_BUDGET=0.15` shortens the search of the MPC agents (default 0.5 s per turn).
