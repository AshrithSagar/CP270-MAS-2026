"""Training code of our agents (not imported by the agents at run time; each agent is self-contained).

  simcore.py          batched numpy copy of env/dynamics.py (many games at once)
  policies.py         batched opponents: zero, proportional, constant, catch-up, rule, aggressor
  es_rule.py          ES search that produced the parameters of agents/5_rule
  nnpolicy.py         NN features, batched MLP, small ONNX exporter (no onnx package needed)
  train_nn.py         ES training of agents/6_nn
  nn_theta.npy        weights currently in agents/6_nn/model.onnx
  test_nn_features.py the agent's features == the training features
"""
