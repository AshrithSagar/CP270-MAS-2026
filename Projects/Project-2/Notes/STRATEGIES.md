# Agents

## What the v2 parameters change

`a=-3, b=3, c=-0.1` → `Fbar(x) = -3x² + 3x - 0.1`

| share x        | 0         | 0.035 | 0.1  | 0.25 | 0.5            | 0.65           | 0.97 |
| -------------- | --------- | ----- | ---- | ---- | -------------- | -------------- | ---- |
| Fbar           | **-0.10** | 0     | 0.17 | 0.46 | **0.65** (max) | 0.58           | 0    |
| revenue x·Fbar | 0         | 0     | 0.02 | 0.12 | 0.33           | **0.38** (max) | 0    |

- **Nobody gets any population for free.** Everyone starts at share 0 with `Fbar(0) < 0`, worse
  than the outside option. The first bids decide who gets the population: **the opening works like an auction**.
- **Network effect below x = 0.5.** Fbar rises with share, so whoever leads keeps the lead, and a
  player at ~0 share cannot get back in without paying. Two players at 0.5/0.5 is a stable,
  profitable split (each earns 0.33/time).
- **Money is worth about as much as share now.** One unit of money held all game ≈ 99·0.1 + 1 = 10.9 points; one
  unit of share ≈ 99·0.1 + 3 = 12.9. Doing nothing (`0_zero`) scores **10.9 per match**, the floor to beat.
- **The overspend trap.** The budget is checked at the start of a turn, at the current (small) share.
  Bid 20 at share 0 and your share jumps to 0.7 within the turn, so you pay 20 per member and your
  money goes negative. With negative money your budget is 0 and you cannot defend: anyone takes
  your share next turn, and the negative money counts against you every turn.
- **End game.** Terminal share has weight 3, so a cheap grab in the last turns pays off; incumbents with little money cannot respond.
- **8-player matches are a war of attrition.** Usually nobody beats hoarding there by much;
  the points are made in singles and pairs, and by not losing in the crowded games.
- **Results are non-transitive.** Strategies beat each other in cycles (rule > lookahead > aggressor > rule ...), so an agent that
  adapts to its opponents is favoured.

## The agents

| folder                                   | idea                                                                                                                                                                                                                                                                                                                                                               | time/turn |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------- |
| `0_zero`, `1_proportional`, `2_catch_up` | course examples (untouched)                                                                                                                                                                                                                                                                                                                                        | 0         |
| `3_lookahead`                            | grid search, hold incentive 10 turns, heuristic tail value. Fixed: py3.13 `except` syntax, unstable RK4 with many players, now uses `action.value`                                                                                                                                                                                                                 | ~15–90 ms |
| `4_mpc`                                  | **full-horizon receding-horizon MPC**: re-plans the whole remaining schedule (blocks of 1,2,4,8… turns + end-game block) every turn, simulates to the end with exact score; opponents = linear feedback policies refitted every turn by ridge regression; robust opening against several bid hypotheses; money-reserve penalty; hysteresis; anytime `action.value` | ≤ 0.5 s   |
| `5_rule`                                 | rule found by evolution-strategy search (`mglab/training/es_rule.py`): open with 4.5, then close half of the payoff gap to the best rival, give up below 22 % share (keep money), spend 30 % of money in the last 19 turns if share is small                                                                                                                             | ~0 ms     |
| `6_nn`                                   | **neural network (ONNX)**, MLP 16→32→32→1, trained with evolution strategies (`mglab/training/train_nn.py`) against an opponent pool and itself, then fine-tuned against strong defenders and 8-player games                                                                                                                                                             | < 1 ms    |
| `7_mpc_cautious`                         | `4_mpc` with a prior that opponents retaliate (close 60 % of a payoff gap) → avoids starting wars; best in pairs                                                                                                                                                                                                                                                   | ≤ 0.5 s   |
| `8_aggressor`                            | sparring partner, stands in for aggressive teams (opens with 12, always out-bids)                                                                                                                                                                                                                                                                                  | 0         |

## Results

`python tournament.py official --seed 2` with all agents 0–8 (53 matches: single, all pairs, 8 all-player):

| player         | total score | timeouts | errors |
| -------------- | ----------- | -------- | ------ |
| 4_mpc          | **331.5**   | 0        | 0      |
| 7_mpc_cautious | 327.4       | 0        | 0      |
| 6_nn           | 319.9       | 0        | 0      |
| 5_rule         | 319.5       | 0        | 0      |
| 3_lookahead    | 304.0       | 0        | 0      |
| 2_catch_up     | 207.1       | 0        | 0      |
| 0_zero         | 185.3       | 0        | 0      |
| 8_aggressor    | 144.9       | 0        | 0      |
| 1_proportional | 101.0       | 0        | 0      |

Run on a 2-CPU machine with all agent processes sharing it; the official tournament gives every
agent its own CPU, so the MPC agents should have even more margin there. The MPC agents search for
at most 0.5 s per turn (actTimeout 1.0 s), stop early if the next search step would not fit, and keep
`action.value` updated, so even a timeout plays their best incentive so far instead of 0.

The top four are within ~4 % of each other and their order depends on the field and the seating.
The real opponents are other teams' agents, not these, so pick an agent that is robust.

## Current best for submission

- **Safest:** `5_rule` or `6_nn`. They take ~0 ms, so a slow tournament machine can't hurt them, and they rank near the top in every field we tried.
- **Highest ceiling:** `4_mpc`. It adapts to whatever the opponents do, but depends on CPU speed (it keeps
  `action.value` up to date, so a slow turn degrades gracefully instead of playing 0).

## Ideas to try out

- Hybrid: MPC that uses the NN / rule as its own default plan and as the opponent prior.
- PSRO-style loop: add each new agent to the NN training pool and retrain (needs batched MPC-lite opponents).

## Literature

- Population games, the Smith dynamic, and why rest points are Nash equilibria: Sandholm, [Population Games and Evolutionary Dynamics](https://www.ssc.wisc.edu/~whs/teaching/805/handbook.pdf); [Pairwise comparison dynamics](https://users.ssc.wisc.edu/~whs/research/sg.pdf).
- Incentive design for learning populations: [Incentive Designs for Learning Agents to Stabilize Coupled Exogenous Systems](https://arxiv.org/html/2403.18164v2); [Inducing Social Optimality in Games via Adaptive Incentive Design](https://arxiv.org/pdf/2204.05507); [Optimal dynamic incentive scheduling for Hawk-Dove games](https://www.biorxiv.org/content/10.1101/2021.08.15.456406.full.pdf).
- Market share differential games (advertising = incentives): [Closed-Loop Advertising Strategies in a Duopoly](https://pubsonline.informs.org/doi/fpi/10.1287/mnsc.43.1.54); [Advertising in an Oligopoly](https://ar5iv.labs.arxiv.org/html/1510.08017).
- Game-theoretic MPC with opponent models: [Learning MPC for Competitive Autonomous Racing](https://arxiv.org/pdf/2005.00826); [Learning Strategies from Generalized Nash Equilibrium for MPC](https://arxiv.org/pdf/2411.13983).
- Training against a population: [PSRO survey](https://arxiv.org/html/2403.02227v2); [Empirical Game-Theoretic Analysis survey](https://arxiv.org/pdf/2403.04018).
- Neural policies without gradients: [Evolution Strategies as a Scalable Alternative to RL](https://arxiv.org/abs/1703.03864).
- Tournament robustness: [Properties of winning Iterated Prisoner's Dilemma strategies](https://arxiv.org/html/2001.05911v2).
