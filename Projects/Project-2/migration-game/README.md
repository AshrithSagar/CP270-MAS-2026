# Migration game

A small coding competition for the course *Multi Agent Systems, Control and Learning*:
the Migration game, an incentivized population game.
Players pay incentives to attract the mass of a population that revises its strategy
with the Smith dynamic. The rules are in [rules.pdf](rules.pdf) (and [rules.md](rules.md)).

## Files
```
rules.pdf              rules of the game and the tournament
rules.md               the same rules as text, with all parameters and edge cases
env/params.json        parameter values; their meanings are in rules.md
env/dynamics.py        game dynamics: payoffs, Smith dynamic, money ODE, integration (scipy),
                       budget, Game class
env/__init__.py        makes env a package; re-exports Game, load_params
agents/                submissions: one folder per agent with main.py named <digit><name>
                       (examples: 0_zero, 1_proportional, 2_catch_up)
run_match.py           plays one game between submissions from agents/
agent_worker.py        runs each submission in its own process, with the time limits
agent_wrapper.py       imports a submission's main.py and answers each turn (used by agent_worker.py)
match_log.py           saves the match log, summary plot and summary csv of a match
tournament.py          runs a tournament between submissions from agents/
```

## Setup
```bash
pip install -r requirements.txt
```

## Writing your agent
1. Copy one of the example folders in `agents/` to a new folder whose name starts with an
   unused digit, e.g. `agents/3_my_team/`. The digit is how you select the agent in a match.
2. Edit `main.py`. It must define `agent(observation, configuration, action)`, which is called
   once per turn and returns your incentive `d_i` for that turn (one number). `observation` holds
   the current state of the game (`agentIndex`, `turn`, `x`, `m`, `budgets`, `lastIncentives`,
   `scores`, `timeouts`, `errors`) and `configuration` all parameters from `env/params.json`.
   Store your current choice in `action.value` while computing (it starts at 0 every turn):
   if `agent()` does not return in time, `action.value` is played. See the rules for details.
3. Only the Python standard library, `numpy` and `onnxruntime` are allowed. Neural networks must
   be exported to ONNX and loaded once at import time, by a path relative to your folder
   (e.g. `onnxruntime.InferenceSession("model.onnx")` with `model.onnx` next to `main.py`).
4. Stay within the time limits: `actTimeout` seconds per turn and `importTimeout` seconds to
   import `main.py` (see `env/params.json`). A slower agent is stopped for that turn and plays
   its `action.value`.

You can also simulate the game directly in Python, e.g. to develop or train your agent:
```python
from env import Game, load_params

game = Game(n=3, params=load_params(overrides={"turns": 20}))   # values from params.json
while not game.done:
    game.step([0.0, 0.1, 0.2])      # one incentive d_i per player
print(game.scores, game.x, game.m)
```

## Testing your agent
Play one game between submissions, listed by the first digit of their folder in `agents/`:
```bash
python run_match.py 3 0 1 2
```
Every agent runs in its own process; your code is never imported into the game itself.
Time-outs and errors of your agent (exceptions, actions that are not a number, crashes) are
printed, and counted separately as timeouts and errors.

Every match gets the next id (`00000`, `00001`, ...) and is saved in `match-logs/`:
* `match-logs/<id>-match-log.jsonl`: one JSON object per line: start datetime and duration in ms, players,
  parameters, then per turn the observation, raw actions, clipped incentives and the state
  `(x, m)` sampled during the turn, and finally the observation after the last turn
  (format details in `match_log.py`). Read it with `match_log.read_match_log(path)`.
* `match-logs/match-summaries/<id>-match-summary.png`: shares and money vs time, clipped
  incentives and running score vs turn.
* `match-logs/match-summaries/<id>-match-summary.csv`: final score, rank, share, money,
  timeouts and errors of every player.

## Tournament
You can run a tournament between all submissions in `agents/` exactly as in the official
tournament:
```bash
python tournament.py example                # all submissions in agents/ (--digits 0 1 2 for a subset)
```
A tournament has three sets of matches: every player alone (single), every pair of players,
and 8 matches with all players, each with a random seating (repeat it with `--seed`, the seed
is stored in `tournament-summary.json`). Players are ranked by the sum of their scores over all
their matches. Everything goes to `example-tournament/`:
* `tournament-summary.json`: tournament info, parameters and the summary of every match
  (set, players, scores, ranks, final shares and money, timeouts, errors, duration)
* `scores.csv`: total score, timeouts and errors of every player over all its matches, highest
  total score first
* `match-logs/`: the match logs of all matches, same layout as for single matches
* `<player>-match-logs/`: copies of the match logs of every match that player played in,
  with their summaries (png, csv) in `match-summaries/`

An existing tournament folder is never overwritten; choose a new name.

In the official tournament every agent runs in its own sandboxed container (no network,
read-only file system except `/tmp`, 1 CPU, 1 GB of memory); see the rules.
