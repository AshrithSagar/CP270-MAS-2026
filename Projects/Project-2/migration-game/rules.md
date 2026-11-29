# Migration game

A small coding competition for the course *Multi Agent Systems, Control and Learning*:
the Migration game, an incentivized population game.
Students write agents (scripted code or ONNX neural networks) that compete for the
mass of a population whose members revise their strategies with the **Smith dynamic**.

---

## The game

### Population and strategies
* One population of mass 1, `n` players (1 to 8), strategies `0, 1, …, n`.
* Player `i` (`i = 1..n`) **owns strategy `i`**; strategy `0` is an outside option.
* The population state `x = (x_0, x_1, …, x_n)` lies on the simplex: `x_j >= 0`, `Σ x_j = 1`.
  `x_i` is player `i`'s **share**.

### Payoffs
```
F_0(x)    = 0
F_i(x, d) = a x_i^2 + b x_i + c + d_i          (i = 1..n)
Fbar_i(x) = a x_i^2 + b x_i + c                 (base payoff, without incentive)
```
`d_i >= 0` is the **incentive** player `i` pays to every member of the population who
plays strategy `i`. With `a < 0` a strategy gets less attractive as it gets crowded.

### Turns and continuous-time dynamics
The game is played in `N` turns. Turn `k = 0..N-1` covers the time interval
`t ∈ [kh, (k+1)h)`; write `x(k) = x(kh)`, `m(k) = m(kh)`. The game starts in the
initial state `x(0)`, `m(0)` and ends in the final state `x(N)`, `m(N)`.

1. At the start of turn `k` every player observes `x(k)`, `m(k)` (everything, for
   all players) and simultaneously chooses `d_i(k)`.
2. `d(k)` is held constant over the turn while the population and the money evolve:
   ```
   dx/dt   = V_F(x)                                   Smith dynamic
   V_j     = Σ_l x_l [F_j - F_l]_+  -  x_j Σ_l [F_l - F_j]_+
   dm_i/dt = r x_i Fbar_i(x)  -  (x_i + e) d_i    money
   ```
   Revenue `r x_i Fbar_i(x)` comes from the player's share. Incentives cost
   `(x_i + e) d_i` per unit time: proportional to the share that receives them,
   plus a fixed part `e` that is paid even when `x_i = 0`.
3. The ODEs are integrated over `[kh, (k+1)h)` with `scipy.integrate.solve_ivp`
   (adaptive step size; method and tolerances `odeMethod`, `rtol`, `atol`). At the end
   of the turn round-off is removed from the population state (`x >= 0`, `Σx = 1`).

### Budget
A player can only promise what it can pay for at the current share:
```
0 <= h (x_i(k) + e) d_i(k) <= m_i(k)      and      d_i(k) <= maxIncentive
```
The largest admissible incentive is given to agents as `observation.budgets[i]`.

### Score
```
score_i = Σ_{k=1..N-1} [ w1 x_i(k) + w2 m_i(k) ]  +  w3 x_i(N)  +  w4 m_i(N)
```
The score is updated at the **end** of every turn, after the integration, with the new
state: at the end of turn `k = 0..N-2` it adds `w1 x_i(k+1) + w2 m_i(k+1)`; at the end of
the last turn `k = N-1` it adds only `w3 x_i(N) + w4 m_i(N)`. The initial state `k = 0`
does not count. The higher the better.

### Edge cases
```
d_i < 0 or above the budget
    clipped to [0, budgets[i]] (not an error); +inf → budget

action is not a number (None, NaN, string, list, …)
    error: d_i = 0 this turn

agent raises an exception
    error: d_i = 0 this turn; the agent stays in the game

agent needs more than actTimeout seconds
    timeout: the current value of action.value is played (0 unless the agent
    set it in this turn; d_i = 0 if it is not a number). The
    agent is then stopped (its process is killed) and started again for the next
    turn, so anything it kept in memory is lost

agent crashes (its process dies) or fails to load within importTimeout
    error: d_i = 0 in every remaining turn (one error per turn); a crashed
    process is not restarted

e = 0 and x_i = 0
    the budget denominator is 0; the cap is maxIncentive; nothing is spent while
    x_i stays 0

Fbar_i < 0 (crowded strategy, if c is small)
    revenue is negative: money decreases even without incentives

seat order
    the rules are symmetric in the players; in a tournament the seating of the
    all-player matches is shuffled randomly
```

### Parameters
The values are in [env/params.json](env/params.json) (placeholders, to be tuned for balance),
grouped as below. The groups only organise the file; every name is unique.

**payoffs**
- `a`: quadratic payoff coefficient in `F_i = a x_i^2 + b x_i + c + d_i` (negative = congestion)
- `b`: linear payoff coefficient
- `c`: constant payoff

**money**
- `e`: fixed part of the incentive cost `(x_i + e) d_i`, paid even when `x_i = 0`
- `r`: revenue rate in `dm_i/dt = r x_i Fbar_i(x) - (x_i + e) d_i`
- `initialMoney`: initial money `m_i(0)` of every player
- `maxIncentive`: absolute cap on `d_i` (on top of the budget rule)

**time**
- `h`: length of one turn in continuous time
- `turns`: number of turns `N`

**score**
- `w1`: weight of the share `x_i(k)`, `k = 1..N-1` (end of turns `0..N-2`)
- `w2`: weight of the money `m_i(k)`, `k = 1..N-1` (end of turns `0..N-2`)
- `w3`: weight of the terminal share `x_i(N)`
- `w4`: weight of the terminal money `m_i(N)`

**initialPopulation**
- `initialShare0`: initial share `x_0(0)` of the outside option, between 0 and 1. The remaining mass
  `1 - x_0(0)` is split equally among the players: `x_i(0) = (1 - x_0(0)) / n`

**numerics**
- `odeMethod`: integration method of `scipy.integrate.solve_ivp` (e.g. `"RK45"`, `"DOP853"`, `"LSODA"`)
- `rtol`, `atol`: relative and absolute error tolerances of the integration

**agents**
- `actTimeout`: time limit in seconds for an agent's answer in one turn; a slower agent is stopped
  for that turn and plays the value of its `action.value` (0 at the start of every turn)
- `actTimeoutGrace`: extra seconds the runner waits for the report of an agent that exceeded
  `actTimeout`; if no report arrives by then, the agent plays `d_i = 0`
- `importTimeout`: time limit in seconds for importing a submission's `main.py`

**logging**
- `logSamplesPerTurn`: the state `(x, m)` is logged at `logSamplesPerTurn + 1` equally spaced times in every turn

---

## Writing an agent

A submission is a folder `agents/<digit><name>/` (in the root of the repository), e.g.
`agents/3_my_team/`: the name starts with a digit `0`-`9` that is unique among the submissions.
The folder contains `main.py` defining

```python
def agent(observation, configuration, action):
    i = observation.agentIndex          # 0-based; you own strategy i + 1
    x_i = observation.x[i + 1]          # your share
    m_i = observation.m[i]              # your money
    action.value = 0.3 * observation.budgets[i]   # incentive d_i for this turn
    return action.value
```

The function is called once per turn and returns one number, the incentive for that turn.
It also stores that number in `action.value` (see "The `action` argument" below).

`observation` (attribute or key access):

```
agentIndex       your index i (0-based)
turn             current turn k (0-based: 0..N-1)
x                population state, length n+1 (x[0] = outside option)
m                money of all players, length n
budgets          largest admissible incentive of every player this turn
lastIncentives   incentives applied in the previous turn (after clipping)
scores           scores so far
timeouts         number of turns in which each player exceeded the time limit so far
errors           number of turns in which each player had an error so far
```

**The `action` argument.** `agent()` may take a third argument, `action`. It is a new object
every turn, with `action.value = 0`. Store your current choice in `action.value`, as often as you
like while `agent()` is computing. If `agent()` returns within the time limit, its return value
is played. If it does not, the current `action.value` is played instead (and the agent is
stopped for that turn). For example:

```python
def agent(observation, configuration, action):
    i = observation.agentIndex
    action.value = 0.1 * observation.budgets[i]     # quick, safe guess
    for d in candidate_incentives(observation, configuration):
        if better(d, action.value, observation, configuration):
            action.value = d                        # improve while there is time
    return action.value
```

The third argument is optional: an agent defined as `agent(observation, configuration)` plays
`0` if it is too slow. Errors (exceptions, crashes) play `d_i = 0` even if `action.value` is set.

`configuration` contains every parameter from [env/params.json](env/params.json) (`a`, `b`, …, `turns`, …),
with the same attribute or key access.

Rules for submissions:
* Python standard library + `numpy` + `onnxruntime` only (see `requirements.txt`).
* Neural networks must be exported to **ONNX**; load them **once at import time** by a
  path relative to the submission folder (the wrapper `chdir`s into it).
* In the official tournament every agent runs in its own sandboxed container: no network,
  read-only file system (except `/tmp`), 1 CPU, 1 GB RAM. The submission folder is mounted
  read-only. (When you run matches on your own machine, agents run as normal processes.)
* Time limits: `actTimeout` seconds per turn (see `env/params.json`) and `importTimeout`
  seconds to import `main.py`. All agents get the observation at the same time, and each
  has its own time limit.
* Printing is fine (it goes to a log), but it does not reach the game.

---

