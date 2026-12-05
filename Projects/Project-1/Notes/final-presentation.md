# Final presentation: detailed explanation

Companion to `Presentation/main.tex` (17 slides + 1 appendix). One section per slide, with what each graph shows and how it was computed.

---

## Slide 2: two ways to bound rationality

**Noise.**

- **QRE** (McKelvey–Palfrey 1995): payoffs are seen with noise, û_i(a) = u_i(a, σ₋ᵢ) + ε_ia, and the player picks the highest noisy payoff. A QRE is a profile that reproduces itself.
- **Logit QRE** is the case of i.i.d. Gumbel noise with scale 1/λ, which gives σ_i(a) ∝ exp(λ u_i). λ = 0 is uniform play; λ → ∞ is Nash.

**Depth.**

- **Level-k** (Nagel 1995; Stahl–Wilson 1995): level 0 follows a fixed rule; level k best-responds to "everyone is level k−1".
- **CH** (Camerer–Ho–Chong 2004): Poisson(τ) level shares; level k best-responds to a mix of levels 0..k−1, weighted by the shares.

## Slide 3: two test games

- **Stag hunt** (Skyrms 2004): stag pays 4 if the partner plays stag, 0 otherwise; hare pays 3. Stag is better iff P(partner plays stag) > ¾. Nash: all stag, all hare, mix ¾.
- **⅔-beauty contest** (Nagel 1995): pick 0..100; the winner is closest to ⅔ of the average. Nash is 0. Each step of reasoning multiplies by ⅔.

Population view (used for SLE): a large population is matched at random, x = share playing stag, u(stag) = 4x, u(hare) = 3.

## Slide 4: logit QRE in the stag hunt

**What is computed.** The symmetric logit QRE solves

    p = 1 / (1 + exp(−λ (4p − 3))),   p = P(stag)

For each λ we find every solution p. Equivalently, h(p, λ) = log(p/(1−p)) − λ(4p − 3) = 0. The solutions are traced as curves in λ with a path follower, which can go around turning points.

**Reading the graph.** The x-axis is precision λ; the y-axis is P(stag) in equilibrium.

- **Blue, "branch from uniform play".** At λ = 0 everyone mixes 50:50 (p = ½). As λ grows, p falls smoothly towards 0 (all hare). This curve exists for every λ. If players start noisy and become more precise, this is the equilibrium they follow.
- **Red, "cooperative branch".** This curve does not exist for small λ. It appears at the **fold** (black dot), λ\* = 3.589, p = 0.925. From there it splits in two:
  - an **upper part** rising to p ≈ 1 (stable: the cooperative equilibrium);
  - a **lower part** falling towards ¾ (unstable: the tipping point between the two basins).
  At λ = 8 the lower part is at 0.79 and the upper part at 0.9996.
- **Dashed line at ¾.** The mixed Nash equilibrium, which the lower red part approaches as λ → ∞.

**Meaning.**

1. Below λ\* = 3.59 there is **only one** equilibrium, and it is mostly hare: noisy players cannot sustain cooperation.
2. Above λ\* there are three equilibria (hare-ish, unstable middle, cooperative).
3. Starting from uniform play and raising λ, players stay on the blue branch. So QRE **selects hare**.

λ\* is the benchmark for the rest of the talk: *how much precision does cooperation need?*

---

## Slide 5: how sharp is λ\*? (rigorous enclosure)

**Context.** The preliminary talk gave λ\* ≈ 3.59 only as a number from a solver, and listed a rigorous enclosure as an open point. This slide closes it.

**Fold equations.** Symmetric QRE solve h(p, λ) = log(p/(1−p)) − λ(4p − 3) = 0. The cooperative branch is born where h = ∂h/∂p = 0. From ∂h/∂p = 1/(p(1−p)) − 4λ = 0 we get λ = 1/(4p(1−p)). Substituting into h:

    g(p) = log(p/(1−p)) − (4p − 3)/(4p(1−p)) = 0.

**Uniqueness.** Direct differentiation gives g'(p) = −(4p−3)(2p−1)/(4p²(1−p)²). This is negative on (¾, 1), so g has at most one root there. On (½, ¾], g is increasing from g(½) = 1 > 0, so there is no root.

**Enclosure.**

- Bisection on g over [49/64, 63/64].
- All arithmetic is exact rational (`Fraction`).
- log r is bounded by the series 2·atanh((r−1)/(r+1)), after scaling r by powers of 2 into [⅔, 4/3]. The tail is bounded by a geometric series and the bounds are rounded outward on a 2⁻⁹⁶ grid.
- A step is accepted only when the sign of g is proved, i.e. the whole interval for g lies on one side of 0.
- λ = 1/(4p(1−p)) is increasing for p > ½, so enclosing p\* encloses λ\*.

**Result (proved).** p\* ∈ [0.924667635828, 0.924667635829] and λ\* ∈ [3.588994181565, 3.588994181566]. This matches the path follower's 3.5890.

Code: `models/enclosure.py` (`RationalLogarithm`, `StagHuntFoldEnclosure`, `FoldCertificate`); experiment `StagHuntFoldCertificate`.

---

## Slide 6: CH in the beauty contest (τ = 1.5)

**What is computed.** Levels k = 0, 1, 2, … have Poisson(τ) shares f(k) = e^{−τ} τ^k / k!, here with τ = 1.5. The shares are f(0) = 0.22, f(1) = 0.33, f(2) = 0.25, f(3) = 0.13, f(4) = 0.05, …

- **Level 0** picks uniformly from 0..100, so its average is 50.
- **Level k** believes opponents are levels 0..k−1, in proportion to f, and picks the number closest to ⅔ × (the average it expects).
  - Level 1: expects 50 → 33.
  - Level 2: expects (0.22·50 + 0.33·33)/(0.22 + 0.33) ≈ 40 → 27.
  - Level 3 → 24, level 4 → 23, … converging near 22.
  - For comparison, level-k (everyone is exactly one level below) gives 33, 22, 15, 10, … → 0.

**Reading the graph.** The x-axis is the chosen number; the y-axis is the share of the population choosing it.

- **Spikes**: one per level, with height equal to that level's share. 33 (0.34), 27 (0.25), 24 (0.13), 23 (0.05), 22 (0.02).
- **Flat floor**: level 0 spreads its 22% evenly over 101 numbers (0.0022 each). It is too low to see except as a thin base.
- **Dashed line**: the population average, 33.5. This is close to typical lab averages for the ⅔ game and far from Nash (0).

**Stag hunt under CH (text on the slide).** Level 0 plays stag with probability ½. Level 1 sees ½ < ¾ and plays hare. Every higher level expects a mix of level 0 and hare players, so it never sees stag above ½ and plays hare. Hence P(stag) = ½·f(0) = ½e^{−τ}: **no cooperation**.

---

## Slide 7: CH for other τ

The paper's typical value is τ = 1.5. We also ran τ = 2 and τ = 3.

| τ | level-0 share | CH choices, levels 1–5 | CH average | level-k average |
|---|---|---|---|---|
| 1.5 | 0.22 | 33, 27, 24, 23, 22 | 33.5 | 30.2 |
| 2 | 0.14 | 33, 26, 22, 21, 20 | 29.7 | 25.6 |
| 3 | 0.05 | 33, 25, 21, 18, 17 | 23.8 | 18.5 |

- Larger τ means fewer level-0 players. Each CH level therefore expects a lower average and picks lower.
- Level-k choices are always 33, 22, 15, 10, 7, whatever τ is. τ only changes how many players sit at each level.
- **Graph:** CH predicted distributions for the three τ, as spikes slightly offset so they don't overlap. Mass moves to lower numbers as τ grows.

Experiment: `HierarchyAcrossTau` (tables `tau_levels`, `tau_dist`, `tau_wins`).

---

## Slide 8: two questions

- QRE assumes exact knowledge of the population state; only choices are noisy.
- CH is a large-population prediction; a session has ~20 players.

This motivates the two parts of the talk.

---

## Slide 9: Sampling logit equilibrium (Osawa 2026)

Paper: M. Osawa, *Sampling logit equilibrium and endogenous payoff distortion*, arXiv 2603.09539 (2026).

**Model.** Each agent:

(Logit step written out: P(stag | z) = e^{λ·4z/k} / (e^{λ·4z/k} + e^{3λ}) = 1/(1 + e^{−λ(4z/k − 3)}).)


1. samples k random members of the population and counts the stag hunters z. With an infinite population, z ~ Binomial(k, x);
2. treats z/k as the state, so stag is worth 4z/k and hare 3;
3. chooses by logit with precision λ.

The population response averages over samples:

    L(x) = Σ_{z=0..k} C(k,z) x^z (1−x)^{k−z} · logit_λ(4z/k vs 3)

An **SLE** is x with L(x) = x.

- k → ∞ (perfect sample): logit QRE.
- λ → ∞ (no choice noise): best reply to the sample (Osborne–Rubinstein sampling equilibrium).

**Response-curve graphs (slides 11–12).** L(x) for k = 2, 3, 4 (slide 11) and k = 4, 5, 10 (slide 12) at λ = 10, with the diagonal L(x) = x.

- Equilibria are where a curve crosses the diagonal.
- Below the diagonal, the stag share falls next period; above it, the share rises.
- **k = 3, 4**: the curve stays below the diagonal everywhere except at x ≈ 0. Only one equilibrium (all hare).
- **k = 5, 10**: the curve rises steeply near x = 1 and crosses the diagonal twice more. That gives an unstable middle crossing (the tipping point) and a stable crossing near 1 (cooperation).

Computation: L(x) is evaluated exactly by summing over z, with no Monte Carlo. Fixed points come from sign changes of L(x) − x on a fine grid, refined by bisection.

---

## Slide 10: when is the equilibrium unique? (Proposition 5)

**Statement (Osawa 2026, Prop. 5).** Coordination game diag(s, t), s > t > 0. The SLE is unique for every precision **iff s ≥ (k−1)t**; it then tends to all-action-1 as noise vanishes. Otherwise there are exactly three SLE for small noise.

**Intuition.** The smallest non-zero sample share is 1/k. If seeing one action-1 player in a sample of k already makes action 1 at least as good, the population can never settle on action 2.

**Applied to the stag hunt.** Adding a constant to a column (the payoff when the partner plays a given action) does not change behaviour. Subtract 3 from the "partner plays stag" column:

- partner plays stag: stag pays 1, hare pays 0;
- partner plays hare: stag pays 0, hare pays 3.

That is diag(hare = 3, stag = 1), so s = 3 (hare), t = 1 (stag). The condition is 3 ≥ k − 1 ⟺ **k ≤ 4**.

Check at k = 4: with one hare in the sample, stag is worth 4·¾ = 3 = hare. Stag is never strictly better, so hare takes over.

**Our check (table on the slide).** For k = 1..8 we counted the SLE at each precision λ ∈ [0.5, 20] and took the maximum.

- k = 1–4: always 1. k = 5–8: 3 at high precision. This agrees with the theorem for every k.
- Why stop at λ = 20: beyond that, logit probabilities round to exactly 0 or 1 in floating point. That creates a fake fixed point at x = 1, which is never an SLE (every SLE is strictly interior).

---

## Slides 11–12: simulations, k ≤ 4 and larger samples

Slide 11 shows k = 2, 3, 4 (response curves and agents from 95% stag: all collapse to hare, final shares 0.00). Slide 12 shows k = 4, 5, 10 (response curves and agents).

**High-level reading.** Larger samples make cooperation possible, but only from a start already close to it. For k = 5 at λ = 10 the tipping point is 0.939.

**Simulation.** 2000 agents, λ = 10. Each period every agent revises with probability 10%. A reviser samples k agents from the current population (with replacement), counts the stag hunters, and draws an action from the logit probabilities. The initial actions are drawn from the start share (seed fixed).

**Graph.** Share hunting stag over 150 periods.

| run | start | final share (mean of last 50 periods) |
|---|---|---|
| k = 4 | 95% stag | 0.00 |
| k = 5 | 95% stag | 1.00 |
| k = 5 | 90% stag | 0.00 |
| k = 10 | 95% stag | 1.00 |

**Meaning.**

- k = 4: even a nearly fully cooperative population collapses, as Proposition 5 predicts.
- k = 5: whether cooperation survives depends on the start. The unstable SLE is at 0.939, so a 95% start goes up and a 90% start goes down.
- The finite agent population follows the mean-field equilibrium picture.

---

## Slide 13: how much precision cooperation needs

**What is computed.** For each k and λ we take the most cooperative **stable** SLE (slope of L below 1 at the fixed point). The threshold λ\* is where a cooperative SLE first exists.

| k | λ\* |
|---|---|
| ≤ 4 | none (Prop. 5) |
| 5 | 7.63 |
| 10 | 4.72 |
| 50 | 3.77 |
| ∞ (logit QRE) | 3.59 |

**Graph.** Each curve jumps from ≈0 to ≈1 at its threshold. The k = 4 line stays at 0.

**Reading.** We report these as results only. Smaller samples need more precision, and the thresholds approach the QRE value as k grows.

---

## Slide 14: CH in a group of 20

**Simulation.** 2000 sessions of 20 players. Each player draws a level from Poisson(1.5), truncated at level 8.

- Level 0 picks uniformly from 0..100.
- Level k ≥ 1 plays its CH choice (33, 27, 24, 23, …).
- Target = ⅔ × the actual session average; the closest player wins, and ties split the prize.

**Left graph.** Pooled choices from all sessions (bars) against the large-population CH prediction (circles). They match: 33 (0.341 vs 0.337), 27 (0.254 vs 0.253), 24 (0.126 vs 0.128), …

**Right graph.** Average guess per session against τ (line), with the 5%–95% range across sessions (dashed).

| τ | average | middle 90% of sessions |
|---|---|---|
| 0.5 | 43.1 | 34.5–52.2 |
| 1.0 | 37.8 | 31.1–45.5 |
| 1.5 | 33.4 | 28.0–40.0 |
| 2.0 | 29.7 | 25.3–35.4 |
| 3.0 | 23.8 | 20.8–28.3 |

**Meaning.** The CH prediction is right on average (33.4 vs 33.5 at τ = 1.5), but a single session of 20 varies by about ±6. So one lab session pins down τ only roughly: the band for τ = 1.5 overlaps the averages for τ = 1 and τ = 2.

---

## Slide 15: who wins, CH vs level-k

**What is computed.** The same sessions, run once with CH players and once with level-k players. For each level we compute the chance that a player of that level wins: total prize share won by the level, divided by the average number of players of that level.

| level | CH | level-k |
|---|---|---|
| 1 | 0.001 | 0.001 |
| 2 | 0.02 | **0.12** |
| 3 | 0.12 | 0.09 |
| 4 | 0.29 | 0.001 |
| 5 | **0.47** | 0 |

**Meaning.**

- **CH**: deeper reasoning always pays. CH levels expect a realistic mix of lower levels, so their guesses converge near the actual target (≈22 = ⅔ × 33.4).
- **Level-k**: level 2 (guess 22) is best. Level 4 guesses 10, far below the target, because it assumes everyone is level 3. Thinking further overshoots.
- **Level 1** (33) almost never wins: it ignores that others also reason.

So level-k's belief ("everyone is exactly one step behind me") makes extra reasoning harmful, while CH's belief does not.

**Across τ.**

| | τ = 1.5 | τ = 2 | τ = 3 |
|---|---|---|---|
| best level, CH | deepest present | deepest present | deepest present |
| best level, level-k | 2 | 3 | 4 |

Under level-k, the best level is about one step above the average player (τ). Under CH, deeper is always better.

---

## Slide 16: stag hunt, when does cooperation exist?

| model | what is bounded | cooperation |
|---|---|---|
| logit QRE | choice noise | needs λ > 3.59 |
| SLE, k ≤ 4 | small sample | never (Prop. 5) |
| SLE, k = 5, 10, 50 | sample | needs λ > 7.63, 4.72, 3.77 |
| CH (uniform level 0) | beliefs | never: P(stag) = ½e^{−τ} |

---

## Slide 17: takeaways

## Appendix: can data tell QRE and CH apart?

**Context.** From the preliminary talk: are noise (QRE) and depth (CH) distinguishable from observed choices?

- **Stag hunt: no.** The data are a single stag frequency. QRE produces every frequency in (0, ½) for some λ, and CH (½e^{−τ}) for some τ, so both fit any data exactly.
- **Beauty contest: yes.** CH predicts spikes, QRE a smooth hump. We simulate n choices from one model, fit both by maximum likelihood, and count how often the true model fits better. From about 20 choices the right model wins 95% of the time.

---

## Where the numbers come from

- **QRE, CH baselines, the λ\* enclosure and CH sessions:** `rationality.experiments` (experiments `StagHuntCorrespondence`, `StagHuntFoldCertificate`, `BeautyContestPredictions`, `BeautyContestSessions`, `HierarchyAcrossTau`), written to `Report/data/`.
- **SLE:** `rationality.replications` (experiments `SamplingLogitReplication`, `SamplingStagHunt`, `SamplingStagHuntAgents`), written to `Report/data/replications/`.
- **Model classes:**
  - `models/enclosure.py`: `StagHuntFoldEnclosure`, `RationalLogarithm`, `FoldCertificate`.
  - `models/population.py`: `BeautyContestSession`, `SessionSimulator`, `SessionStatistics`.
  - `replications/sampling_logit.py`: `SamplingLogitRule`, `SamplingAgents`, `TwoActionFixedPoints`.
