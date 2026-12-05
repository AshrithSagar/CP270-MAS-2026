# Final presentation: detailed explanation

Companion to `Presentation/main.tex`: 18 main slides and 3 appendix slides. One section per slide, with what each graph shows and how it was computed.

---

## Slide 2: two ways to bound rationality

**Noise.**

- **QRE** (McKelvey–Palfrey 1995): payoffs are seen with noise, û_i(a) = u_i(a, σ₋ᵢ) + ε_ia, and the player picks the highest noisy payoff. A QRE is a profile that reproduces itself.
- **Logit QRE**: ε is i.i.d. Gumbel with scale 1/λ, which gives σ_i(a) ∝ exp(λ u_i). λ = 0 is uniform play; λ → ∞ is Nash.

**Depth.**

- **Level-k** (Nagel 1995; Stahl–Wilson 1995): level 0 follows a fixed rule; level k best-responds to "everyone is level k−1".
- **CH** (Camerer–Ho–Chong 2004): Poisson(τ) level shares; level k best-responds to a mix of levels 0..k−1, weighted by the shares.

## Slide 3: two test games

- **Stag hunt** (Skyrms 2004): stag pays 4 if the partner hunts stag, 0 otherwise; hare pays 3. Stag is better iff P(partner hunts stag) > ¾. Nash: all stag, all hare, mix ¾.
- **⅔-beauty contest** (Keynes 1936 for the idea; Nagel 1995 for the experiments): pick 0..100; the winner is closest to ⅔ of the average. Nash is 0. Each step of reasoning multiplies by ⅔.

## Slide 4: logit QRE in the stag hunt

Symmetric logit QRE (everyone plays stag with probability p) solve p = 1/(1 + e^{−λ(4p−3)}). For each λ, a path follower finds every solution.

- **Blue**: starts at p = ½ for λ = 0 and falls towards 0 (hare). It exists for every λ.
- **Red**: appears at the fold λ\* ≈ 3.59, p ≈ 0.925 (black dot). The upper part rises to p ≈ 1 (stable: cooperation). The lower part falls towards ¾ (unstable: the tipping point).
- **Dashed**: the mixed Nash equilibrium ¾.

Below λ\* cooperation is not an equilibrium. Starting from uniform play and raising λ, players stay on the blue branch, so QRE selects hare.

## Slides 5–6: level-k and CH in the beauty contest (τ = 1.5)

Level shares are Poisson(1.5): level 0 is 22%, level 1 is 33%, level 2 is 25%, level 3 is 13%, and so on. Level 0 picks uniformly from 0..100 (average 50).

- **Level-k (slide 5):** level k expects everyone at level k−1, so each level multiplies by ⅔.
  - Choices 33, 22, 15, 10, 7, … → 0. Population average 30.2.
- **CH (slide 6):** level k expects a mix of levels 0..k−1, weighted by their shares.
  - Level 2 expects (0.22·50 + 0.33·33)/(0.22 + 0.33) ≈ 40, so it picks 27.
  - Choices 33, 27, 24, 23, 22: they settle near 22.
  - Population average 33.5. With larger τ the average falls: 29.7 at τ = 2, 23.8 at τ = 3.

**Graphs.** The x-axis is the chosen number (0–100); the y-axis is the share of the population choosing it.

- Each spike is one level, and its height is that level's share.
- Level 0's 22% is spread evenly over 101 numbers (0.0022 each), visible only as a thin floor.
- The dashed line is the population average.

## Slide 7: two questions

1. QRE assumes players know exactly how others play. What if they see only a few? → SLE.
2. When can stag-hunt cooperation survive, across models? → the comparison table.

---

## Slide 8: Sampling logit equilibrium, the setup

(Osawa 2026, arXiv 2603.09539.)

**Population game.** A large population chooses among actions 1..n.

- The state x gives the share of the population on each action.
- Payoffs are F(x); under random matching in a matrix game, F(x) = Ax.

**A revising agent:**

1. samples k others, with counts z ~ Multinomial(k, x);
2. estimates the state as w = z/k and its payoffs as F(w);
3. chooses by logit with noise η: P_i(w) = e^{F_i(w)/η} / Σ_j e^{F_j(w)/η}.

**Sampling logit rule.** L^{k,η}(x) = Σ_z Pr(z | x) P(z/k), the share choosing each action, averaged over all samples.

**SLE.** A state that reproduces itself, x = L^{k,η}(x). The natural dynamic is ẋ = L(x) − x.

**Two kinds of error.**

- Sampling gives a wrong picture of others.
- Logit noise gives a wrong choice.
- Limits: k → ∞ gives logit QRE; η → 0 gives the best reply to the sample.

## Slide 9: how sampling and noise shape the response (the paper's Figure 1)

The game is the coordination game diag(2, 1): action 1 pays 2 against action 1, action 2 pays 1 against action 2, and 0 otherwise. x is the share on action 1; L(x) is the share choosing action 1 after revising. Everything is computed exactly by summing over samples.

- **Left (k = 5, η = 0.05, 0.25, 1).** Action 1 is the better reply to a sample when at least 2 of the 5 play it (2z/5 > 1·(5−z)/5 ⟺ z > 5/3). With little noise (η = 0.05), L follows the step-shaped best reply to the sample: P(z ≥ 2). With more noise it smooths into an S-curve.
- **Right (η = 0.25, k = 1, 3, 10).** As the sample grows, L approaches plain logit (black). k = 1 is exactly a straight line: L(x) = x·P(choose 1 | saw 1) + (1−x)·P(choose 1 | saw 2).

## Slide 10: Proposition 5 and the paper's example

**Proposition 5 (Osawa 2026).** For diag(s, t) with s > t > 0, the SLE is unique for every noise level iff s ≥ (k−1)t. Then everyone ends up on the first action, which is the risk-dominant one.

**Intuition.** One first-action player in a sample of k already makes the first action worth playing, so the population can't settle on the second.

**Paper's example, diag(2, 1).** The condition is 2 ≥ k − 1 ⟺ k ≤ 3.

**Graph.** All SLE (share on action 1) against η, for k = 3 and k = 5.

- k = 3: a single SLE for every η, consistent with the proposition.
- k = 5: three SLE once η < 0.211 (the fold).

For comparison, the fold is at η = 0.293 for k = 20, 0.310 for k = 50, and 0.321 for logit.

## Slide 11: Proposition 5 in the stag hunt

Logit depends only on payoff differences, so adding the same constant to every action's payoff against a given partner action changes nothing.

- [[4, 0], [3, 3]] (rows stag, hare; columns partner stag, partner hare).
- Subtract 3 in the partner-stag column: [[1, 0], [0, 3]].
- List hare first: diag(3, 1), so s = 3 (hare) and t = 1 (stag).

**Prediction.** Unique SLE ⟺ 3 ≥ k − 1 ⟺ k ≤ 4.

- k ≤ 4: one SLE at every precision, heading to all-hare, so no cooperation.
- k ≥ 5: three SLE once precision is high enough.

## Slide 12: SLE in the stag hunt

x = stag share. A revising agent:

1. samples k others, z ~ Binomial(k, x);
2. estimates stag as worth 4z/k, hare as 3;
3. chooses stag with probability P(stag | z) = 1/(1 + e^{−λ(4z/k − 3)}), where λ = 1/η.

L(x) = Σ_z C(k,z) x^z (1−x)^{k−z} P(stag | z), and an SLE is x = L(x).

We compute L exactly, and also simulate 2000 agents revising this way.

## Slide 13: simulation, samples of k ≤ 4 (simulations match Proposition 5)

The slide has two panels, both at precision λ = 10 (η = 0.1).

**Left panel: response curves.**

- **What is plotted.** L(x), the share that would choose stag next if the current stag share is x, for k = 2, 3, 4, plus the diagonal L(x) = x.
- **How it is computed.** Exactly, by summing over z = 0..k as in slide 9. No randomness.
- **How to read it.**
  - Where the curve is below the diagonal, the stag share shrinks: fewer people choose stag than currently play it.
  - Where it is above, the share grows.
  - Equilibria are crossings with the diagonal.
- **What it shows.** For k = 2, 3, 4 the curves lie below the diagonal everywhere except at x ≈ 0, so the only equilibrium is (almost) all hare. Even at x = 0.9, the curves give a stag share well below 0.9.
- **Why.** Stag requires 4z/k > 3, i.e. z/k > ¾.
  - k = 2 needs both sampled players on stag (probability x²).
  - k = 3 needs all three (x³).
  - k = 4 needs all four (x⁴), since 3 of 4 gives a tie.
  - Each of these is below x for x < 1, so the stag share keeps falling.
- **The uniqueness count.** We also counted the equilibria at every precision from 0.5 to 20, for k = 1..8. It was always 1 for k ≤ 4 and 3 for k ≥ 5 (at high precision). This is Proposition 5's prediction. Above λ = 20, floating point rounds logit probabilities to exactly 0 or 1 and creates a fake equilibrium at x = 1, so we stop there.

**Right panel: agents.**

- **Setup.** 2000 agents, 95% of them starting on stag. Each period, each agent revises with probability 10%: it samples k random agents (with replacement), counts the stag hunters, and draws stag or hare from the logit probabilities above.
- **What is plotted.** The stag share over 100 periods for k = 2, 3, 4.
- **What it shows.** All three collapse to hare (final share 0.00), even from 95% stag. The finite population follows the response curves: every period the stag share moves down, as the curve says it should.
- **Conclusion.** Consistent with Proposition 5: with samples of 4 or fewer, cooperation never survives, whatever the precision and however cooperative the start.

## Slide 14: samples of k ≥ 5, where does the population end up?

**Experiment.**

- Precision λ = 10, sample sizes k = 5, 6, 8, 10, 20.
- For each k, agent runs (2000 agents, 300 periods) start from every stag share 0.80, 0.81, …, 0.99.
- A run "ends cooperating" if its average stag share over the last 50 periods is above ½.

**Graph.**

- Green dots: runs that end cooperating. Red crosses: runs that end on hare.
- The black line is the **tipping point** from theory: the middle SLE (the unstable crossing of L(x) with the diagonal).

**Numbers.** Tipping points at λ = 10: 0.939 (k = 5), 0.928 (k = 6), 0.917 (k = 8), 0.887 (k = 10), 0.844 (k = 20).

**Agreement.** Excluding starts within 0.01 of the tipping point (where randomness can push either way), agents land on the side that theory predicts in 90 of 90 runs.

**Reading.** Larger samples need a smaller cooperative majority to start with, but always a large one.

## Slide 15: how the tipping point moves with precision

**What is plotted.** The tipping point (middle SLE) against λ from 3 to 20, for k = 5, 10, 20, 50 and for QRE. The dashed line is the mixed Nash equilibrium, ¾.

**Reading.**

- Each curve begins at the precision where cooperation first becomes possible, then falls as precision grows.
- QRE approaches ¾: 0.765 at λ = 20.
- Small samples stay high: k = 5 is still at 0.878 at λ = 20.
  - Even with no choice noise, a sample-of-5 agent plays stag only if at least 4 of the 5 sampled hunt stag.
  - The tipping point then solves P(Binomial(5, x) ≥ 4) = x, which gives about 0.87.
- **Conclusion.** Precision removes noise in choices, not noise in observations. With few observations, cooperation needs a much larger head start.

## Slide 16: how much precision cooperation needs

**Question.** For a given sample size k, how precise must agents be before a cooperative equilibrium exists at all?

**How it is computed.** For each k and each λ on a grid from 0.2 to 12 (step 0.1):

1. Find all SLE, i.e. all crossings of L(x) with the diagonal.
2. Keep the stable ones: those where the slope of L at the crossing is below 1, so small deviations die out.
3. Plot the most cooperative stable one.

The threshold λ\* is located precisely with a bisection on "number of equilibria ≥ 3".

**Graph.** The y-axis is the stag share of the most cooperative stable equilibrium.

- Each curve sits near 0 (only hare is stable) until its threshold, then jumps to about 1 (a cooperative equilibrium now exists).
- The QRE curve (black) jumps at 3.59.
- k = 50 jumps at 3.77, k = 10 at 4.72 and k = 5 at 7.63.
- k = 4 (dashed) never jumps.

**Reading.**

- The smaller the sample, the more precision cooperation needs, and below k = 5 no precision is enough.
- As k grows the thresholds approach the QRE value, as expected, because with a perfect sample SLE is logit QRE.

**What it means (box on the slide).** Observing only a few others is a second kind of error, different from noisy choice.

- More precision removes choice noise, but it does nothing about small samples. For k ≤ 4 no precision is enough.
- For larger k, cooperation needs both more precision and a larger cooperative head start than QRE suggests (slides 14–15).


## Slide 17: stag hunt, when does cooperation exist?

| model | bounded part | cooperation |
|---|---|---|
| logit QRE | noisy choice | λ > 3.59 |
| SLE, k ≤ 4 | few observations | never |
| SLE, k = 5, 10, 50 | observations | λ > 7.63, 4.72, 3.77 |
| CH | beliefs | never: P(stag) = ½e^{−τ} |

**CH.** Level 0 plays stag with probability ½, so level 1 sees ½ < ¾ and plays hare. Every higher level expects a mix of level 0 and hare players, so it never sees enough stag.

## Slide 18: takeaways

---

## Appendix 1: how sharp is λ\*?

λ\* ≈ 3.59 comes from a numerical solver; this slide pins it down rigorously.

- **Fold equations.** The fold satisfies h = ∂h/∂p = 0 for h(p, λ) = log(p/(1−p)) − λ(4p − 3). This gives λ = 1/(4p(1−p)) and g(p) = log(p/(1−p)) − (4p − 3)/(4p(1−p)) = 0.
- **Uniqueness.** g'(p) = −(4p−3)(2p−1)/(4p²(1−p)²) < 0 on (¾, 1), so there is exactly one root there.
- **Enclosure.**
  - Bisection on g in exact rational arithmetic.
  - log r is bounded by the series 2·atanh((r−1)/(r+1)), with r first scaled by powers of 2 into [⅔, 4/3]; the tail is bounded by a geometric series and the bounds are rounded outward.
  - A step is taken only when the sign of g is proved.
- **Result.** p\* ∈ [0.924667635828, 0.924667635829] and λ\* ∈ [3.588994181565, 3.588994181566].

## Appendix 2: can data tell QRE and CH apart? (explained in detail)

**Question.** If we only see players' choices, can we tell whether the behaviour comes from noise (QRE) or from limited depth (CH)?

**Left: stag hunt.**

- **What is plotted.**
  - Blue: the QRE stag probability on the branch from uniform play, as a function of λ.
  - Red dashed: the CH stag probability ½e^{−τ}, as a function of τ.
- **Reading.**
  - In a 2-action symmetric game the data are a single number, the stag frequency.
  - Both curves start at ½ and fall continuously to 0, so every frequency in (0, ½) is produced exactly by one λ and by one τ.
  - Whatever the data, both models fit them perfectly. **They cannot be told apart.**

**Right: beauty contest.**

- **Setup.**
  - Choices on the grid 0, 5, …, 100.
  - Two data-generating models with the same average (33.5):
    - CH with τ = 1.5, with a little logit noise (precision 0.05) so that every choice has positive probability. Its distribution has peaks at the level choices.
    - Logit QRE with λ chosen to match the same average. Its distribution is one smooth hump.
  - For each sample size n = 10, 20, 40, 80, 160, 320 and each true model, 200 times:
    1. draw n choices from the true model;
    2. fit both models by maximum likelihood;
    3. record which fits better.
- **What is plotted.** The share of the 200 data sets where the true model wins, against n, with one curve per true model.
- **Numbers.** At n = 10 the right model wins 96% (data from CH) and 91% (data from QRE). At n = 20, 99.5% and 97.5%. From n = 40 on, 100%.
- **Reading.**
  - With 101 possible numbers, the *shape* of the distribution separates the models even when their averages are equal.
  - From about 20 choices the right model wins at least 95% of the time.
- **Conclusion.** Whether noise and depth can be told apart depends on the game, not only on the models.

---

## Appendix 3: CH in the beauty contest for other τ

Camerer–Ho–Chong typically use τ = 1.5; here τ = 2 and 3 are shown alongside it.

| τ | level-0 share | CH choices, levels 1–5 | CH average | level-k average |
|---|---|---|---|---|
| 1.5 | 0.22 | 33, 27, 24, 23, 22 | 33.5 | 30.2 |
| 2 | 0.14 | 33, 26, 22, 21, 20 | 29.7 | 25.6 |
| 3 | 0.05 | 33, 25, 21, 18, 17 | 23.8 | 18.5 |

- **Graph.** CH predicted distributions (x-axis 0–100), one colour per τ. Spikes are shifted ±0.6 so they don't overlap.
- **Reading.**
  - Larger τ means fewer level-0 players. Every CH level then expects a lower average and picks lower, so mass moves left.
  - Level-k choices (33, 22, 15, 10, 7) are the same for every τ; only the mix of levels changes.

---

## Where the numbers come from

- **Experiments (`rationality.experiments`, written to `Report/data/`):**
  - `StagHuntCorrespondence` (slide 4)
  - `HierarchyAcrossTau` (slides 5–6)
  - `StagHuntFoldCertificate` (appendix 1)
  - `ModelRecovery` (appendix 2)
- **Replications (`rationality.replications`, written to `Report/data/replications/`):**
  - `SamplingLogitReplication` (slides 9–10: Figure 1 and the diag(2,1) branches)
  - `SamplingStagHuntAgents` (slide 13)
  - `SamplingStagHuntBasins` (slides 14–15)
  - `SamplingStagHunt` (slide 16)
- **Model classes:**
  - `models/enclosure.py`
  - `models/hierarchy.py`
  - `replications/sampling_logit.py` (`SamplingLogitRule`, `SamplingAgents`, `TwoActionFixedPoints`)
