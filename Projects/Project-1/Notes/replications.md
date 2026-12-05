# Replications of recent papers (December 2026)

Code: `Codes/src/rationality/replications/`, one module per paper. Experiments: `experiments.py`; run `python -m rationality.replications` (writes `Report/data/replications/`). Tests: `Codes/tests/test_replications.py`.

Every number below comes from `Report/data/replications/facts.tex`. "Paper" values are the authors' reported numbers.

| Module                    | Paper                                                                                         | Triple ingredient                      |
| ------------------------- | --------------------------------------------------------------------------------------------- | -------------------------------------- |
| `optimistic_beliefs`      | Gui & Taşkesen (2026), _Statistical Equilibrium of Optimistic Beliefs_, arXiv 2502.09569 v3   | C (regulariser from shock marginals)   |
| `limit_qre`               | Compte (2025), _Endogenous Barriers to Learning_, arXiv 2306.16904 v2                         | C, with precision fixed by stability   |
| `satisficing_equilibrium` | Pradelski & Tarbush (2026), _Satisficing Equilibrium_, arXiv 2409.00832 v4                    | Π (top-k actions)                      |
| `sampling_logit`          | Osawa (2026), _Sampling Logit Equilibrium and Endogenous Payoff Distortion_, arXiv 2603.09539 | B (sampling) + C (logit)               |
| `robust_inattention`      | Hansen, Miao & Xing (2025), _Robust Inattentive Discrete Choice_, PNAS 122(6)                 | C (information) + B (worst-case prior) |
| `correlated_qre`          | Zhao, Jain & Subramanian (2026), _Correlated Quantal Response Equilibrium_, arXiv 2610.29020  | C on joint play                        |

---

## 1. SE-OB (Gui & Taşkesen)

**Implemented**

- Responses for three shock families as `ResponseRule`s:
  - exponential → weighted softmax;
  - uniform → sparsemax;
  - Pareto(q) → solved from its KKT conditions by bisection.
- A 2×2 equilibrium solver (all roots of R₁(R₂(p)) − p).
- A branch follower in the shock scale γ.
- The symmetric-game correspondence.

**Replicated**

| Item                                                  | Paper                                                  | Ours                                                         |
| ----------------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------ |
| Train vs K buses, logit, K = 1000                     | → 0                                                    | 0.0011                                                       |
| Train vs K buses, uniform, K = 1000                   | → (u_T − u_B)/γ = 0.1; closed form (1 + K·0.1)/(K + 1) | 0.1009; matches the closed form to 1.5e-14                   |
| Train vs K buses, Pareto q = 1.5 (our choice of q)    | "intermediate"                                         | 0.0042                                                       |
| Game 1 Nash equilibrium                               | (16/31, **1/4**)                                       | (0.5161, **0.3333**)                                         |
| Game 2 Nash equilibria                                | (1,0), (0,1), (15/17, 15/23)                           | all three found                                              |
| Game 2: uniform path reaches the boundary at finite γ | yes (qualitative)                                      | first at γ = 0.778; all three families select (0,1) as γ → 0 |
| Game 1: logit path stays interior                     | yes                                                    | yes; uniform also stays interior on this game                |

**Discrepancy found.** The printed matrices of Game 1 give q* = 1/3, not the stated 1/4; p* = 16/31 does match. The stated value would need U₁(B,B) = 1/3 instead of 1/2. There is a test for this.

**Extension: the stag hunt (A = [[4,0],[3,3]]), precision λ = 1/γ**

| Family              | Fold (cooperation becomes an equilibrium) | Notes                                                       |
| ------------------- | ----------------------------------------- | ----------------------------------------------------------- |
| logit               | λ\* = 3.589                               | same as the report's QRE fold                               |
| Pareto q = 1.5      | λ\* = 2.764                               |                                                             |
| uniform (sparsemax) | λ* = 1.001; closed form λ* = 1            | for 1/3 ≤ λ < 1 the only equilibrium is p(stag) = 0 exactly |

So in the stag hunt, uniform shocks make stag drop out of play entirely at λ = 1/3, which is the rational-inattention "consideration set" effect, but produced by a cost and not by information. Heavier-tailed shocks (logit) need more precision before cooperation is available.

## 2. Limit QRE (Compte)

**Implemented**

- The symmetric logit map φ_β(p) = softmax(βAp) with its exact Jacobian.
- Newton continuation of the branch from β = 0.
- A stability test (spectral radius < 1, equivalent for the two-player simultaneous map on the symmetric branch) and bisection for β\*.

**Replicated**

| Game                                    | Paper β\*      | Ours β\* | Paper mode | Our mode              | Other                                  |
| --------------------------------------- | -------------- | -------- | ---------- | --------------------- | -------------------------------------- |
| Centipede, linear pie, a = 0.7, T = 100 | 0.30           | 0.307    | 42         | 42                    | mean exit 51.7                         |
| Traveler's dilemma 80..200, Δ = 10      | 0.31           | 0.318    | 160        | 165 (166 at β = 0.31) |                                        |
| Traveler's dilemma, Δ = 25              | 0.12           | 0.127    | —          | 112                   |                                        |
| Traveler's dilemma, Δ = 80              | 0.04           | 0.041    | —          | 80                    | paper: optimal claim 80 for Δ > 40     |
| 11–20 game                              | (not reported) | 0.400    | 18         | 18                    | mass on 17–19: paper ≈ 0.70, ours 0.66 |

The β\* values agree to within one step of Compte's grid. The traveler's-dilemma mode (165 vs 160) does not match. Possible causes: an unstated detail of his payoff specification or step size, or his iteration-based rather than eigenvalue-based stopping rule. The paper gives no code.

**Extension: stag hunt.** The branch that starts at uniform play (heading to hare) stays stable up to β = 20; the spectral radius peaks at 0.412. **No barrier.** The QRE fold at λ\* = 3.59 lies on the other branch, so a learner that raises its precision from zero never reaches cooperation.

## 3. Satisficing equilibrium (Pradelski & Tarbush)

**Implemented**

- n-player normal-form games, rank tables, k-SE masks, precision (Definition 1).
- Random games: i.i.d. normal payoffs, which give uniform orderings.
- The top-k response dynamic.
- The paper's four example games.

**Replicated exactly (all tested)**

- 11–20 game: (2,2)-SE = {(20,20), (19,20), (20,19)}; no pure Nash equilibrium.
- Traveler's dilemma (2..11, ±2): pure Nash equilibrium (2,2); (2,2)-SE = all 10 symmetric profiles plus (2,3), (3,2), (2,4), (4,2).
- Double or Dozen: (2,2)-SE = {(10,10)}.
- Halving: (2,2) = {(10,10)}; (3,3) adds (10,9), (9,10), (9,9); (4,4) adds (10,8), (8,10), (9,8), (8,9), (8,8).

**Random games**

| Quantity                                                    | Theory                                   | Ours             |
| ----------------------------------------------------------- | ---------------------------------------- | ---------------- |
| P(pure Nash exists), m = 2, n = 10                          | → 1 − 1/e = 0.632                        | 0.650            |
| P(agent 1 2-satisficed, others best respond), m = 2, n = 10 | → 1 − e⁻² = 0.865                        | 0.879            |
| Same, some agent                                            | → 1                                      | 1.000            |
| (2,…,2)-SE exists, m = 3, n = 2..7                          | → 1                                      | 1.000 at every n |
| Precision of (2,…,2), m = 3, n = 7                          | 1 − (2/3)⁷ = 0.941 (expected count Π kᵢ) | 0.942            |

**Finding about the dynamic**

| Window rule                                                    | Convergence to a (2,…,2)-SE, m = 3     |
| -------------------------------------------------------------- | -------------------------------------- |
| Literal wording: agent last active at t′ looks at a(t′)…a(t−1) | 0.785 (n = 2) falling to 0.135 (n = 7) |
| Window also includes a(t′−1)                                   | 1.000 for every n                      |

Under the literal wording, agents who move in the same period never respond to each other's moves. Play can then freeze at a profile that is not a satisficing equilibrium, and this gets more likely as n grows. That is the opposite of Theorem 4, so the theorem must rely on the inclusive reading.

## 4. Sampling logit equilibrium (Osawa)

**Implemented**

- The exact rule L^{k,η} (multinomial enumeration in log space).
- The sampling best response BR^k.
- The delta approximation L̃ with variance and curvature premia (Theorem 1).
- Fixed points of all three rules.

**Replicated (coordination game A = diag(2,1))**

| Item                                                     | Paper     | Ours                                                                                                                |
| -------------------------------------------------------- | --------- | ------------------------------------------------------------------------------------------------------------------- |
| Prop. 5: unique SLE for all η iff s ≥ (k−1)t, i.e. k ≤ 3 | yes       | holds on the η grid for k = 1, 2, 3; k = 5, 20, 50 give three SLE at small η                                        |
| Saddle-node "near η ≈ 0.321" (footnote 16)               | 0.321     | 0.321 is the **logit** fold; SLE folds are 0.211 (k = 5), 0.293 (k = 20), 0.310 (k = 50) and approach it as k grows |
| Theorem 1 approximation error O(k⁻²) at η = 0.5          | O(k⁻²η⁻⁴) | fitted slope −1.90; plain logit error slope −0.95 (O(k⁻¹))                                                          |
| Large k → logit; small η → sampling best response        | yes       | tested                                                                                                              |

## 5. Robust rational inattention (Hansen, Miao & Xing)

**Implemented**

- Their generalised Arimoto–Blahut algorithm: damped q, p and π updates, with the step halved if it oscillates.
- The λ = ∞ (no information) max–min choice, by projected gradient ascent.
- Their Section 5 "correlated options" problem with CRRA-type curvature.

**Replicated**

| Item                                                                                                 | Paper    | Ours                                                                                  |
| ---------------------------------------------------------------------------------------------------- | -------- | ------------------------------------------------------------------------------------- |
| λ = ∞, r = 7: option 3 enters for θ below                                                            | "θ ≤ 25" | 23.82, equal to the closed form 14/log 1.8                                            |
| λ = ∞, r = 7: option 2 never chosen                                                                  | yes      | max share 0.000                                                                       |
| λ = ∞, r = 7.5: randomisation at smaller θ                                                           | yes      | threshold 21.64 (closed form)                                                         |
| λ = 10: option 2 more attractive at lower θ; prior tilts to state 1; MI stable                       | yes      | q₂ from 0.170 (θ = ∞) to 0.741 (θ = 0.2); π\*(x₁) = 0.747; MI between 0.058 and 0.107 |
| λ = 10, θ = ∞, curvature: option 2 leaves and option 3 enters near γ = 0.2; option 3 alone above 0.5 | yes      | 0.18 and 0.18; 0.50                                                                   |

**Extension (our safe-option problem, prior (0.7, 0.3)).** Standard RI never uses the safe option. With θ = 2, 1 or 0.5 it enters at μ = 1.18, which is exactly where the standard agent stops acquiring information (μ = 1.181). At μ = 20 its share is 0.15, 0.55 and 0.77 respectively. Hedging takes over exactly where learning stops.

## 6. Correlated QRE (Zhao, Jain & Subramanian)

**Implemented**

- The obedience constraint matrix for any n-player game.
- The maximum-entropy joint distribution, through the convex dual (projected gradient with backtracking).
- Common, per-player and per-player-action slacks.
- Minimum-KL fits as in the paper, plus a principal-branch logit QRE for comparison.

**Checked**

- At zero slack the result is a correlated equilibrium (violation ≤ 1e-8).
- Large slack gives uniform play.
- It has maximum entropy among the feasible points (tested).

**Maximum-entropy correlated equilibria (zero slack)**

| Game                        | Joint distribution                                | Mutual information |
| --------------------------- | ------------------------------------------------- | ------------------ |
| Stag hunt                   | (0.433, 0.144, 0.144, 0.279): 43% on (Stag, Stag) | 0.085              |
| Asymmetric matching pennies | the unique Nash equilibrium                       | 0                  |
| Chicken                     | (0.258, 0.297, 0.297, 0.148)                      | 0.020              |

**Cross-fits** (10 data sets of 500 observations; out-of-sample KL to the generating distribution)

| Data / fitted                      | Stag hunt | Pennies | Chicken |
| ---------------------------------- | --------- | ------- | ------- |
| QRE data / CQRE, common slack      | 0.887     | 0.303   | 0.014   |
| QRE data / CQRE, per player-action | 0.887     | 0.244   | 0.014   |
| CQRE data / QRE                    | 0.070     | 0.097   | 0.008   |
| own model                          | ≤ 0.002   | ≤ 0.002 | ≤ 0.002 |

Neither family nests the other, and the extra slack parameters help only in pennies. Without the human data the paper's empirical claim cannot be checked. What we can say is that a better in-sample fit with more parameters does not show that CQRE is the right model.

---

## Patterns across all six replications and our own experiments

1. **Logit is the exception in never excluding an option.** Sparsemax, rational inattention, satisficing and robust choice all give exact zeros and sharp thresholds.
2. **The kind of noise selects the equilibrium as much as the amount.**
   - The stag-hunt fold is 3.59, 2.76 or 1 by shock tails alone.
   - Joint-entropy selection (CQRE) leans towards stag, QRE towards hare.
   - Endogenous precision (limit QRE) never leaves the hare branch.
3. **New models are bridges between rows of the triple table:** sampling ↔ QRE, inattention ↔ max–min, logit ↔ sparsemax, Nash ↔ top-k.
4. **Thresholds coincide where mechanisms meet.** Hedging starts exactly where learning stops, and sampling folds converge to the logit fold.
5. **Model comparison is structural before it is statistical.** QRE and CQRE misfit each other. QRE vs CH is unidentified in the stag hunt but separable in the beauty contest.
6. **Definitions matter.** In 3 of 6 papers a stated number or a definition's literal wording does not reproduce, while every qualitative claim does.

---

## What the replications add to the project

1. A new **cost** in the response-rule interface (sparsemax/Pareto). It changes the stag-hunt fold from 3.59 to 1, and gives exact zeros without rational inattention.
2. **Endogenous precision** (Compte) predicts _no_ cooperation in the stag hunt for a learner that starts imprecise: the hare branch never destabilises.
3. A **feasible-set** concept (top-k) whose existence results we reproduce, plus a caveat on its dynamic.
4. A **composed** sampling-plus-logit agent whose equilibrium multiplicity interpolates between sampling and logit QRE as k grows.
