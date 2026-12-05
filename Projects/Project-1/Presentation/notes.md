# Talk notes: Mathematical Models of Bounded Rationality

15 minutes + 5 minutes Q&A. 16 main slides (≈55 s each). Spare slides after Takeaways: learning foundations (4), proofs, other experiments.

| # | Slide | Time | Say |
|---|-------|------|-----|
| 1 | Title | 0:10 | |
| 2 | Two ways to bound rationality | 0:50 | QRE: know others, respond noisily (cost). CH: respond exactly, wrong beliefs (beliefs). Recent work changes each; one paper per side, same games. |
| 3 | Two test games | 1:00 | Stag hunt: stag pays 4 only with a stag partner, hare safe 3; two pure Nash; question is when cooperation survives. Beauty contest: population of N picks 0–100, win = closest to 2/3 average; Nash 0; each reasoning step ×2/3. |
| 4 | Logit QRE baseline | 0:50 | Cooperation exists only for λ > 3.589; branch from uniform play goes to hare. λ* is the benchmark. |
| 5 | CH baseline | 0:50 | Population of levels, Poisson(τ). Beauty contest: spikes at 33, 27, 24, 23; mean 33.5 ≈ lab. Stag hunt: all levels ≥ 1 play hare. |
| 6 | The problem | 0:50 | QRE fixes Gumbel noise + exact knowledge of others; CH fixes one wrong belief. Two 2026 papers relax each. Challenge: multiple equilibria, no closed form → follow all branches. |
| 7 | SE-OB setup | 1:00 | Shocks with known marginals, unknown correlation; optimistic players → Nash of a regularised game. Gumbel = logit; uniform = sparsemax (exact zeros). |
| 8 | SE-OB replication | 1:00 | Train vs K buses: logit train share → 0 (IIA), uniform stays ≥ 0.1, matches closed form. Found an inconsistency in one paper example (q* = 1/3 not 1/4). |
| 9 | SE-OB in stag hunt | 0:50 | Threshold 3.59 → 2.76 → 1 by noise shape alone. Uniform: stag vanishes for 1/3 ≤ λ < 1. |
| 10 | SLE setup | 1:00 | Population game: sample k others, logit against the sample. k → ∞ QRE, η → 0 sampling best response. Small samples flatten the response curve. |
| 11 | SLE replication | 1:00 | Unique iff k ≤ 3 confirmed; folds 0.211, 0.293, 0.310 → logit 0.321; the 0.321 in the paper is the logit fold. Approximation error ∝ k⁻². |
| 12 | SLE in stag hunt | 0:50 | New: k ≤ 4 never cooperates; k = 5: 7.63, 10: 4.72, 50: 3.77 → 3.59. One hare in a short sample scares a hunter. |
| 13 | All models in one game | 1:00 | Cost side lowers threshold, belief side raises it, depth removes cooperation. Which ingredient is bounded decides. |
| 14 | Can data tell noise from depth? | 1:00 | Stag hunt: no (exact fits for both). Beauty contest: yes from ≈ 20 observations. |
| 15 | Takeaways | 0:50 | |

Total ≈ 13:50.

## Likely questions

- **Why does k ≤ 4 never cooperate in SLE?** Stag needs ≥ 3/4 of the sample to hunt stag. With k = 2, 3 that means the whole sample, which happens with probability xᵏ < x, so play drifts to hare. With k = 4 the only cooperative point is an unstable knife edge at x = 1.
- **Why does uniform noise help cooperation?** Uniform noise is bounded, so once stag's payoff advantage exceeds the noise range players choose stag with certainty; Gumbel tails always leave some hare. The cooperative fixed point therefore appears at lower precision (closed form λ* = 1).
- **Is precision comparable across models?** All use λ = 1/(noise scale) on the same payoffs; for SLE the logit precision is the same λ, the sample size is the extra parameter.
- **Why does the stag hunt not identify QRE vs CH?** Both give a single Bernoulli frequency and both cover (0, ½) continuously.
