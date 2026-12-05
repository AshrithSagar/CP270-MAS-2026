# Talk notes: Mathematical Models of Bounded Rationality

15 minutes + 5 minutes Q&A. 17 main slides + 1 appendix. Detailed explanations: `Notes/final-presentation.md`.

| # | Slide | Time | Say |
|---|-------|------|-----|
| 1 | Title | 0:10 | |
| 2 | Two ways to bound rationality | 0:50 | QRE: noisy payoffs, pick the max; logit = Gumbel noise. Level-k: everyone is k−1. CH: a Poisson mix of lower levels. |
| 3 | Two test games | 0:45 | Stag needs > ¾ partners on stag. Beauty contest: ⅔ of the average, Nash 0. |
| 4 | Logit QRE in the stag hunt | 1:00 | Blue: from uniform play to hare. Red appears at λ* ≈ 3.59. Below it, no cooperation. |
| 5 | How sharp is λ*? | 1:00 | Open point from the preliminary talk. Fold equations reduce to g(p) = 0, with g decreasing, so the root is unique. Exact rational bisection with proved log bounds: λ* ∈ [3.588994181565, 3.588994181566]. |
| 6 | CH in the beauty contest | 0:50 | τ = 1.5: levels 33, 27, 24, 23, 22; level-k 33, 22, 15, … Average 33.5. |
| 7 | CH for other τ | 0:50 | τ = 2, 3: fewer level 0, lower choices; averages 29.7, 23.8. Level-k choices don't change with τ. |
| 8 | Two questions | 0:20 | QRE: what if players see only a few others? CH: what happens in a real group? |
| 9 | SLE | 1:15 | Sample k, count stag, logit on 4z/k vs 3. L(x) is the average over samples; SLE: x = L(x). |
| 10 | Proposition 5 | 1:00 | Unique iff s ≥ (k−1)t. Shift the column: hare = 3, stag = 1, so k ≤ 4. |
| 11 | Simulation k ≤ 4 | 0:50 | Curves under the diagonal; agents from 95% stag collapse. Consistent with Prop 5. |
| 12 | Simulation, larger samples | 0:50 | k ≥ 5: three crossings. k = 5 survives from 95%, not from 90% (tipping point 0.939). |
| 13 | Precision needed | 0:30 | 7.63, 4.72, 3.77 → QRE 3.59. |
| 14 | CH in a group of 20 | 1:00 | Session setup. Right on average; one session ±6. |
| 15 | Who wins | 1:00 | CH: deepest wins. Level-k: best level 2, 3, 4 for τ = 1.5, 2, 3 (one step above the average player). |
| 16 | Stag hunt summary | 0:30 | Table. |
| 17 | Takeaways | 0:30 | |

Total ≈ 13:20.

## Likely questions

- **Is the λ* interval really proved?** Yes. Every logarithm is bounded by a series with an explicit tail bound, in exact rational arithmetic, and each bisection step is taken only when the sign of g is certain. g' < 0 on (¾, 1) gives uniqueness.
- **Why does k ≤ 4 kill cooperation?** A single hare in the sample already makes hare at least as good.
- **Why does level-k punish deep reasoning?** Level 4 assumes everyone is level 3 and guesses 10; the real target is about 22.
- **Why does the best level-k level grow with τ?** The actual average falls as τ grows, so the level whose guess lands near the target moves up.
