# Talk notes: Mathematical Models of Bounded Rationality

15 minutes + 5 minutes Q&A. 15 main slides + 2 appendix slides. Detailed explanations: `Notes/final-presentation.md`.

| # | Slide | Time | Say |
|---|-------|------|-----|
| 1 | Title | 0:10 | |
| 2 | Two ways to bound rationality | 0:50 | QRE: noisy payoffs, pick the max; logit = Gumbel noise. Level-k: everyone is k−1. CH: a Poisson mix of lower levels. |
| 3 | Two test games | 0:45 | Stag needs > ¾ partners on stag. Beauty contest (Keynes; Nagel): ⅔ of the average, Nash 0. |
| 4 | Logit QRE in the stag hunt | 1:00 | Blue to hare; red appears at λ* ≈ 3.59. Below it, no cooperation. |
| 5 | Level-k, beauty contest | 0:50 | 33, 22, 15, 10, 7 → 0. Average 30.2. |
| 6 | CH, beauty contest | 0:50 | Mix of lower levels: 33, 27, 24, 23, 22. Average 33.5; falls with τ. |
| 7 | Two questions | 0:20 | |
| 8 | SLE + paper's Figure 1 | 1:15 | Definition. Left: less noise → best reply to the sample. Right: bigger sample → logit. |
| 9 | Adapting to the stag hunt | 1:00 | Sample, estimate 4z/k, logit; L(x) formula. |
| 10 | Proposition 5 | 1:00 | Unique iff s ≥ (k−1)t. Stag hunt → diag(hare 3, stag 1), so k ≤ 4. |
| 11 | Simulation, k ≤ 4 | 1:00 | Curves under the diagonal; agents from 95% collapse. Matches Prop 5. |
| 12 | Simulation, larger k | 1:00 | Three crossings; k = 5 survives from 95%, not 90% (tipping point 0.939). |
| 13 | Precision needed | 0:45 | 7.63, 4.72, 3.77 → QRE 3.59; k ≤ 4 never. |
| 14 | Stag hunt table | 0:40 | |
| 15 | Takeaways | 0:30 | |

Total ≈ 12:30.

## Likely questions

- **Why does k ≤ 4 kill cooperation?** Stag needs more than ¾ of the sample on stag. With k ≤ 4 that means everyone in the sample, which happens with probability below the current share. So the stag share only falls.
- **What does the paper's Figure 1 show?** How the sampling rule sits between "best reply to a sample" (small noise) and "plain logit" (large sample).
- **Why does CH never cooperate?** Level 0 plays stag half the time, below ¾, so every level above it plays hare.
- **Is λ* exact?** Appendix 1: proved enclosure [3.588994181565, 3.588994181566].
