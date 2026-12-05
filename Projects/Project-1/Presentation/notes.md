# Talk notes: Mathematical Models of Bounded Rationality

15 minutes + 5 minutes Q&A. 18 main slides + 2 appendix slides. Detailed explanations: `Notes/final-presentation.md`.

| # | Slide | Time | Say |
|---|-------|------|-----|
| 1 | Title | 0:10 | |
| 2 | Two ways to bound rationality | 0:50 | QRE: noisy payoffs, pick the max; logit = Gumbel noise. Level-k: everyone is k−1. CH: a Poisson mix of lower levels. |
| 3 | Two test games | 0:45 | Stag needs > ¾ partners on stag. Beauty contest (Keynes; Nagel): ⅔ of the average, Nash 0. |
| 4 | Logit QRE in the stag hunt | 1:00 | Blue to hare; red appears at λ* ≈ 3.59. Below it, no cooperation. |
| 5 | Level-k, beauty contest | 0:50 | 33, 22, 15, 10, 7 → 0. Average 30.2. |
| 6 | CH, beauty contest | 0:50 | Mix of lower levels: 33, 27, 24, 23, 22. Average 33.5; falls with τ. |
| 7 | Two questions | 0:20 | |
| 8 | SLE setup | 1:00 | Population game; sample k, estimate w = z/k, logit; L(x); SLE x = L(x). |
| 9 | Response curves | 0:50 | Less noise → step (best reply to the sample); bigger sample → logit. |
| 10 | Proposition 5 | 1:00 | Unique iff s ≥ (k−1)t. Paper's diag(2,1): k ≤ 3; graph: k = 3 one SLE, k = 5 three below η = 0.211. |
| 11 | Prop 5 in the stag hunt | 0:40 | Column shift → diag(3,1); k ≤ 4 means no cooperation. |
| 12 | SLE in the stag hunt | 0:40 | Sample, estimate 4z/k, logit; L(x); computed exactly and simulated. |
| 13 | Simulation k ≤ 4 | 0:50 | Simulations match Prop 5: curves under the diagonal; agents collapse. |
| 14 | k ≥ 5: basins | 1:00 | Tipping points 0.94 → 0.84 as k grows; agents agree 90/90. |
| 15 | Tipping point vs precision | 0:50 | QRE → ¾; k = 5 stays at 0.88. Precision fixes choices, not observations. |
| 16 | Precision needed | 0:50 | 7.63, 4.72, 3.77 → 3.59; "What it means" box. |
| 17 | Stag hunt table | 0:30 | |
| 18 | Takeaways | 0:30 | |

Total ≈ 14:30.

## Likely questions

- **Why does k ≤ 4 kill cooperation?** Stag needs more than ¾ of the sample on stag. With k ≤ 4 that means everyone in the sample, which happens with probability below the current share. So the stag share only falls.
- **What does the paper's Figure 1 show?** How the sampling rule sits between "best reply to a sample" (small noise) and "plain logit" (large sample).
- **Why does CH never cooperate?** Level 0 plays stag half the time, below ¾, so every level above it plays hare.
- **Is λ* exact?** Appendix 1: proved enclosure [3.588994181565, 3.588994181566].
