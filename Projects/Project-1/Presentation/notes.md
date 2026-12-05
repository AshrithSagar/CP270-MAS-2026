# Talk notes: Mathematical Models of Bounded Rationality

15 minutes + 5 minutes Q&A. 14 main slides. Spare slides after Takeaways. Detailed explanations of every graph: `Notes/final-presentation.md`.

| # | Slide | Time | Say |
|---|-------|------|-----|
| 1 | Title | 0:10 | |
| 2 | Two ways to bound rationality | 0:50 | QRE: noisy choice. CH: wrong beliefs (others reason less). |
| 3 | Two test games | 1:00 | Stag hunt: stag needs > ¾ partners on stag. Beauty contest: ⅔ of the average, Nash 0. |
| 4 | Logit QRE baseline | 1:15 | Blue: from uniform play down to hare. Red appears at the fold λ* = 3.59: upper part cooperative (stable), lower part the tipping point. Below 3.59, no cooperation. |
| 5 | CH baseline | 1:00 | Spikes = levels (33, 27, 24, 23), heights = Poisson shares; floor = level 0. Mean 33.5. Stag hunt: ½e^(−τ), never cooperates. |
| 6 | What the classical models leave out | 0:40 | QRE knows the state exactly; CH is an infinite-population prediction. |
| 7 | SLE | 1:15 | Sample k, count stag, logit on the estimate. L(x) formula; equilibria = diagonal crossings. k = 3, 4 cross once; k = 5, 10 three times. |
| 8 | Proposition 5 | 1:15 | Unique iff s ≥ (k−1)t. Stag hunt = diag(3, 1), so k ≤ 4. One hare in four makes stag no better. Computation consistent for k = 1..8. |
| 9 | Simulated agents | 1:00 | 2000 agents. k = 4 collapses from 95% stag; k = 5 stays from 95%, collapses from 90% (tipping point 0.939); k = 10 stays. |
| 10 | Larger samples | 0:45 | Thresholds 7.63, 4.72, 3.77 → QRE 3.59. Report only. |
| 11 | Beauty-contest sessions | 1:15 | 20 players, 2000 sessions. Pooled = prediction; a single session spans 28–40 at τ = 1.5. |
| 12 | Who wins? | 1:15 | CH: deeper is better (level 5: 0.47). Level-k: level 2 best, level 4 ~0. Level 1 never wins. |
| 13 | Stag hunt: all three models | 0:45 | Table. Small samples are worse than noise alone; CH fails because of level 0. |
| 14 | Takeaways | 0:40 | |

Total ≈ 13:45.

## Likely questions

- **Why does k ≤ 4 kill cooperation?** Stag needs at least ¾ of the sample on stag. With k ≤ 4, a single hare in the sample already makes hare at least as good, so the hare share can only grow (Prop. 5).
- **Why is the k = 5 tipping point 0.939?** It is the middle crossing of L(x) with the diagonal at λ = 10. Above it the stag share grows, below it the share shrinks.
- **Why does level-k punish deep reasoning?** Level 4 assumes everyone is level 3 (guessing 15), so it guesses 10. The real target is about 22.
- **Is the simulation needed if CH has a formula?** The formula is for an infinite population. The simulation shows the spread of one session and who actually wins, which the formula does not give.
