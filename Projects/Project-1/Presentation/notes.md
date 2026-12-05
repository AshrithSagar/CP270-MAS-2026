# Talk notes: final presentation (15 min + 5 min Q&A)

Story: the two threads promised in the preliminary report, answered with results. 12 main slides (title + 11), about 70 s each; slides 13–15 are backup.

| #   | Slide                 | Time | Say                                                                                                                                                                                                              |
| --- | --------------------- | ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Title                 | 0:15 | Results for the two threads from the preliminary report.                                                                                                                                                         |
| 2   | Recap                 | 1:00 | QRE = noise (a cost on precision); CH = depth (beliefs that others reason less). In (Π, C, B): QRE changes C, CH changes B.                                                                                      |
| 3   | Plan → results        | 0:50 | The two threads, the plan, and where each is answered (table).                                                                                                                                                   |
| 4   | Stag hunt QRE         | 1:15 | The opening exercise, solved: fold λ\* = 3.589, two branches, noise selects hare.                                                                                                                                |
| 5   | Not identified        | 1:15 | Both QRE and CH map onto (0, ½) exactly, so aggregate data cannot separate a cost from a belief. Point at the two curves.                                                                                        |
| 6   | Beauty contest shapes | 1:00 | Same mean 33.5: CH spikes, QRE one hump.                                                                                                                                                                         |
| 7   | Recovery              | 1:15 | Simulation: from n ≈ 20 the true model wins > 95% of the time. Thread 1 answer: it depends on the game.                                                                                                          |
| 8   | Learning → QRE        | 1:00 | Q-learning rest points are exactly QRE; the simulations converge; the stag hunt has two stable rest points.                                                                                                      |
| 9   | Depth from learning   | 1:30 | The main new result. Memory kernels: last period → level-k, CH-weighted → CH, exactly (TV gap 0). Stopping after Poisson(τ) steps gives the CH distribution. Depth = when learning stops; noise = where it ends. |
| 10  | Where learners end up | 1:15 | Cournot → Nash; with logit → QRE; fictitious play → Nash slowly; CH-weighted memory stalls at 22, the CH limit, never Nash. That is a learning rule with a CH-like rest point.                                   |
| 11  | Beyond the plan       | 1:00 | A 2026 paper changes the shape of the noise; the stag-hunt threshold moves 3.59 → 2.76 → 1; uniform noise drops stag entirely.                                                                                   |
| 12  | Takeaways             | 1:00 | Four points; next step: repeated beauty-contest data.                                                                                                                                                            |

Total ≈ 13:35, leaving slack.

## Likely questions

- **Isn't the truncated-learning result trivial?** The proof is a one-line induction. The content is the interpretation: depth is a stopping time and noise is a rest point. It also gives a testable prediction: in repeated play, choices should move about one level per round.
- **Why does the CH-weighted memory stall at 22?** Its weights put most of the mass on early periods (Poisson shares), so the belief stays near the low levels and best responses converge to the CH limit level, not to 0.
- **Is λ\* = 3.589 rigorous?** It comes from the closed-form system h = ∂ₚh = 0 solved numerically, and matches the path follower. There is no interval-arithmetic enclosure.
- **Asymmetric QRE?** None found by multi-start search. That is a numerical observation, not a proof.
- **Heterogeneous λᵢ?** Not done; listed as future work.
- **Other work?** Automata, search, Berk–Nash and six replications of 2025–26 papers are in the backup slides, the report and `Notes/replications.md`.
