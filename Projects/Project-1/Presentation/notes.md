# Talk notes: final presentation (15 min + 5 min Q&A)

There are 13 main slides (the title plus 12), about 65 s each. Slides 14–17 are backup. ★ on a slide marks a recent paper we reimplemented.

| #   | Slide           | Time | Say                                                                                                                                                                                                                |
| --- | --------------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | Title           | 0:15 | Last time I covered the literature. Today: one formulation, our experiments, and six 2025–26 papers reimplemented.                                                                                                 |
| 2   | Setup           | 0:50 | Game, policies, Nash. Three hidden assumptions; bounded rationality relaxes them explicitly.                                                                                                                       |
| 3   | Triple          | 1:10 | (Π, C, B): one ingredient per assumption. One response map; fixed point, recursion or dynamic.                                                                                                                     |
| 4   | Table           | 1:00 | Every model is a row, the new ones included. They change one ingredient or combine two.                                                                                                                            |
| 5   | Entropy cost    | 1:00 | The Gibbs principle gives logit, QRE, inattention and the Q-learning rest point. Swap KL for another cost and you get sparsemax, which can be exactly zero.                                                        |
| 6   | Stag hunt       | 1:30 | Cooperation needs precision λ\* = 3.59. The threshold depends on the kind of noise: 2.76 for Pareto, 1 for uniform. Uniform noise drops stag entirely. A learner whose precision rises from zero never gets there. |
| 7   | Dropped options | 1:10 | Inattention switches all-or-nothing; logit never does. With a doubted prior, the safe option enters exactly where learning stops.                                                                                  |
| 8   | Identification  | 1:15 | QRE vs CH: unidentified in the stag hunt, easy in the beauty contest. QRE vs CQRE: neither nests the other, and each misfits the other's data.                                                                     |
| 9   | Learning        | 1:10 | With an entropy cost, learning reaches QRE. Without it, fictitious play can cycle. Limit QRE: precision stops where stability is lost; centipede and traveler's dilemma reproduced.                                |
| 10  | Feasible sets   | 1:10 | State costs kill grim trigger and leave one cooperative handshake. Top-k satisficing: every example list reproduced, but the literal dynamic can freeze.                                                           |
| 11  | Beliefs         | 1:00 | A wrong model costs 16%, and learning does not fix it. Sampling plus logit: folds approach the logit fold as samples grow.                                                                                         |
| 12  | Scorecard       | 0:50 | Every qualitative claim reproduced; three papers have a number or definition that does not reproduce as written.                                                                                                   |
| 13  | Patterns        | 1:15 | Six patterns. The two to stress: the kind of noise selects the equilibrium, and new models are bridges between rows.                                                                                               |

Total ≈ 14:25.

## Likely questions

- **Why does the shock distribution move the fold?** Lighter-tailed shocks (uniform) give a response that saturates at 0 or 1, so cooperation becomes self-confirming at lower precision. Sparsemax gives the threshold λ = 1 in closed form (backup 14).
- **Is CQRE better than QRE?** Not in general. On the paper's human data it fits better in-sample with more parameters. In our cross-fits each family misfits the other's data; in the stag hunt the max-entropy correlated equilibrium puts 0.43 on (Stag, Stag).
- **What are the discrepancies?**
  - SE-OB Game 1: the printed matrices give q\* = 1/3, not 1/4.
  - Satisficing dynamic: the literal window lets simultaneous movers freeze off equilibrium.
  - Compte, traveler's dilemma: mode 165 vs 160.
  - Osawa: the 0.321 in the footnote is the logit fold.
- **Robust RI: why does the safe option enter exactly at μ ≈ 1.18?** That is where the standard agent stops learning. Without information, robustness makes hedging (the safe option) better than betting on the likely state.
- **Code?** `Codes/src/rationality/replications/`, one file per paper. Every number on the slides is generated by it and tested against the papers' own lists and limits.
- **Literature?** First-round slides in `Seminar/`; recent work in `Literature/recent-papers.md`.
