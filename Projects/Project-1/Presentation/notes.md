# Talk notes — final presentation (15 min + 5 min Q&A)

13 main slides (title + 12), about 70 s each. Slides 14–16 are backup.

| #   | Slide              | Time | Say                                                                                                                  |
| --- | ------------------ | ---- | -------------------------------------------------------------------------------------------------------------------- |
| 1   | Title              | 0:20 | Last time: the literature. Today: one formulation, and what I computed with it.                                      |
| 2   | Setup              | 1:00 | Game, policies, Nash. Name the three hidden assumptions A1–A3; bounded rationality = relax them explicitly.          |
| 3   | Triple             | 1:30 | (Π, C, B), one per assumption. Response R. Fixed point / recursion / dynamic. Classical = (all, 0, truth).           |
| 4   | Table              | 1:00 | Every model is a row. The code is built the same way; composition gives quantal CH for free.                         |
| 5   | Gibbs              | 1:15 | Entropy cost ⇒ softmax. QRE, rational inattention (q = own frequencies), Q-learning rest points = QRE.               |
| 6   | Stag hunt          | 1:15 | One root below λ*, three above. Fold λ* ≈ 3.59, p\* ≈ 0.92. Cooperation is only available to precise agents.         |
| 7   | RI vs logit        | 1:00 | Inattention switches all-or-nothing at μ\* ≈ 1.22; logit always keeps ~1/3 on safe. Consideration sets.              |
| 8   | Beauty contest     | 1:00 | Same mean 33.5, very different shapes: spikes (CH), bumps (QCH), one hump (QRE).                                     |
| 9   | Identification     | 1:15 | Stag hunt: impossible (both onto (0, ½)). Beauty contest: easy from n ≈ 20. Depends on the game.                     |
| 10  | Learning           | 1:15 | With entropy cost, learning finds QRE. Without it, FP converges in matching pennies but cycles in Shapley's game.    |
| 11  | Automata           | 1:30 | Enumerate all ≤3-state machines. State cost kills grim trigger; one cooperative equilibrium left: the D-D handshake. |
| 12  | Search + Berk–Nash | 1:15 | Satisficing is exactly optimal under search cost. Linear model of √a: learner settles at a = 1, not 0.63; −16%.      |
| 13  | Takeaways          | 1:00 | One language; costs select/prune, beliefs give persistent errors; identification is game-dependent; open threads.    |

Total ≈ 14:35.

Likely questions

- _Why entropy and not another cost?_ Gibbs gives a closed form and links QRE, RI and learning; other costs (ℓ1, Wasserstein) are open thread 5 in the report.
- _Is ε lexicographic in the automata?_ Yes: the code checks ε·k is below the smallest payoff gap before computing equilibria.
- _Do ≤k-state deviations miss anything?_ No: a best response to an n-state machine needs only n states (backup slide 15).
- _Real data?_ All results use simulated data from the models; misspecification and heterogeneity in real subjects would make identification harder.
- _Literature?_ First-round slides in `Seminar/`.
