# Talk notes: Mathematical Models of Bounded Rationality

15 minutes + 5 minutes Q&A. 14 main slides, about 1 minute each.

| #   | Slide                         | Time | Say                                                                                                                                                                        |
| --- | ----------------------------- | ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Title                         | 0:15 |                                                                                                                                                                            |
| 2   | Two ways to bound rationality | 1:00 | QRE = noisy responses (a cost on precision). CH = correct responses to wrong beliefs (others reason less). In the (Π, C, B) view: QRE changes C, CH changes B.             |
| 3   | Outline                       | 0:45 | Two core papers, replicated. Then three extensions: telling noise from depth, learning foundations, the kind of noise.                                                     |
| 4   | Logit QRE                     | 1:15 | Setup: Gumbel payoff noise gives logit choice; QRE is the fixed point. Results: existence, λ=0 uniform, λ→∞ Nash, principal branch selects an equilibrium.                 |
| 5   | Own-payoff effect             | 1:00 | Nash: row mixes 50:50 no matter the 9. QRE: row picks the high-payoff action 0.894 at λ=1, still 0.607 at λ=10. Column approaches 0.1. Matches experiments.                |
| 6   | Stag hunt correspondence      | 1:00 | One QRE for low λ, three after the fold at λ\*=3.589. The branch from uniform play goes to hare: cooperation needs precise players.                                        |
| 7   | Cognitive hierarchy           | 1:00 | Poisson(τ) levels, each best-responds to the mix below. Beauty contest: level-k 33,22,15,10; CH 33,27,24,23; mean 33.5 at τ=1.5.                                           |
| 8   | Stag hunt non-identification  | 1:15 | CH gives P(S)=½e^{-τ}; QRE branch decreases from ½ to 0. Every frequency in (0,½) is fit exactly by both. Aggregate data cannot tell them apart.                           |
| 9   | Beauty contest identification | 1:15 | Same mean, different shapes: CH spikes, QRE smooth. Simulated recovery: from n≈20 the true model wins >95%. Identifiability depends on the game.                           |
| 10  | Noise from learning           | 1:00 | Boltzmann Q-learning rests exactly at logit QRE with λ=β. Converges in pennies; in the stag hunt it can end on either QRE branch depending on start.                       |
| 11  | Depth from learning           | 1:15 | Memory weights decide the model: last period → level-k; level-share weights → CH; equal → fictitious play. Stopping after K~f steps gives CH. Depth = when learning stops. |
| 12  | Where learning ends up        | 1:00 | Cournot → Nash (logit: QRE). FP → Nash slowly. CH-weighted memory never reaches Nash: rests at 22, the CH limit.                                                           |
| 13  | The kind of noise             | 1:00 | Optimistic beliefs: Gumbel → logit, uniform → sparsemax. Cooperation threshold 3.59 / 2.76 / 1 by the shape of the shocks alone.                                           |
| 14  | Takeaways                     | 1:00 | Four points on the slide; next steps: repeated beauty contest data, individual-level data.                                                                                 |

Total ≈ 14:10.

Spare slides after Takeaways: Proofs, Other experiments.

## Likely questions

- **Why does the stag hunt fail to identify?** Both models give a single Bernoulli number; both families cover (0,½) continuously, so each fits any frequency exactly.
- **Why does the beauty contest identify?** 101 actions: CH puts mass on a few level choices, QRE spreads smoothly. Shape carries the information, not the mean.
- **Is level-share weighted fictitious play realistic?** It is the learning rule that reproduces CH exactly; its behavioural content is overweighting early observations (primacy).
- **What is λ\* exactly?** Solve h = ∂h/∂p = 0 for the symmetric stag hunt; numerically 3.589.
