# Recent work

This file adds to `literature-guide.md`, which covers the classics (Simon, QRE, RI, CH, Berk–Nash, automata, …). Here the focus is **new models and solution concepts**, plus learning and estimation results for existing ones.

**Triple column.** Each paper is mapped to the ingredient of our formulation it changes: Π = feasible set, C = cost, B = belief operator, S = solution concept or dynamic, E = estimation/identification.

---

## 1. Index

| Date                | Paper                                                                                 | Family                         | Triple          | Effort  |
| ------------------- | ------------------------------------------------------------------------------------- | ------------------------------ | --------------- | ------- |
| 2026-12-02          | Zhang — RL for quantal Stackelberg equilibrium                                        | QR + learning                  | C, S            | high    |
| 2026-10-22          | Zhao, Jain, Subramanian — Correlated QRE                                              | QRE / CE                       | C, S, E         | mid     |
| 2026-10-12          | Sohn — Compatible explanations                                                        | misspecification               | B               | high    |
| 2026-07-21          | Dai, Chen, Qian — Misspecification: a stochastic-stability approach                   | misspecification + learning    | B, S            | mid     |
| 2026-07-04          | Distilling models of bounded-rational choice (constraint programming)                 | choice theory                  | Π, E            | mid     |
| 2026-04-27          | Pradelski, Tarbush — Satisficing equilibrium                                          | satisficing                    | Π               | low     |
| 2026-04             | Wang, Akyol, Vasconcelos — Learning to coordinate over networks with BR               | log-linear learning            | C, S            | low     |
| 2026-03-11          | Osawa — Sampling logit equilibrium                                                    | sampling + QRE                 | B, C            | low–mid |
| 2026-02-25 (v2 Aug) | Pechon-Elkins, Chun — QRE as a measure of strategic sophistication (LLMs)             | QRE estimation                 | E               | low     |
| 2026-02-16          | Ichikawa — Thermal min-max games                                                      | entropic / statistical physics | C               | high    |
| 2026-02-13          | Jeloka, Guan, Tsiotras — Robust mean-field games with risk aversion and BR            | QRE in MFGs                    | C               | high    |
| 2026-02-11          | Gui, Taşkesen — Statistical equilibrium of optimistic beliefs (SE-OB)                 | generalised QRE                | C               | low     |
| 2026-02-11          | Ebrahimi et al. — Network opacity and strategic escalation                            | level-k ↔ CH                   | B               | mid     |
| 2026-02-02          | Spurlino — Rationally inattentive and strategically (un)sophisticated                 | RI + level-k                   | C + B           | mid     |
| 2026-01-19          | Gill, Rosokha — Identifying level-k in repeated games                                 | level-k, experiments           | B, E            | data    |
| 2026-01-16          | Esponda, Pouzo — Learning and equilibrium under misspecification (chapter)            | misspecification               | B               | survey  |
| 2026-01-09          | Pham et al. — EvoQRE (traffic simulation)                                             | QRE + replicator               | C, S            | high    |
| 2026                | Pellegrino — Rational inattention with stable priors (NBER w35702)                    | RI                             | C               | mid     |
| 2025-10-29          | Esponda, Pouzo — Berk–Nash rationalizability                                          | misspecification               | B, S            | mid     |
| 2025-10             | Liu, Ziegler — Reasoning about bounded reasoning                                      | level-k/CH epistemics          | B               | theory  |
| 2025-09-26          | Sandomirskiy, Sung, Tamuz, Wincelberg — Monotonicity and bracketing in games          | axioms for Nash/LQRE           | C (foundations) | low     |
| 2025-07             | Lanzani — Dynamic concern for misspecification (Econometrica)                         | misspecification               | B               | mid     |
| 2025-07-14          | Shukla, Subramanian, Zhao, Jain — Generalized QRE                                     | regularised QRE                | C, S            | mid     |
| 2025-05-20          | Compte — Endogenous barriers to learning                                              | QRE + stability                | C, S            | low     |
| 2025-05             | Zhu, Lin — Constant-memory strategies in stochastic games                             | bounded memory                 | Π               | mid     |
| 2025-02-07          | Hansen, Miao, Xing — Robust inattentive discrete choice (PNAS)                        | RI + robustness                | C, B            | low–mid |
| 2025                | Mudekereza — Aggregate efficiency in games                                            | sampling / misspecification    | B               | mid     |
| 2025                | Jia et al. — LLM strategic reasoning via behavioural game theory                      | CH/QRE estimation              | E               | data    |
| 2024-12             | Oprea — Decisions under risk are decisions under complexity (AER)                     | complexity, experiment         | —               | data    |
| 2024-11             | Gabaix, Graeber — The complexity of economic decisions (NBER)                         | complexity cost                | C               | mid     |
| 2024-06             | Sun, Liu, Kumar, Shahrampour — Independent NPG converges linearly to QRE (IEEE L-CSS) | learning → QRE                 | S               | low     |
| 2024-01             | Cen, Wei, Chi — Fast policy extragradient for entropy-regularised games (JMLR)        | learning → QRE                 | S               | low     |
| 2023                | Danenberg, Spiegler — Representative sampling equilibrium                             | sampling                       | B               | low–mid |
| 2023                | Denti, Ravid — Robust predictions in games with rational inattention                  | RI in games                    | C               | theory  |
| 2023                | Fujimoto, Ariu, Abe — Memory asymmetry creates heteroclinic orbits                    | learning with memory           | Π, S            | low     |

---

## 2. Summaries

### 2026-12 — Zhang, _Rationality-Agnostic Reinforcement Learning for Quantal Stackelberg Equilibrium_ (arXiv 2612.04752)

- **Idea:** online RL in episodic Stackelberg Markov games. The leader commits to a policy and a myopic follower responds **quantally**. The leader does not know the follower's rationality and must adapt.
- **Results:** minimax regret bounds and adaptation to the unknown rationality level. It separates quantal response (behaviour against a fixed decision), QRE (mutual consistency) and QSE (leader optimising against the induced quantal response).
- **For us:** an RI/QR follower inside a learning problem. Depth only from the abstract; low priority.

### 2026-10 — Zhao, Jain, Subramanian, _Correlated Quantal Response Equilibrium_ (arXiv 2610.29020)

- **Model:** loosen the correlated-equilibrium obedience constraints by a slack γ ≥ 0,
  `R_{i,a→ã}(ρ) = Σ_{a₋ᵢ} ρ(a,a₋ᵢ)[uᵢ(ã,a₋ᵢ) − uᵢ(a,a₋ᵢ)] ≤ γ_{i,a}`.
  CQRE is the maximum-entropy joint distribution in this set. γ = 0 gives the max-entropy correlated equilibrium.
- **Theory:** a unique solution exists for every finite game and every γ ≥ 0 (Nash's theorem makes the set nonempty; entropy is strictly concave). Logit QRE is only an analogy, not a special case.
- **Fitting:** bilevel. The inner max-entropy program is convex. The outer loop minimises KL to observed frequencies by grid search plus L-BFGS-B, and is nonconvex.
- **Experiments:**
  - Selten–Chmura human data (12 2×2 games): mean KL 0.0040 against 0.0093 for logit QRE.
  - Play of six OpenAI models (≈200k decisions) in 2×2, larger-action and three-player games: CQRE is better on average but mixed per game.
  - Caveats: fits are in-sample, the main variant has more parameters with no complexity penalty, and the human–AI targets are constructed.
- **For us:** an entropy cost on _joint_ play, which no row of our triple table produces. Replicable with numpy through the dual (ρ is exponential in the multipliers). Natural add-on to the identification study: is QRE vs CQRE separable from data?

### 2026-10 — Sohn, _Compatible Explanations_ (job-market paper, Warwick)

- **Idea:** in a Berk–Nash equilibrium a player keeps only best-fitting hypotheses about the opponent. Sohn requires those explanations to be justifiable _recursively_, also for hypothetical observations, and characterises "rationalizable Berk–Nash equilibria" through families of compatible explanations.
- **Point:** with misspecified models, false explanations can stay recursively justifiable despite positive fitting losses.
- **For us:** a refinement of the B-row. Theory only.

### 2026-07 — Dai, Chen, Qian, _Dynamic Decision-Making under Model Misspecification: A Stochastic Stability Approach_ (arXiv 2602.17086, rev. Jul 2026)

- **Idea:** online learners (e.g. posterior sampling) with misspecified model classes. Beliefs may converge to one model, or their distribution may converge to a **nondegenerate stationary measure outside the Berk–Nash framework**.
- **Result:** endogenous experimentation can sustain persistent policy variation even with infinite data.
- **For us:** extends our `LeastSquaresLearner`. Replace least squares by Thompson sampling over a finite model class and look for non-Berk–Nash long-run behaviour.

### 2026-07 — _Distilling Models of Bounded-Rational Choice: A Constraint Programming Approach_ (arXiv 2607.03962)

- **Idea:** "shortlisting" and "limited-attention" choice models are computationally hard to take to data. The paper uses constraint (dominance) programming to compute their full explanatory content: perfect or approximate fit, indeterminacy and predictive success.
- **For us:** an estimation and identification tool for Π-type (consideration-set) models. Authors not recorded here; check the paper.

### 2026-04 — Pradelski, Tarbush, _Satisficing Equilibrium_ (arXiv 2409.00832 v4)

- **Model:** a profile is a k-satisficing equilibrium if each agent i plays one of her top kᵢ actions against the others. k = 1 is pure Nash.
- **Results:**
  - A pure Nash equilibrium exists in only about 63% of random games, but a (2,…,2)-satisficing equilibrium exists in most games. So does one where a single agent is 2-satisficed and the rest best-respond.
  - Sharp predictions in all but an exponentially small fraction of games.
  - Existence in "k-approximate ordinal potential games".
  - A top-k response dynamic converges.
  - A polynomial-time test of k-rationalizability, and a procedure for the smallest k.
- **Motivations unified:** consideration sets, choice from lists, search costs, limited evaluation time.
- **Examples:**
  - 11–20 game: (2,2)-satisficing equilibria at (20,20), (19,20) and (20,19).
  - Double or Dozen, the Halving game, and the Traveler's dilemma (many (2,2)-satisficing equilibria).
  - An oligopoly model.
- **Methods:** probabilistic method and Chen–Stein; no full empirical study.
- **For us:** Π-row in games. A natural sequel to the search section. **Low effort:** existence frequencies over random games (should reproduce ≈ 1 − 1/e for pure Nash), top-k dynamics, and the 11–20 game.

### 2026-04 — Wang, Akyol, Vasconcelos, _Learning to Coordinate over Networks with Bounded Rationality_ (arXiv 2604.07751)

- **Model:** a binary stag hunt with every neighbour on a graph, played by log-linear learning (logit response with inverse temperature β). It is a potential game whose maximisers are all-0 and all-1; θ sets the risk-dominant one.
- **Results:**
  - The stationary probability of coordinating on the risk-dominant profile increases in β, in degree K (regular graphs) and in added edges.
  - The β needed to reach probability 1 − δ scales roughly as 1/K.
  - Regular graphs are optimal for small β.
  - A "price of irregularity" grows roughly with N·Var(degree)·β².
- **Simulations:** N = 14, θ = 0.3; Erdős–Rényi graphs for a Gaussian approximation.
- **For us:** our stag hunt plus logit, moved onto networks (open thread 7 in the report). Low effort.

### 2026-03 — Osawa, _Sampling Logit Equilibrium and Endogenous Payoff Distortion_ (arXiv 2603.09539)

- **Model:** each agent samples k opponents, forms the empirical state w = z/k, and chooses by logit with noise η. An SLE is a fixed point x = E[Pη(w)]. Two noise channels: **sampling** (beliefs, B) and **logit** (cost, C).
- **Limits:** k → ∞ gives logit QRE; η → 0 gives Osborne–Rubinstein sampling equilibrium; √k·η → τ gives a Gaussian–Gumbel limit.
- **Main result:** for large k, an SLE is approximately a logit equilibrium of a _virtual game_ F + G̃, where G̃ adds a **variance premium** (favours actions with noisier inferred payoffs) and a **curvature premium** (Jensen effect). The error is O(k⁻²η⁻⁴).
- **Examples:**
  - The coordination game [[2,0],[0,1]].
  - A congestion game.
  - Young's game.
  - Selection: in [[s,0],[0,t]] with s ≥ (k − 1)t the SLE is unique and selects the risk-dominant equilibrium as η → 0.
- **For us:** composes B (sampling) with C (entropy), the "composition" point of our formulation. Low–mid effort: fixed point of E[softmax(F(w)/η)] with a multinomial expectation, plus a check of the virtual-game approximation. Could revisit our stag-hunt fold.

### 2026-02 — Pechon-Elkins, Chun, _QRE as a Measure of Strategic Sophistication: Theory and Validation for LLM Evaluation_ (arXiv 2603.10029)

- **Idea:** closed-form QRE for four games, each targeting one cognitive skill. They estimate λ for LLMs on a scale calibrated to humans (λ_human ∈ [1.0, 2.5]) and give finite-sample bounds through martingale concentration.
- **Experiments:** 1,855 games. Rankings are sensitive to prompt framing and model version.
- **For us:** the estimation (E) direction; uses machinery like our `estimation.py`.

### 2026-02 — Ichikawa, _Thermal Min-Max Games_ (arXiv 2602.14858)

- **Model:** a zero-sum matrix game with random Gaussian payoffs C. The inner (max) player samples y ∝ q₀(y)·exp(β_max·E). The outer (min) player samples x ∝ p₀(x)·exp(−β_min·φ(x)), with φ the inner log-partition. So there are two temperatures, one per player.
- **Special cases:** with entropic priors, the ordered zero-temperature limit gives QRE. Logit agent-QRE arises as a leader–follower case. A Gibbs/KL reading appears in an appendix.
- **Results:** replica theory (replica-symmetric for x, one-step symmetry breaking for y) for the typical value and strategy statistics as the number of actions grows. At zero temperature, support fractions satisfy a matching law ρ_y = γ·ρ_x and equilibria are sparse. The replica steps are not rigorous.
- **Experiments:** linear programs at M = 200; annealed importance sampling at M = 80.
- **For us:** "typical-case" analysis of entropic equilibria over random games. The zero-temperature support law is cheap to check numerically with LPs; the replica part is out of scope.

### 2026-02 — Jeloka, Guan, Tsiotras, _Robust Mean-Field Games with Risk Aversion and Bounded Rationality_ (arXiv 2602.13353)

- **Idea:** a risk-averse quantal-response mean-field game. Robustness is with respect to the initial population distribution, and a convex regulariser models bounded rationality.
- **For us:** a C-row in large populations. Heavy; context only.

### 2026-02 — Gui, Taşkesen, _Statistical Equilibrium of Optimistic Beliefs (SE-OB)_ (arXiv 2502.09569 v3)

- **Model:**
  - Payoffs carry random shocks. Players know the shocks' per-action distributions but not how they are correlated across actions.
  - Each player chooses the most favourable correlation structure and then plays the induced random-utility choice rule.
  - With only the per-action distributions fixed, SE-OB equals the **Nash equilibrium of a regularised game**: utility + Σᵢ ∫\_{1−pᵢ}^{1} Fᵢ⁻¹(t) dt, a concave regulariser.
- **Special cases:** degenerate beliefs give Nash; singleton beliefs give structural QRE. Gumbel marginals give logit, uniform marginals give **sparsemax** (exact zeros), exponential marginals give a weighted softmax, and Pareto nests the last two.
- **Theory:** existence (Kakutani). Under bandit feedback the correlation structure is not identified but the marginals are. With unrestricted beliefs any fully mixed profile can be rationalised; with only the marginals fixed the model is falsifiable.
- **Experiments:**
  - Train vs K identical buses: logit gives P(train) → 0 as K → ∞; uniform SE-OB stays bounded away from zero. This violates IIA.
  - Two 2×2 games, comparing equilibrium paths as noise varies: logit stays interior, sparsemax hits the boundary with kinks.
- **For us:** a new C. Slots straight into `ResponseRule` as `SparsemaxResponse` / `QuantileRegularisedResponse`. **Low effort, high payoff:** rerun the stag-hunt correspondence and the RI-vs-logit comparison with sparsemax. Sparsemax also drops options, but for a different reason than RI.

### 2026-02 — Ebrahimi, Ilami, Heydari, Trevino, Franceschetti, _The Architecture of Illusion: Network Opacity and Strategic Escalation_ (arXiv 2602.10053)

- **Idea:** "Connected Minds". Agents reason iteratively but see only a network-local sample of the population, controlled by a locality parameter p. As p → 0 the model becomes level-k; at p = 1 it is CH.
- **Results:**
  - "Sophisticated bias": opacity makes agents overestimate opponents' depth.
  - Belief distributions stay log-concave.
  - Escalation principle: restricting information can raise aggregate effort with strategic complements.
  - Transparency reversal: in coordination games more visibility lowers variance.
- **For us:** a one-parameter family of belief operators B_p linking our level-k and CH. Mid effort; the formal belief equations need the PDF.

### 2026-02 — Spurlino, _Rationally Inattentive and Strategically (Un)sophisticated_ (Cambridge UP journal, special issue, open access)

- **Idea:** level-k agents who acquire information by rational inattention: C (RI) and B (level-k) in one agent. Experiments vary opponents' incentives to see whether subjects anticipate the opponents' attention choices.
- **For us:** exactly the "composition" of rows in our formulation; a direct candidate for quantal/RI-CH code.

### 2026-01 — Gill, Rosokha, _Identifying Level-k Reasoning in Repeated Games: Strategies, Beliefs, and Cognitive Ability_ (CAGE WP 788)

- **Idea:** level-k applied to _supergame strategies_ in the repeated prisoner's dilemma, not to single rounds. Cognitive ability and experience predict higher levels.
- **For us:** links our automata section with level-k; level-k over machine strategies is a neat extension.

### 2026-01 — Esponda, Pouzo, _Learning and Equilibrium under Model Misspecification_ (arXiv 2601.09891; World Congress volume, ch. 6)

- A self-contained survey chapter: primitives, statistical foundations of learning from misspecified models, endogenous action-dependent data, single-agent and strategic settings, and Berk–Nash. **Read this before extending our Berk–Nash section.**

### 2026-01 — Pham et al., _EvoQRE_ (arXiv 2601.05653)

- **Idea:** traffic as a general-sum Markov game solved for logit QRE by entropy-regularised replicator dynamics on a generative world model.
- **Results:** convergence to logit-QRE at rate O(log k / k^{1/3}) under weak monotonicity; continuous-action QRE.
- **Experiments:** Waymo Open Motion and nuPlan.
- **For us:** an application of the QRE–learning link; context.

### 2026 — Pellegrino, _Rational Inattention to Discrete Choices with Stable Priors_ (NBER w35702)

- Separates prior information from information acquired endogenously in the Matějka–McKay rational-inattention logit model, so choice probabilities respond to changes in prior information. C-row refinement.

### 2025-10 — Esponda, Pouzo, _Berk–Nash Rationalizability_ (arXiv 2505.20708 v3)

- **Idea:** the largest self-justified set of actions under misspecified learning. With probability one, every **limit action** (played or approached infinitely often) is Berk–Nash rationalizable, **whether or not behaviour converges**. With correct models it refines correlated rationalizability, and coincides with it for two players.
- **For us:** gives a set-valued prediction for our non-converging dynamics (e.g. Shapley-type cycles under misspecification).

### 2025-10 — Liu, Ziegler, _Reasoning about Bounded Reasoning_ (arXiv 2506.19737)

- **Idea:** "lift" complete-information games so that payoff types encode reasoning depth. Downward rationalizability is the robust benchmark; L- and CH-rationalizability give epistemic foundations for level-k and CH. Separates _cognitive bounds_ from _beliefs about others' bounds_.
- **For us:** theory for the B-row; useful framing for the talk's Q&A ("why is CH a belief operator?").

### 2025-09 — Sandomirskiy, Sung, Tamuz, Wincelberg, _Monotonicity and Bracketing in Games_ (arXiv 2502.11243 v2)

- **Idea:** axioms on solution concepts. Narrow bracketing (unrelated games played separately) plus mild conditions forces Nash equilibrium, **logit** QRE, or "statistic response equilibria" that allow non-expected utility.
- **For us:** an axiomatic reason for _why logit_, complementing our Gibbs derivation. Theory; cite in the report.

### 2025-07 — Lanzani, _Dynamic Concern for Misspecification_ (Econometrica 93(4))

- **Idea:** the agent has a set of models and becomes "unsatisfied" with unexplained evidence at an endogenous speed. The endogenous concern produces behaviour cycles. B-row with dynamics.

### 2025-07 — Shukla, Subramanian, Zhao, Jain, _Generalized QRE: Existence and Efficient Learning_ (arXiv 2507.09928)

- **Idea:** each player maximises a smooth, regularised utility, which generalises QRE. Characterised by a variational inequality, so verification takes polynomial time.
- **Learning:** decentralised no-regret smoothed Frank–Wolfe with bandit gradient estimates; finite-time guarantees under uniqueness, using generalised Nash gaps.
- **Experiments:** high-rank, large-action and multiplayer general-sum games (the same benchmark family CQRE later uses).
- **For us:** the general version of our Gibbs proposition (any convex C). Pairs with SE-OB.

### 2025-05 — Compte, _Endogenous Barriers to Learning_ (arXiv 2306.16904 v2)

- **Idea:** raise logit precision β from 0 in small steps, keeping play at a locally stable QRE. The **limit precision** is the largest β before the logit-response dynamic becomes unstable, and the **limit QRE** is play there. Precision is no longer a free parameter.
- **Results:**
  - Centipede: limit β ≈ 0.3, mode at date 42 for their parameters.
  - Traveler's dilemma: the barrier falls with the penalty.
  - 11–20 game: about 70% of the mass on 17–19, mode 18, which fits the data better than Nash.
  - First-price auctions: close to Nash.
  - All-pay auctions: best responses cycle.
- **For us:** **low effort and very close to our code.** Our QRE path follower and stability analysis already give the ingredients. In the stag hunt, does the barrier sit at the fold λ\*?

### 2025-05 — Zhu, Lin, _Constant-Memory Strategies in Stochastic Games: Best Responses and Equilibria_ (arXiv 2505.07008; code on GitHub)

- **Idea:** strategies are maps from the last m periods of history to actions. For any finite m, a Nash equilibrium in (possibly mixed) constant-memory strategies exists. They compute best responses with RL.
- **For us:** Π-row alongside our automata enumeration (finite recall versus finite automata).

### 2025-02 — Hansen, Miao, Xing, _Robust Inattentive Discrete Choice_ (PNAS 122(6))

- **Model:** Shannon RI plus ambiguity about the prior, as a max–min with a KL penalty θ on prior distortions; θ → ∞ gives standard RI.
- **Solution:**
  - The worst-case prior exponentially tilts the baseline prior toward low-payoff states.
  - The choice rule is ∝ q(a)·e^{u/λ}, with consideration-set slackness conditions.
  - Solved by a generalised Arimoto–Blahut block descent.
- **Examples:**
  - Finding the good option: robustness can _enlarge_ the consideration set.
  - Three options and two states: ambiguity aversion and risk aversion move choices differently.
- **For us:** **low–mid effort.** Our Blahut–Arimoto solver plus one tilting step. It adds a B-type distortion to the C-type cost; rerun the safe-option experiment with θ.

### 2025 — Mudekereza, _Aggregate Efficiency in Games_ (arXiv 2501.13019)

- **Idea:** in large population games, decentralised information aggregation generically corrects individual biases, so boundedly rational populations can behave as if fully rational. Network formation or platforms can select pathological environments that exploit the biases. Uses sampling equilibria with misspecification.

### 2025 — Jia, Yuan, Pan, McNamara, Chen, _LLM Strategic Reasoning: Agentic Study through Behavioral Game Theory_ (arXiv 2502.20432)

- Fits CH/quantal-CH style models (reasoning level k, weighted lower-level beliefs, stochastic response) to LLM play, separating reasoning depth from context effects. Estimation (E) on machine agents (report extension 8).

### 2024-12 — Oprea, _Decisions under Risk Are Decisions under Complexity_ (AER 114(12))

- **Experiment:** riskless "mirror" versions of lotteries reproduce probability weighting and loss-aversion patterns, so much of these "risk preferences" may be complexity-driven mistakes. Wakker (2025) disputes the interpretation.
- **For us:** evidence that a complexity cost (C) can mimic preference-based explanations; motivates complexity costs.

### 2024-11 — Gabaix, Graeber, _The Complexity of Economic Decisions_ (NBER w33109)

- **Model:** the mind as a production economy. A task's complexity is the inverse total factor productivity of thinking about it. It rises with the number of importance-weighted components and falls when one or a few components dominate the optimal action. Higher complexity gives larger errors and attenuation to parameters.
- **Experiments:** perceived complexity, attenuation and errors confirm the predictions; applications to consumption, taxes, forecasting and discrete choice.
- **For us:** a structural C (complexity) that could replace entropy as a precision cost.

### 2024 — Sun, Liu, Kumar, Shahrampour, _Linear Convergence of Independent NPG in Games with Entropy Regularization_ (IEEE Control Systems Letters 8)

- With enough entropy regularisation, independent natural policy gradient converges **linearly** to QRE in general games (cooperative, potential, matrix), with Markov-game experiments.
- **For us:** strengthens our "learning → QRE" proposition. Low effort: add NPG next to Boltzmann Q-learning and compare rates.

### 2024 — Cen, Wei, Chi, _Fast Policy Extragradient Methods for Competitive Games with Entropy Regularization_ (JMLR 25)

- Extragradient multiplicative updates with last-iterate linear convergence to QRE in zero-sum matrix and Markov games. Same use as above; also gives a fast QRE solver.

### 2023 — Danenberg, Spiegler, _Representative Sampling Equilibrium_ (CEPR DP 18185)

- **Idea:** agents evaluate actions from samples of the equilibrium distribution, with the number of observations about an action **proportional to its usage**. So rarely played actions are judged more noisily, an endogenous-noise effect.
- **For us:** B-row; contrast with Osawa's SLE (fixed sample size).

### 2023 — Denti, Ravid, _Robust Predictions in Games with Rational Inattention_ (arXiv 2306.09964)

- **Idea:** predictions that hold whatever information technology players use. RI lowers welfare compared with fixed information and constrains behaviour; vanishing-cost limits recover complete-information Nash.

### 2023 — Fujimoto, Ariu, Abe, _Memory Asymmetry Creates Heteroclinic Orbits to Nash Equilibrium in Learning in Zero-Sum Games_ (arXiv 2305.13619; code on GitHub)

- **Results:** without memory, learning cycles around Nash; with equal memory it diverges; with **asymmetric memory** it converges along heteroclinic orbits.
- **For us:** Π (memory) meets S (dynamics); complements our fictitious-play cycling result.

---

## 3. Earlier work

- **Denti (2023, Theoretical Economics)**, _Unrestricted Information Acquisition._ Players can learn about the state _and about each other's information_. RI then admits a sharp logit characterisation and a new reason to select risk-dominant equilibria. (Verified via the journal page.)
- **Enke & Graeber (2023, QJE)**, _Cognitive Uncertainty._ Measures subjects' uncertainty about their own optimal action. A Bayesian "noisy cognition" model predicts compression toward defaults across belief, choice and risk tasks.
- **Fudenberg, Lanzani & Strack (2021, Econometrica)**, _Limit Points of Endogenous Misspecified Learning._ Characterises which actions can be long-run limits of misspecified Bayesian learning; the precursor of Berk–Nash rationalizability.
- **Heidhues, Kőszegi & Strack (2018, Econometrica)**, _Unrealistic Expectations and Misguided Learning._ An overconfident agent learning a fundamental is driven into a self-defeating spiral. A classic single-agent misspecification example, cousin of our Berk–Nash experiment.
- **Frick, Iijima & Ishii (2020, Econometrica)**, _Misinterpreting Others and the Fragility of Social Learning._ Small misspecification about others' types can break social learning.
- **Hébert & Woodford (2021, AER)**, _Neighborhood-Based Information Costs._ Replaces mutual information with costs that make nearby states hard to distinguish; changes RI predictions.
- **Caplin, Dean & Leahy (2022, JPE)**, _Rationally Inattentive Behavior: Characterizing and Generalizing Shannon Entropy._ Axioms for Shannon costs and the generalised class beyond them.
- **Friedman (2020, GEB)**, _Endogenous Quantal Response Equilibrium._ Precision chosen at a cost, in the same spirit as Compte (2025) and our "endogenous bounds" thread.
- **Goeree, Louis & Zhang (2018, Economic Journal)**, _Noisy Introspection in the 11–20 Game._ Shows that the 11–20 game cannot cleanly identify levels; useful with satisficing equilibrium's 11–20 analysis.
- **Fudenberg & Liang (2019, AER)**, _Predicting and Understanding Initial Play._ Machine learning on many games beats level-k/CH/QRE and points to which features they miss.
- **Feng, Ho & Tang (2022/2024)**, _Rationality-Robust Information Design: Bayesian Persuasion under Quantal Response._ Designing signals for a receiver who responds quantally with unknown precision. A 2026 sequel shows censorship stays optimal under several robustness criteria.
- **Osborne & Rubinstein (2003, GEB)**, _Sampling Equilibrium, with an Application to Strategic Voting._ The base of Osawa (2026) and Danenberg–Spiegler; the 1998 sampling paper is already in our bib.

---

## 4. Patterns across the recent work

1. **Regularised equilibrium as the common language.** GQRE, SE-OB, thermal games, EvoQRE, NPG/extragradient and CQRE all write bounded rationality as _utility minus a convex cost_. This is our Gibbs proposition generalised beyond entropy (report extension 5), and the field is moving there.
2. **Composition of noise sources.** Sampling + logit (Osawa), RI + level-k (Spurlino), RI + robustness (Hansen–Miao–Xing), network sampling + CH (Ebrahimi et al.). This is exactly our "combine rows" claim, and several papers now do it.
3. **Set-valued and non-convergent predictions under misspecification.** Berk–Nash rationalizability, stochastic stability, dynamic concern: the field is dropping the assumption that learning converges.
4. **Endogenous precision.** Compte's limit QRE ties precision to stability, which is close to our fold analysis.
5. **Identification and estimation on machine agents.** QRE/CH fits to LLM play are a growing applied strand, with fragile results (prompt sensitivity, in-sample fits).

---
