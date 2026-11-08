# Speaker notes: Mathematical Models of Bounded Rationality

Target length: about 29 minutes of talk, with the rest left for questions.

## Before you present

1. **Recompile from the .tex.** The PDF you uploaded does not match the .tex. The PDF's reference slide lists entries that the .tex never cites (Abreu & Rubinstein 1988, Neyman 1985, Gigerenzer & Brighton 2009, Simon 1972, and others). Some citations in the PDF slides are missing from the .tex too (for example Selten 1975 and Crawford 2013). Recompile, then check that the reference slide matches the citations on the slides.
2. **Fill in the dates** on the milestones slide, or delete them, once the course schedule is confirmed.
3. **Check the flagged claims** marked ⚠ below. These are the statements I could not fully verify.
4. **The report** is a separate submission, due a couple of days before the talk. The notes do not cover it.

## Glossary (plain-language definitions of the terms on the slides)

- **Nash equilibrium:** a set of strategies where no player gains by changing their own strategy, given what the others do.
- **Expected utility:** a way to score a risky choice by averaging the value of each outcome, weighted by its probability.
- **Satisficing:** choosing the first option that is "good enough" rather than searching for the best one.
- **Aspiration level:** the "good enough" threshold used in satisficing.
- **Reservation value:** the threshold in a search problem. Accept the first offer at or above it. The optimal threshold is where the expected gain from one more draw equals its cost.
- **Mutual information I(θ;s):** how much a signal s tells you about the unknown θ. Measured in nats, where a higher value means more information.
- **Rational inattention:** the idea that attention is costly, so an agent chooses how much information to gather under a limit on information.
- **Entropy H(σ):** a measure of how spread out a probability distribution is. A uniform distribution has the highest entropy.
- **Logit (softmax) rule:** the probability of choosing option a is proportional to exp(λ·value of a). Higher-value options are more likely, but no option gets probability zero.
- **Automaton (in repeated games):** a strategy written as a small machine with a finite number of states. The number of states is its complexity.
- **Tit-for-tat:** cooperate on the first move, then copy the opponent's last move.
- **Limit average payoff:** the average payoff per round over a long, repeated game, taken in the limit as the number of rounds grows.
- **Level-k / cognitive hierarchy:** players reason in levels. A level-k player best-responds to players at lower levels, who are assumed to reason less.
- **Poisson distribution:** a probability distribution over counts, here used for how many reasoning steps players take. The parameter τ is the mean.
- **Quantal response equilibrium (QRE):** an equilibrium where each player responds to others with noisy, probabilistic best responses, not perfect best responses. λ measures how precise the responses are. Higher λ means closer to perfect best response.
- **Fixed point:** a value that a map sends back to itself. Brouwer's theorem guarantees one exists for certain continuous maps on a compact convex set.
- **Multiplicity:** having more than one equilibrium.
- **Homotopy / continuation:** tracking a solution as a parameter (here λ) changes gradually.
- **Jensen's inequality:** for a concave function f, f(average) ≥ average of f. It is used in the rational inattention proof.
- **Rate-distortion theory:** the study of how much information is needed to describe a source to within a given error.
- **MSE (mean squared error):** the average of the squared difference between an estimate and the true value.
- **Shrinkage:** pulling an estimate toward a central value. A biased but shrunk estimate can have lower MSE than an unbiased one.
- **Take-the-Best:** a simple heuristic that looks at cues in order of importance and stops at the first one that separates the two options.

---

## Slide-by-slide notes

### 1. Title (0:00, about 0.5 min)
Introduce the topic and the course (CP270). Say the talk has two parts: a literature survey of bounded rationality, then two basic problems that the project builds on.

### 2. Plan (0:30, about 1 min)
Walk through the six parts. Say that the last two parts cover the project.

### 3. Opening exercise (1:00, about 1.5 min)
Ask the room to pick a number from 0 to 100, closest to two-thirds of the average. Ask for a show of hands on rough ranges, such as below 10, 10 to 30, and above 30. Keep it light.
- Nash prediction: every player reasons that others will reason the same way, which pushes everyone toward 0. Iterated elimination of dominated strategies leads to 0.
- Observed: in experiments, choices are far from 0. The paper is Nagel (1995).
- ⚠ **Check:** the slide says the median is "well above the equilibrium." Look up the exact figures in Nagel (1995) before you quote a number.

### 4. The classical benchmark (1:30, about 1.5 min)
Two results. Expected utility (von Neumann–Morgenstern 1944): if preferences satisfy certain axioms, they can be represented by an expected utility function. Nash (1951): every finite game has a mixed-strategy equilibrium.
Then name the implicit assumptions: computation is free, information is complete, and beliefs about others are correct. Say that each bounded model relaxes one of these.

### 5. Where the benchmark breaks: Allais (2:30, about 1 min)
Show the two choice pairs. Explain that expected utility forces the same answer on both pairs, because both reduce to the same inequality. Many people pick A over B and D over C, which breaks the consistency expected utility requires.
Key point: the problem is with preferences, not with computation. People are not failing to compute; their choices are inconsistent with the axioms.

### 6. Simon: model the decision process (3:30, about 1.5 min)
Substantive rationality: solve the problem exactly. Procedural rationality (Simon 1955, 1956): treat the choice procedure as a decision problem with limits on information, time and computation.
Satisficing: stop at the first option above an aspiration level. Radner (1975) is an early formal treatment.
Message to land: model the process, not just the output.

### 7. What counts as a bounded-rationality model (5:00, about 0.5 min)
Two categories. Irrationality: a systematic violation of an axiom. Bounded rationality: optimization under an explicit constraint or cost.
Working criterion: a model qualifies if it specifies an optimization problem with a constraint or cost, and behaviour is its solution. Adding noise without a constraint does not qualify.
This criterion is used to judge the logit model later.

### 8. A unifying template (5:30, about 1 min)
The classical agent maximizes expected utility over a set of decision rules. Each bounded model does one of three things:
1. Shrink the set of feasible rules (for example, automata with at most n states).
2. Subtract a cost for information, computation, or memory.
3. Change the solution concept, replacing best response with a noisy or depth-limited one.
Ask the room which of the three the logit model uses. (Answer: 2, since the entropy term is a cost of precision.)

### 9. Taxonomy of constraints (6:30, about 1 min)
Six constraints: search, information, memory/computation, cognitive depth, sample, and noise. Each has representative papers.
Say that the rest of the talk moves through this table. The noise and depth rows are the ones the project focuses on.

### 10. Literature map (7:30, about 1.5 min)
Four stages:
1. Simon's program, 1955–1975: satisficing and procedural rationality.
2. Probabilistic choice, 1951–1995: random utility, logit form, and the quantal response equilibrium.
3. Behavioural and cognitive models, 1979–2004: prospect theory, heuristics, automata, rational inattention, level-k, and cognitive hierarchy.
4. Synthesis, 2001 onward: structural estimation, costly computation, and surveys.
⚠ **Check:** the "1955–1975" and "1979–2004" date ranges are approximate groupings. Say so if asked, rather than presenting them as exact.

### 11. Rubinstein's book as a reference point (9:00, about 0.5 min)
Rubinstein (1998) organizes the field by asking what is being changed: the consistency condition, the information structure, computation, or cost. Treat the book as a map of the literature.
⚠ **Check before saying this aloud:** the slide says Chapters 7 and 8 are the "direct precursors" of QRE and cognitive hierarchy. I could not verify that claim against the book. Soften it to "related to" unless you have checked it.

### 12. Search: optimal reservation value (9:30, about 1 min)
Setup: draws come from the same distribution, each costs c, and you cannot go back to earlier draws.
Result: the optimal rule is to accept the first draw above a threshold r, where r is defined by E[(X − r)+] = c. The positive part (X − r)+ means "the amount by which X exceeds r, or zero if it doesn't."
Uniform example: for X uniform on [0,1], the threshold is r = 1 − √(2c).
Message: a "good enough" aspiration is not a heuristic here. It is exactly optimal. The bounded part is that the agent must know the distribution F.

### 13. Information: rational inattention, Gaussian case (10:30, about 1 min)
Setup: the state θ is Gaussian. The agent can buy information, measured in mutual information, up to a limit κ.
Result: the lowest achievable squared error is σ²·e^(−2κ). Doubling information cuts the error exponentially.
⚠ **Check:** the proof on the slide is a sketch. If you are asked for detail, the argument is: the entropy of θ given the signal is at most the entropy of a Gaussian with variance equal to the error (by Jensen). Mutual information is the drop in entropy, so the error is bounded below.
Mention Sims (2003) as the source of the framework in macroeconomics.

### 14. Information: entropy cost gives the logit rule (11:30, about 1 min)
Gibbs variational principle: maximizing expected value plus an entropy bonus, weighted by 1/λ, gives a unique answer. That answer is the logit rule: probability proportional to exp(λ·value).
Link: Matějka and McKay (2015) show that rational inattention with a uniform prior produces the logit form.
Message: logit is derived from an optimization problem with a cost, so it passes the working criterion from slide 7. It is not an arbitrary noise term.

### 15. Automata: complexity limits cooperation (12:30, about 1 min)
Rubinstein (1986): strategies in a repeated game are small machines. Complexity is the number of states.
Example: in the Prisoner's Dilemma, tit-for-tat earns 3 per round against itself. Against always-defect, tit-for-tat's limit average is 1, and so is always-defect's.
⚠ **Check:** this example does not show the complexity effect by itself. The equilibrium claim comes from comparing payoffs: deviating to always-defect gives at most 1 per round, against 3 from cooperating. The complexity result is the lesson: small automata can sustain cooperation when complexity is costly. Say the example shows the equilibrium, and the complexity cost is what the paper adds.

### 16. Sparse attention (13:30, about 0.5 min)
Gabaix (2014): the agent attends only to some variables and uses defaults for the rest.
Two-variable example: attending to a variable is worth it only if its cost is less than its variance. Low-variance variables are ignored.

### 17. Estimation: shrinkage and heuristics (14:00, about 1 min)
MSE splits into squared bias plus variance. Shrinking an estimate toward zero adds a little bias but cuts variance by more, so the optimal shrunk estimate beats the unbiased one.
Take-the-Best (Gigerenzer and Goldstein 1996): check cues in order and stop at the first that separates the options. Accuracy depends on the environment; that is "ecological rationality."

### 18. The basic problems (15:00, about 0.5 min)
Preview the two problems. Problem 1: the cognitive hierarchy prediction in the 2/3 game. Problem 2: symmetric QRE in the stag hunt. Each question is stated in given / find / question form. Say that both compare a bounded model with the classical benchmark.

### 19. Cognitive hierarchy (CH) (15:30, about 1 min)
Players come in levels 0, 1, 2, and so on. The share of each level follows a Poisson distribution with mean τ. A level-k player best-responds to the lower levels, with beliefs normalized over those lower levels.
Key difference from QRE: beliefs are truncated, and others are assumed to reason less.

### 20. Worked example: the 2/3-of-average game (16:30, about 1.5 min)
Level 0 is uniform, so its average is 50. Level 1 believes everyone is at level 0, so it picks 2/3 of 50 = 33.3. Level 2 mixes levels 0 and 1, and so on.
With τ = 1.5, the predicted choices fall toward about 22.4, and the population average is about 33.5.
Message: with finite τ, the prediction stays interior and does not reach 0.
I checked these numbers numerically before the talk. Say so if asked; do not say you derived them from the paper unless you have.

### 21. Logit QRE (18:00, about 1 min)
Define the logit response: each option's probability is proportional to exp(λ·expected payoff). A logit QRE is a fixed point where everyone's response matches the others' behaviour.
Existence comes from Brouwer's fixed-point theorem. Limits: at λ → 0, play is uniform (random). At λ → ∞, the limit points are Nash equilibria. McKelvey and Palfrey (1995) prove these.

### 22. Basic problem 2: stag hunt (19:00, about 1 min)
Payoffs: both pick A gives 4 each; both pick B gives 3 each; mismatch gives 0 to the A player and 3 to the B player.
Nash equilibria: (A,A), (B,B), and a mixed one where the opponent plays A with probability 3/4.
Symmetric reduction: if p is the probability the opponent plays A, then the payoff to A is 4p and to B is 3. Setting the logit probability equal to p gives logit(p) = λ(4p − 3). Use the plot to show the two curves: the logit curve and the straight line. Each crossing is an equilibrium.

### 23. Stag hunt: multiplicity (20:00, about 1.5 min)
Count the crossings. Below λ* ≈ 3.59 there is one symmetric QRE, below p = 1/2. Above λ* there are three.
Sketch: the function h is convex on one side of 1/2 and concave on the other. That limits the number of roots. The threshold comes from a tangency condition, and it is numerical.
Check at λ = 4: p ≈ 6×10⁻⁶, 0.867, and 0.972. The middle one is close to 3/4.
Asymptotics: the middle equilibrium approaches 3/4 at rate ln3/(4λ). This is a leading-order approximation.
Say clearly that λ* is numerical, and a rigorous enclosure is an open question.

### 24. QRE versus CH: same prediction, different mechanism (21:30, about 1 min)
Both models can give an interior prediction in the 2/3 game. The difference is in the mechanism. QRE gives a smooth distribution of choices. Noiseless CH gives a few atoms at the level values.
Message: averages may not separate the two models. Individual-level data might. This sets up the project's central question.

### 25. Open questions (22:30, about 1 min)
Six questions. Name two or three as the ones the project addresses: the threshold, asymmetric equilibria, and distinguishability. The others are context.

### 26. Project: reproduce, verify, extend (23:30, about 0.5 min)
Reproduce: the CH table and the QRE branches. Verify: the threshold, the asymptotic rate, and the reservation-value formula. Extend: asymmetric branches, heterogeneous precision, and fitting to data.
Say that data availability is not yet confirmed. The fallback is a simulation comparison.

### 27. Papers to implement and verify (24:00, about 1 min)
Each row names a paper, the claim to check, and the method. The aim is a pass or fail against a published number or formula. Say which two you will do first.

### 28. Extensions (25:00, about 1 min)
Three types, one or two in each: a new formulation (for example, heterogeneous precision, or a hybrid of depth and noise), math analysis (for example, a rigorous enclosure of λ*), and simulation (for example, whether simulated QRE and CH data can be separated by likelihood).
Say that the project will include at least one extension from each category if time allows. ⚠ That is a plan, not a result yet.

### 29. Milestones and deliverables (26:00, about 0.5 min)
Six milestones, in order, ending with the final write-up. Mention the dates are to be confirmed, if they have not been filled in.

### 30. Summary (26:30, about 0.5 min)
Five points. Close on the central open question: can QRE and CH be distinguished from individual data?

### 31. Questions (27:00 onward)
Pause for questions.

### 32. References
Only use this for backup. If someone asks about a source, the reference slide has the full details.

---

## Likely questions, with short answers

**"Why is the stag hunt the basic problem and not the 2/3 game?"**
The 2/3 game is the main experiment that motivates the field. The stag hunt is a 2×2 game where the equations are exact enough to show the multiplicity threshold.

**"Is λ* really 3.59?"**
It is a numerical solution of the tangency equations. I checked it numerically. A rigorous bound is an open question on the list.

**"Why does logit come from rational inattention?"**
Matějka and McKay (2015): with a uniform prior over the states, the optimal information choice gives a multinomial logit. The entropy term in the optimization is the information cost.

**"How is CH different from QRE?"**
CH assumes players reason in levels and believe others reason less. QRE assumes everyone plays noisily but with correct beliefs. Both can give an interior prediction, which is why the individual-level test matters.

**"Are these models just curve fitting?"**
Slide 7's criterion is the answer: each model specifies an optimization problem with a constraint or cost. Fitting is the project's last step, not the foundation.

**"What if the data is not available?"**
Fall back to simulated individual data, and test whether the two models can be separated by likelihood.

**"What have you not verified?"**
The Rubinstein chapter mapping, the exact Nagel figures, and the rigorous bound on λ*. Say so directly.
