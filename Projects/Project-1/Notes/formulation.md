# A general formulation of bounded rationality

The aim is to set up **one** optimisation-and-equilibrium problem, show that classical rationality is a special case, and show that each model in the literature (QRE, rational inattention, level-k/CH, automata, satisficing, misspecified beliefs, fictitious play) is obtained by a specific choice of a few ingredients.

---

## 1. Primitives

A **(Bayesian) normal-form game**

$$\Gamma = \bigl(N,\ \Omega,\ p,\ (A_i)_{i\in N},\ (u_i)_{i\in N}\bigr)$$

- $N=\{1,\dots,n\}$: agents. A single-agent decision problem is the case $n=1$.
- $\Omega$: finite set of states, with prior $p\in\Delta(\Omega)$. Complete information is the case $|\Omega|=1$.
- $A_i$: finite action set of agent $i$; $A=\prod_i A_i$.
- $u_i : A\times\Omega\to\mathbb R$: payoff of agent $i$.

**Policies.** Agent $i$ chooses a _policy_, a rule from what it could know to a mixed action:

$$\pi_i \in \mathcal P_i := \{\pi_i : \Omega \to \Delta(A_i)\}.$$

If the agent does not observe $\omega$, it can only use constant rules. Write $\pi=(\pi_1,\dots,\pi_n)$ and $\pi_{-i}$ for the others.

**Expected payoff.**

$$U_i(\pi_i,\pi_{-i}) = \mathbb E_{\omega\sim p}\ \mathbb E_{a\sim\pi(\omega)}\bigl[u_i(a,\omega)\bigr].$$

For complete information this is the usual $\sigma_i^\top M_i\,\sigma_{-i}$-type bilinear form.

---

## 2. The classical benchmark

$\pi^*$ is a **Nash equilibrium** if for every $i$

$$\pi^*_i \in \arg\max_{\pi_i\in\mathcal P_i} U_i(\pi_i,\pi^*_{-i}).$$

This silently assumes three things:

|      | Assumption        | Meaning                                                    |
| ---- | ----------------- | ---------------------------------------------------------- |
| (A1) | Feasibility       | every rule in $\mathcal P_i$ is available to the agent     |
| (A2) | Free deliberation | choosing and acquiring information costs nothing           |
| (A3) | Correct beliefs   | the agent evaluates its rule against the _true_ $\pi_{-i}$ |

Bounded rationality = relaxing one or more of (A1)–(A3) **in an explicit, stated way**.

---

## 3. The bounded-rational agent: a triple $(\Pi_i, C_i, B_i)$

Each agent is described by three ingredients, one per assumption:

1. **Feasible set** $\Pi_i\subseteq\mathcal P_i$ (relaxes A1). Example: rules implementable by an automaton with at most $k$ states.
2. **Cost** $C_i:\Pi_i\to[0,\infty]$ (relaxes A2). Example: information cost, precision cost, number of states.
3. **Belief operator** $B_i$ (relaxes A3): maps the actual situation to the opponent model $\beta_i$ that agent $i$ optimises against. Classical: $B_i(\pi)=\pi_{-i}$.

**Agent's problem.** Given a belief $\beta_i$,

$$J_i(\pi_i;\beta_i) = U_i(\pi_i,\beta_i) - C_i(\pi_i),\qquad R_i(\beta_i) = \arg\max_{\pi_i\in\Pi_i} J_i(\pi_i;\beta_i).$$

$R_i$ is the **(bounded) response correspondence**.

**Static solution concept.** A profile $\pi^*$ is a **bounded-rational equilibrium** if

$$\pi^*_i \in R_i\bigl(B_i(\pi^*)\bigr)\qquad\text{for all } i.$$

**Dynamic solution concept.** With a history $h^t$ of past play, beliefs come from data and play evolves as

$$\pi_i^{t+1}\in R_i\bigl(B_i(h^t)\bigr).$$

Then the object of study is the limit behaviour (rest points, cycles) rather than a fixed point.

**Classical rationality is the triple $(\mathcal P_i,\ 0,\ \pi\mapsto\pi_{-i})$.** Every model below is a different triple.

**Existence (sketch).** If each $\Pi_i$ is nonempty, convex and compact, $J_i$ is continuous and quasi-concave in $\pi_i$, and $B_i$ is continuous, then $\pi\mapsto\prod_i R_i(B_i(\pi))$ has a fixed point by Kakutani's theorem. Strictly concave costs (e.g. entropy) make $R_i$ single-valued and continuous, so Brouwer's theorem suffices.

---

## 4. Realisations

| Model                  | $\Pi_i$ (A1)           | $C_i$ (A2)                                                | $B_i$ (A3)                           | Solution        |
| ---------------------- | ---------------------- | --------------------------------------------------------- | ------------------------------------ | --------------- |
| Nash                   | all                    | $0$                                                       | true $\pi_{-i}$                      | fixed point     |
| Logit QRE              | all                    | $\tfrac1\lambda\mathrm{KL}(\pi_i\,\Vert\,\text{uniform})$ | true                                 | fixed point     |
| Rational inattention   | all (state-dependent)  | $\mu\, I(\omega;a)$                                       | true                                 | optimum ($n=1$) |
| Level-$k$ / CH         | all                    | $0$                                                       | lower levels                         | recursion       |
| Quantal CH             | all                    | entropy                                                   | lower levels                         | recursion       |
| Automata               | $\le k$-state machines | $\varepsilon\cdot\#\text{states}$                         | true                                 | fixed point     |
| Satisficing / search   | stopping rules         | $c$ per draw                                              | true $F$                             | optimum ($n=1$) |
| Berk–Nash              | all                    | $0$                                                       | best-fitting model in a wrong family | fixed point     |
| Fictitious play        | all                    | $0$                                                       | empirical frequencies of $h^t$       | dynamics        |
| Smooth fictitious play | all                    | entropy                                                   | empirical frequencies                | dynamics        |

Each row is worked out below.

### 4.1 Precision cost → logit QRE

Complete information. Take

$$C_i(\pi_i) = \tfrac1\lambda\,\mathrm{KL}(\pi_i\,\Vert\,\text{unif}) = \tfrac1\lambda\bigl(\log|A_i| - H(\pi_i)\bigr)\ \ge 0 .$$

Exact optimisation is free only as $\lambda\to\infty$; low $\lambda$ makes precise (low-entropy) choices expensive.

**Response (Gibbs variational principle).** For a payoff vector $v\in\mathbb R^{|A_i|}$,

$$\arg\max_{\sigma\in\Delta(A_i)}\ \sigma\cdot v - \tfrac1\lambda\mathrm{KL}(\sigma\Vert\text{unif}) = \operatorname{softmax}(\lambda v).$$

Proof: the objective equals $\tfrac1\lambda\log\sum_j e^{\lambda v_j} - \tfrac1\lambda\mathrm{KL}(\sigma\,\Vert\,\operatorname{softmax}(\lambda v))$ plus a constant, and KL is minimised (to $0$) only at $\sigma=\operatorname{softmax}(\lambda v)$.

**Equilibrium.** With true beliefs, the fixed point is $\sigma_i=\operatorname{softmax}(\lambda\,u_i(\sigma_{-i}))$: the logit QRE (McKelvey and Palfrey 1995). Limits: $\lambda\to0$ gives uniform play; $\lambda\to\infty$ gives Nash.

**Example: stag hunt.** Actions S(tag), H(are). $u(S,S)=4$, $u(S,H)=0$, $u(H,\cdot)=3$.
Nash equilibria: (S,S), (H,H), and mixed with $P(S)=3/4$.
With $p=P(S)$ for both players, $u(S)=4p$ and $u(H)=3$, so a symmetric QRE solves

$$h(p,\lambda)=\log\frac{p}{1-p}-\lambda(4p-3)=0.$$

- For every $\lambda>0$ there is exactly one root with $p<1/2$ (hare-leaning).
- Two more roots appear at $(\lambda^*,p^*)$ where $h=\partial_p h=0$, i.e. $4\lambda^*p^*(1-p^*)=1$. Numerically $\lambda^*\approx3.59$, $p^*\approx0.92$.
- So cooperation (S,S) is only "available" as an equilibrium to agents precise enough, $\lambda>\lambda^*$.

### 4.2 Information cost → rational inattention

Single agent, $|\Omega|>1$, the agent may condition on $\omega$ but pays for information:

$$C(\pi) = \mu\, I(\omega;a) = \mu\sum_{\omega,a}p(\omega)\pi(a\mid\omega)\log\frac{\pi(a\mid\omega)}{q(a)},\qquad q(a)=\sum_\omega p(\omega)\pi(a\mid\omega).$$

**Response** (Matějka and McKay 2015): $\ \pi(a\mid\omega) = \dfrac{q(a)\,e^{u(a,\omega)/\mu}}{\sum_b q(b)\,e^{u(b,\omega)/\mu}}$.

This is §4.1 state by state, with the uniform reference replaced by the agent's own unconditional choice frequencies $q$. If $q$ is uniform it **is** logit with $\lambda=1/\mu$; otherwise some actions get $q(a)=0$ and are never considered.

**Example.** Two equally likely states; actions $R_1,R_2$ pay $1$ in their own state and $0$ otherwise; a safe action $S$ pays $s$ always.

- Cheap information: learn the state, play the matching $R_i$, never $S$.
- Expensive information: learn nothing. Then $S$ (worth $s$) beats a blind $R_i$ (worth $1/2$) iff $s>1/2$.
- Comparing the two corner solutions, $S$ is used iff $e^{s/\mu} > \tfrac12\bigl(e^{1/\mu}+1\bigr)$. For $s=0.6$ this gives $\mu^*\approx1.22$; the switch is all-or-nothing.
- Logit always gives $S$ positive probability (about $1/3$ at $\mu^*$).

### 4.3 Belief operator → level-$k$ and cognitive hierarchy

Agents have a type $k\in\{0,1,2,\dots\}$, with level-0 play $\pi_0$ given (e.g. uniform). Costs are zero and feasible sets are full; only beliefs change:

- **Level-$k$:** $B_k = \pi_{k-1}$.
- **CH:** $B_k = \dfrac{\sum_{h<k} f(h)\,\pi_h}{\sum_{h<k} f(h)}$, with $f(h)=e^{-\tau}\tau^h/h!$.

Then $\pi_k\in R(B_k)$. This is a **recursion**, not a fixed point: beliefs are wrong because each type underestimates others. Adding the entropy cost of §4.1 gives _quantal_ CH.

**Example: $\tfrac23$-beauty contest** (large population, payoff $-(x-\tfrac23\bar x)^2$). The best response to a belief with mean $m$ is $x=\tfrac23 m$.

- Level-$k$: $x_k = 50\,(\tfrac23)^k = 33.3,\ 22.2,\ 14.8,\dots$
- CH: level 1 gives $33.3$. Level 2 believes in a mix of levels 0 and 1, with mean $\dfrac{f(0)\cdot50+f(1)\cdot33.3}{f(0)+f(1)}=\dfrac{50+33.3\,\tau}{1+\tau}$, so $x_2=\tfrac23\cdot\dfrac{50+33.3\tau}{1+\tau}$. At $\tau=1.5$ this is $\tfrac23\cdot40=26.7$, not $22.2$.

### 4.4 Feasible set → finite automata

Infinitely repeated game with limit-average payoffs. $\Pi_i$ = strategies implemented by finite automata (states, an output action per state, transitions on the opponent's action). Cost $C_i = \varepsilon\cdot(\#\text{states})$, with $\varepsilon$ small, so complexity only breaks ties (Rubinstein 1986).

**Example: prisoner's dilemma**, $u(C,C)=3$, $u(D,C)=5$, $u(C,D)=0$, $u(D,D)=1$.

- Grim trigger (2 states: _cooperate_, _punish forever_) against itself gives $3$ per round, and is a Nash equilibrium without costs.
- With state costs it is not. On the path the _punish_ state is never visited, so each player can drop it and switch to ALLC (1 state). This gives the same payoff at lower cost.
- Lesson: complexity costs prune threats that are never carried out, which changes the set of equilibrium outcomes. Abreu and Rubinstein (1988) characterise the equilibria.

### 4.5 Search cost → satisficing

Single agent; draws $X_1,X_2,\dots$ i.i.d. from $F$; each draw costs $c$; the agent stops and keeps the current draw. $\Pi$ = stopping rules.

**Optimal rule:** stop at the first $X_t\ge r$, where the reservation value $r$ solves $\mathbb E[(X-r)^+]=c$.

**Example:** $X\sim U[0,1]$ gives $\mathbb E[(X-r)^+]=(1-r)^2/2=c$, so $r=1-\sqrt{2c}$.

Simon's satisficing rule ("stop at the first option above an aspiration level") is therefore _exactly optimal_ once search is costly. The aspiration level is the reservation value.

### 4.6 Belief operator → misspecified models (Berk–Nash)

Agent $i$ has a family of models $\{Q_\theta:\theta\in\Theta_i\}$ of how outcomes depend on its action, which may not contain the truth. Its belief is the best-fitting model given current play:

$$B_i(\pi)=Q_{\theta^*},\qquad \theta^*\in\arg\min_{\theta\in\Theta_i}\ \mathbb E_{\pi}\bigl[\mathrm{KL}(\text{true outcome law}\ \Vert\ Q_\theta)\bigr].$$

A Berk–Nash equilibrium (Esponda and Pouzo 2016) is the fixed point $\pi_i\in R_i(B_i(\pi))$. Cursed equilibrium and analogy-based expectations are special cases of choosing a coarse $\Theta_i$.

### 4.7 Belief operator from data → fictitious play

Dynamic version. Let $h^t=(a^1,\dots,a^t)$ be past play, and

$$B_i(h^t) = \hat\pi^t_{-i} := \frac1t\sum_{s\le t}\delta_{a^s_{-i}}\quad\text{(empirical frequencies of opponents' actions)}.$$

- **Fictitious play** (Brown 1951): $C=0$, so $a_i^{t+1}\in\arg\max U_i(\cdot,\hat\pi^t_{-i})$.
- **Smooth fictitious play:** add the entropy cost of §4.1, so $\sigma_i^{t+1}=\operatorname{softmax}(\lambda\,u_i(\hat\pi^t_{-i}))$.

**Why this is bounded rationality.** The agent treats opponents as a _stationary_ random device and fits their mixed strategy by its empirical frequencies. This is a misspecified model, since opponents are learning too. The agent is also myopic: it does not anticipate how its own play changes the others' behaviour.

**What it converges to.** If empirical frequencies converge, the limit is a Nash equilibrium for FP and a logit QRE for smooth FP. Convergence holds in two-player zero-sum games (Robinson 1951) and in several other classes (e.g. potential games). It can fail: in Shapley's $3\times3$ example play cycles forever.

**Example: matching pennies.** Actual FP play never settles: each player switches action when the other's empirical frequency crosses $1/2$, so play cycles in runs that grow longer over time. Yet the empirical frequencies converge to $(1/2,1/2)$, the mixed Nash equilibrium.

---

## 5. What the formulation buys us

- **One language.** Each model is a triple $(\Pi_i,C_i,B_i)$ plus a solution concept (fixed point, recursion, or dynamics). Comparing models means comparing triples.
- **Composition.** New models come from combining rows:
  - entropy cost + CH beliefs = quantal CH;
  - information cost + a game with true beliefs = rational inattention in games;
  - data-driven beliefs + information cost = attention-limited learning.
- **Open threads in this language:**
  1. _Identification._ Given choice data, which parts of $(C_i,B_i)$ can be recovered? In the stag hunt, best-response CH predicts $P(S)=\tfrac12e^{-\tau}$, the same range $(0,\tfrac12)$ as QRE, so aggregate data cannot separate a cost model from a belief model there.
  2. _Bifurcations._ How does the fixed-point set of $\pi\mapsto R(B(\pi))$ change with the cost parameter (e.g. the fold at $\lambda^*$)?
  3. _Learning foundations._ Which dynamic belief operators $B_i(h^t)$ have CH-like rest points, the way smooth FP has QRE?
  4. _Endogenous bounds._ Let the agent choose its own $\Pi_i$ or $C_i$ subject to a budget (e.g. Alaoui and Penta 2016 for reasoning depth).

## References

- Brown (1951), _Iterative solution of games by fictitious play_; Robinson (1951), _An iterative method of solving a game_, Annals of Mathematics.
- McKelvey and Palfrey (1995), QRE, _Games and Economic Behavior_.
- Matějka and McKay (2015), rational inattention and logit, _American Economic Review_.
- Camerer, Ho and Chong (2004), cognitive hierarchy, _Quarterly Journal of Economics_.
- Rubinstein (1986), finite automata, _Journal of Economic Theory_; Abreu and Rubinstein (1988), _Econometrica_.
- Esponda and Pouzo (2016), Berk–Nash equilibrium, _Econometrica_.
- Alaoui and Penta (2016), endogenous depth of reasoning, _Review of Economic Studies_.
- Fudenberg and Levine (1998), _The Theory of Learning in Games_, MIT Press (fictitious play and smooth fictitious play).
