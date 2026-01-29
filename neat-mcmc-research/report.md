# Feasibility Analysis: Combining NEAT with MCMC Sampling

## Executive Summary

**The proposed NEAT-MCMC hybrid is conceptually innovative but faces significant theoretical challenges that must be addressed for valid Bayesian sampling.** The approach combines ideas from evolutionary computation, neural network adaptation, and MCMC sampling in ways that have partial precedent in the literature, but the specific combination of fitness-based survival selection, Hebbian learning, and architectural evolution would likely produce biased samples unless substantially modified.

**Key finding:** The literature clearly establishes that elitist selection mechanisms (keeping high-likelihood walkers, removing low-likelihood ones) "do not sample the target distribution correctly" -- they produce optimization behavior, not sampling. This is the central theoretical obstacle for the proposed approach.

**However, the underlying intuitions are sound.** Population-based MCMC methods (DE-MC, emcee) demonstrate that information sharing between chains improves sampling efficiency. Neural network proposals (A-NICE-MC, normalizing flows) achieve order-of-magnitude improvements over hand-crafted proposals. Neuroevolution has been successfully combined with tempered MCMC for Bayesian neural network training. The challenge is synthesizing these ideas while preserving the theoretical guarantees that make MCMC valid.

**Recommendation:** Pursue a modified architecture that (1) preserves Metropolis-Hastings acceptance for all moves, (2) implements diminishing adaptation for Hebbian learning, (3) replaces fitness-based survival with proper resampling or removes it entirely, and (4) treats architectural mutations through the lens of reversible-jump MCMC or mixture kernels.

---

## 1. Related Work: What Already Exists

### 1.1 Direct Neuroevolution + MCMC Combinations

The most directly relevant prior work is **Bayesian neuroevolution using distributed swarm optimization and tempered MCMC** (Kapoor, Nukala, Chandra 2022). This method:

- Uses particle swarm optimization (PSO) operators for forming proposals in parallel tempering MCMC
- Maintains detailed balance via standard Metropolis-Hastings acceptance
- Achieves better prediction accuracy than random-walk proposals
- Provides substantial computational speedup over gradient-based proposals

The key insight: evolutionary operators can inform proposals while preserving MCMC validity, as long as M-H acceptance is applied correctly.

### 1.2 Evolutionary MCMC (EMCMC)

Evolutionary MCMC combines population-based techniques with MCMC sampling. The literature reveals critical theoretical constraints:

**What works:**
- Populations of chains exchanging information
- Recombination operators generating proposals from multiple parents
- Mutation operators ensuring irreducibility

**What breaks sampling:**
- Elitist acceptance rules (keeping best, discarding worst)
- Standard individual-level Metropolis with recombination (creates unspecified target)
- Selection strategies borrowed directly from evolutionary computation

The mathematically correct approach uses **coupled acceptance rules** where all children from a recombination event are accepted or rejected together, preserving detailed balance at the population level.

### 1.3 Neural Network MCMC Proposals

Several approaches use neural networks to learn proposal distributions:

| Method | Approach | Results |
|--------|----------|---------|
| A-NICE-MC | Invertible NICE networks, adversarial training | 3-15x better ESS/second than HMC |
| Proposal Entropy Maximization | Gradient-informed networks, entropy objective | >10x improvement over previous neural MCMC |
| Normalizing Flows + MCMC | Continuous normalizing flows for non-local jumps | Excellent multimodal sampling |
| Meta-Learning Proposals | Learn proposals that generalize across models | Fast approximate Gibbs conditionals |

These methods demonstrate that learned proposals substantially outperform hand-crafted ones, but they typically pre-train networks rather than adapting online.

### 1.4 Differential Evolution MCMC (DE-MC)

DE-MC is perhaps the closest existing method to the proposed approach in spirit:

- Population of chains run in parallel
- Proposals constructed from differences between parameter vectors in population
- Simple rule: propose x' = x + gamma * (x_a - x_b) for random chains a, b
- Standard Metropolis acceptance

**Advantages:** Automatically adapts proposal scale and orientation, robust to correlations, 68-500% efficiency relative to optimal Gaussian random walk.

DE-MC succeeds because it uses population information for proposals while preserving M-H acceptance -- no selection pressure on which chains survive.

### 1.5 Adaptive MCMC Theory

Roberts and Rosenthal established the theoretical foundation for adaptive MCMC with two critical conditions:

1. **Diminishing Adaptation:** The amount by which the proposal kernel changes must approach zero as iterations increase:
   ```
   lim_{n->infinity} sup_x ||P_{gamma_{n+1}}(x,.) - P_{gamma_n}(x,.)|| = 0 in probability
   ```

2. **Containment:** All kernels in the adaptation family must be ergodic for the target distribution.

If both conditions hold, ergodic averages converge correctly and satisfy central limit theorems. **Any adaptation (including Hebbian learning) must diminish over time to preserve validity.**

### 1.6 Population-Based Training (PBT)

DeepMind's PBT shares structural similarities with the proposed approach:

- Population of models sharing information
- Poorly performing models replaced with mutated versions of better performers
- Discovers hyperparameter schedules rather than fixed settings

**Critical difference:** PBT is designed for optimization, not sampling. The elitist selection that makes it effective for training would bias MCMC sampling toward high-likelihood regions.

---

## 2. Theoretical Analysis of Proposed Components

### 2.1 Neural Network "Brains" for Proposal Generation

**Assessment: Theoretically sound if implemented correctly.**

Using neural networks to generate proposals is well-established. The network output defines q(x'|x), and standard M-H acceptance:

```
A(x'|x) = min(1, [pi(x') * q(x|x')] / [pi(x) * q(x'|x)])
```

ensures correct sampling regardless of proposal quality. Bad proposals just lead to more rejections.

**Considerations for NEAT-style networks:**
- Must be able to compute q(x'|x) -- the probability density of the proposal
- Stochastic networks (random output given input) require careful density estimation
- Architecture changes create different proposal mechanisms, not just different proposals

### 2.2 Hebbian Learning Based on Likelihood Improvements

**Assessment: Problematic without modification.**

Hebbian learning that strengthens connections when likelihood improves creates an implicit gradient toward high-likelihood regions. This is analogous to reward-modulated plasticity, which in neuroscience produces:

> "Selective reinforcement of associations based on reward" (Neo-Hebbian plasticity literature)

**The problem:** This preferentially explores high-likelihood regions while underexploring low-likelihood tails. In MCMC terms, it's equivalent to elitist selection -- amplifying fit states, diminishing less fit states.

**Potential fixes:**

1. **Diminishing Learning Rate:** Use eta(t) = eta_0 / (1 + t/tau) so Hebbian updates approach zero, satisfying diminishing adaptation.

2. **Symmetric Learning:** Update weights for both improvements AND decreases in likelihood, with different signs. This would learn to propose moves that explore the distribution, not climb it.

3. **Exploration Bonus:** Add "anti-Hebbian" component that weakens connections for repeated moves, encouraging novelty (cf. curiosity-driven exploration in RL).

4. **Learn Proposal Entropy:** Train networks to maximize proposal entropy subject to acceptance rate constraints, following the approach in neural network MCMC literature.

### 2.3 Survival Selection Based on Likelihood and Age

**Assessment: Breaks MCMC validity in current form.**

The literature is explicit:

> "EMCMC algorithms with an elitist acceptance rule do not sample the target distribution correctly. The sampled distribution is skewed compared with the target distribution: the fit states of the search space are amplified and the less fit states are diminished."

**Why this happens:** At stationarity, an MCMC chain should visit states proportional to their probability under the target. If you remove walkers in low-likelihood regions, you never sample those regions correctly.

**Potential fixes:**

1. **Remove Survival Selection Entirely:** All walkers survive. This is what DE-MC and emcee do.

2. **SMC-Style Resampling:** Weight walkers by importance weights and resample. This changes the algorithm from MCMC to SMC, which has different (valid) theoretical foundations.

3. **Probabilistic Survival:** Make death probability depend on a proper M-H-style ratio, ensuring detailed balance for birth-death moves.

4. **Burn-in Interpretation:** Treat walker removal as discarding burn-in samples, spawning new chains that need their own burn-in before contributing to estimates.

### 2.4 Spawning with Architectural Mutations

**Assessment: Theoretically precedented but requires careful implementation.**

Reversible-jump MCMC (RJ-MCMC) provides the framework for "birth" and "death" moves that change dimensionality:

- Adding a connection/node = birth move (increase dimension)
- Removing a connection/node = death move (decrease dimension)
- Must compute acceptance probability accounting for dimension change:

```
A = min(1, [pi(x') * q_death(x|x')] / [pi(x) * q_birth(x'|x)] * |Jacobian|)
```

**The challenge:** In the proposed approach, architectural mutations change the *proposal mechanism*, not the *parameter space* being sampled. The target distribution pi(x) is over the parameters being inferred (not the neural network weights).

**Interpretation:** Different network architectures = different proposal kernels = mixture MCMC. This is valid: at each step, randomly select which proposal kernel to use. But the networks themselves aren't part of the Bayesian posterior.

### 2.5 Age-Based Walker Removal

**Assessment: No direct MCMC precedent; could be interpreted as burn-in management.**

Standard MCMC theory doesn't have "age" -- chains run indefinitely. However, practical MCMC includes:

- Burn-in: Discarding early samples before convergence
- Thinning: Keeping every k-th sample to reduce autocorrelation
- Convergence diagnostics: Detecting when chains are stuck

**Possible valid interpretations:**

1. **Burn-in for spawned chains:** New walkers spawned from successful parents need burn-in before their samples count.

2. **Stuck chain detection:** Old walkers that haven't improved may be stuck in local modes. Removing them is like restarting a stuck chain, which is common practice.

3. **Parallel tempering inspiration:** In PT-MCMC, chains at different temperatures exchange information. "Age" could proxy for temperature or exploration state.

---

## 3. Feasibility Assessment

### 3.1 What Makes This Challenging

| Component | Challenge | Severity |
|-----------|-----------|----------|
| Hebbian learning | May bias toward high-likelihood regions | High |
| Fitness-based survival | Breaks detailed balance, produces optimization | Critical |
| Architectural mutation | Changes proposal space, not parameter space | Medium |
| Age-based removal | No theoretical basis, introduces bias | Medium |
| Online adaptation | May violate diminishing adaptation | High |

### 3.2 What Makes This Promising

| Component | Opportunity | Evidence |
|-----------|-------------|----------|
| Neural network proposals | Order-of-magnitude efficiency gains | A-NICE-MC, flow-based MCMC |
| Population information sharing | Automatic scale/orientation adaptation | DE-MC, emcee |
| Evolved proposal mechanisms | Adaptation to problem structure | Bayesian neuroevolution, adaptive MCMC |
| Biological inspiration | Rich space of plasticity rules | Neo-Hebbian learning, evolved plasticity |

### 3.3 Feasibility Verdict

**Conditionally feasible with substantial modifications.**

The core ideas have merit: using neural networks for proposals, sharing information across a population, and adapting proposal mechanisms based on sampling performance. These have proven effective in isolation.

The specific implementation details as described would likely produce an optimization algorithm rather than a sampler. The key modifications needed:

1. Replace fitness-based survival with proper MCMC mechanisms
2. Implement diminishing adaptation for all learning
3. Maintain M-H acceptance for all moves
4. Carefully separate "proposal mechanism space" from "parameter space"

---

## 4. Concrete Recommendations

### 4.1 Minimal Viable MCMC-Valid Version

```
Algorithm: NEAT-Enhanced Adaptive MCMC

Initialize:
  - Population of N walkers at random positions
  - Each walker has neural network proposal generator
  - All networks share same architecture initially

For t = 1 to T:
  For each walker i:
    # Standard MCMC with neural proposal
    x'_i = network_i.propose(x_i)
    q_forward = network_i.density(x'_i | x_i)
    q_reverse = network_i.density(x_i | x'_i)
    alpha = min(1, pi(x'_i) * q_reverse / (pi(x_i) * q_forward))
    if uniform() < alpha:
      x_i = x'_i
      accepted = True
    else:
      accepted = False

    # Diminishing Hebbian update
    eta = eta_0 / (1 + t / tau)
    if accepted:
      network_i.hebbian_update(eta)  # Learn from successful moves

  # DE-MC-style information sharing (no selection!)
  For each walker i:
    Occasionally share population statistics for proposal tuning

  # Optional: Spawn new walkers with mutated networks
  # (but don't kill existing walkers based on fitness)
  if t % spawn_interval == 0:
    For promising network architectures:
      Spawn new walker with mutated architecture
      New walker starts at random position from current population
      Mark new walker as requiring burn-in
```

### 4.2 Key Design Principles

1. **Separate concerns:** Neural networks generate proposals; M-H acceptance ensures validity.

2. **Diminishing adaptation:** All learning rates decay to zero over time.

3. **No elitist selection:** Walkers don't die based on likelihood. Population size can grow or stay fixed, but low-likelihood walkers must survive.

4. **Proper initialization:** New walkers start from valid samples, not from scratch.

5. **Compute proposal densities:** Neural networks must allow evaluation of q(x'|x), not just sampling.

### 4.3 Alternative Architecture: SMC Hybrid

If evolutionary selection is essential to the approach, consider reformulating as Sequential Monte Carlo:

```
Algorithm: NEAT-SMC

Initialize:
  - N particles with weights w_i = 1/N
  - Each particle has neural network proposal generator

For t = 1 to T:
  # Mutation step (with learned proposals)
  For each particle i:
    x'_i = network_i.propose(x_i)
    Update weight: w_i *= pi(x'_i) / q(x'_i | x_i)

  # Resampling step (when ESS low)
  if ESS(weights) < N/2:
    Resample particles according to weights
    Reset weights to uniform

    # Now evolutionary selection is valid!
    # Kill low-weight particles, spawn from high-weight

  # Evolution of proposal networks
  Evolve networks based on proposal quality metrics
```

SMC naturally handles "selection" through importance weights and resampling, providing a principled framework for the evolutionary components.

### 4.4 Validation Strategy

Before deploying on real problems:

1. **Test on Gaussians:** Sample from known multivariate Gaussians. Check that sample mean and covariance match truth.

2. **Test on mixtures:** Sample from Gaussian mixtures. Verify mode weights are correct, not just mode locations.

3. **Compare to baselines:** Benchmark ESS/second against DE-MC, emcee, and HMC.

4. **Diagnostic checks:**
   - Trace plots should show mixing
   - Autocorrelation should decay
   - Gelman-Rubin R-hat should approach 1
   - Effective sample size should be positive

5. **Stress tests:** High-dimensional problems, multimodal targets, highly correlated parameters.

---

## 5. Connections to Neuroscience and Biology

### 5.1 Why Hebbian Learning is Appealing

The intuition behind Hebbian learning for MCMC is compelling: neurons that "fire together, wire together" could translate to "proposals that succeed together, strengthen together." This mirrors:

- **Reward-modulated plasticity:** Dopamine modulates synaptic changes based on reward prediction error
- **Competitive learning:** Successful features strengthen, unsuccessful ones weaken
- **Adaptive resonance:** Networks stabilize on patterns that match input well

### 5.2 Why Direct Application is Problematic

Biological neural networks optimize for survival and reproduction -- they're doing reinforcement learning / optimization. MCMC sampling requires something different: visiting states proportional to their probability, including low-probability states.

The biological analogy would be: exploring your environment proportional to how interesting each location is, even visiting uninteresting places occasionally. Pure reward-following would never visit "bad" locations.

### 5.3 Better Biological Analogies

**Curiosity-driven exploration:** Animals explore novel states even without reward. Anti-Hebbian components could encourage exploring new proposal directions.

**Homeostatic plasticity:** Neurons maintain activity levels, preventing runaway excitation. Could translate to maintaining proposal entropy or acceptance rates.

**Evolutionary search + Bayesian inference:** Natural selection optimizes (elitist), but within-lifetime learning infers (samples). The proposed approach might work better if evolution operates on proposal mechanisms while MCMC handles parameter inference.

---

## 6. Open Questions and Future Directions

### 6.1 Theoretical Questions

1. Can Hebbian-style updates be designed that provably maintain detailed balance?
2. What's the optimal diminishing adaptation schedule for neural network proposals?
3. Can architectural mutations be formalized within RJ-MCMC?
4. Is there a principled way to incorporate "age" into MCMC theory?

### 6.2 Practical Questions

1. What network architectures allow efficient density evaluation for proposals?
2. How should networks be initialized when spawning from successful walkers?
3. What's the computational overhead of neural proposals vs. simple proposals?
4. When does the complexity of neural proposals pay off?

### 6.3 Research Opportunities

1. **Evolving plasticity rules for MCMC:** Instead of hand-coding Hebbian updates, evolve the learning rule itself to optimize sampling efficiency.

2. **Meta-learning proposals across distributions:** Train proposal networks on diverse distributions, then fine-tune for specific targets.

3. **Hybrid DE-MC-Neural:** Use DE-MC for proposal direction, neural networks for scale adaptation.

4. **RL-MCMC with evolutionary components:** Use policy gradient methods (with contrastive divergence reward) combined with evolutionary diversity maintenance.

---

## 7. Summary and Conclusions

The proposed NEAT-MCMC hybrid represents an ambitious synthesis of ideas from evolutionary computation, neural network adaptation, and Bayesian sampling. The research literature reveals both promising precedents and critical pitfalls:

**Precedents supporting feasibility:**
- Neural network proposals achieve 3-15x efficiency gains over traditional methods
- Population-based MCMC (DE-MC) successfully shares information across chains
- Bayesian neuroevolution with tempered MCMC has been demonstrated
- Adaptive MCMC theory provides conditions for valid online adaptation

**Critical issues requiring modification:**
- Fitness-based survival selection breaks detailed balance
- Hebbian learning may bias sampling toward high-likelihood regions
- Online adaptation must diminish to preserve ergodicity
- Architectural mutations require careful theoretical treatment

**The bottom line:** The approach is feasible if the evolutionary components are constrained to affect proposal mechanisms (not walker survival), learning diminishes over time, and Metropolis-Hastings acceptance is applied to all moves. The most promising path forward is either (a) a modified MCMC where evolution only affects proposals, or (b) reformulation as SMC where selection is handled through importance weights.

The biological inspirations are valuable but should be adapted for sampling rather than optimization. Curiosity-driven exploration, homeostatic plasticity, and exploration-exploitation balance provide better analogies than pure reward-following.

---

## References

### Core Papers on Evolutionary MCMC
- [Recombination operators and selection strategies for evolutionary MCMC algorithms](https://pmc.ncbi.nlm.nih.gov/articles/PMC2987561/)
- [Evolutionary MCMC Sampling and Optimization in Discrete Spaces](https://aaai.org/papers/icml03-096-evolutionary-mcmc-sampling-and-optimization-in-discrete-spaces/)
- [Population Markov Chain Monte Carlo](https://link.springer.com/content/pdf/10.1023/A:1020206129842.pdf)

### Neural Network MCMC
- [A-NICE-MC: Adversarial Training for MCMC](https://ermongroup.github.io/blog/a-nice-mc/)
- [A Neural Network MCMC sampler that maximizes Proposal Entropy](https://arxiv.org/abs/2010.03587)
- [Adaptive Monte Carlo augmented with normalizing flows](https://www.pnas.org/doi/10.1073/pnas.2109420119)

### Adaptive MCMC Theory
- [Coupling and Ergodicity of Adaptive MCMC - Roberts & Rosenthal](https://probability.ca/jeff/ftpdir/adapt.pdf)
- [On the ergodicity properties of some adaptive MCMC algorithms](https://arxiv.org/abs/math/0610317)
- [Reinforcement Learning for Adaptive MCMC](https://arxiv.org/html/2405.13574)

### Differential Evolution MCMC
- [DE-MC: A Markov Chain Monte Carlo version of Differential Evolution](https://link.springer.com/article/10.1007/s11222-006-8769-1)
- [Differential Evolution MCMC documentation](https://pints.readthedocs.io/en/stable/mcmc_samplers/differential_evolution_mcmc.html)

### Neuroevolution and MCMC
- [Bayesian neuroevolution using distributed swarm optimization and tempered MCMC](https://www.sciencedirect.com/science/article/abs/pii/S1568494622006056)
- [GitHub: pt-bayesian-neuroevolution](https://github.com/sydney-machine-learning/pt-bayesian-neuroevolution)

### NEAT and Neuroevolution
- [Original NEAT paper - Stanley & Miikkulainen](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf)
- [NEAT Overview - NEAT-Python](https://neat-python.readthedocs.io/en/latest/neat_overview.html)

### Ensemble and Population Samplers
- [emcee: The Python ensemble sampling toolkit](https://emcee.readthedocs.io/)
- [emcee v3 paper](https://arxiv.org/abs/1911.07688)

### Hebbian Learning and Plasticity
- [Exploration in neo-Hebbian reinforcement learning](https://www.sciencedirect.com/science/article/abs/pii/S0893608022000995)
- [Evolving interpretable plasticity for spiking networks](https://elifesciences.org/articles/66273)

### Population-Based Training
- [Population Based Training of Neural Networks - DeepMind](https://deepmind.google/discover/blog/population-based-training-of-neural-networks/)

### Reversible Jump MCMC
- [Reversible jump MCMC - Peter Green](https://people.maths.bris.ac.uk/~mapjg/papers/rjmcmc_20090613.pdf)
