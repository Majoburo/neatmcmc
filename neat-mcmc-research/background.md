# NEAT-MCMC Hybrid Research

## Research Topic
Feasibility analysis of combining NEAT (NeuroEvolution of Augmenting Topologies) with MCMC (Markov Chain Monte Carlo) sampling, featuring neural network "brains" for walkers, Hebbian learning, and evolutionary population dynamics.

## Date
2026-01-29

## Research Questions
1. Has anyone combined NEAT or neuroevolution with MCMC/Bayesian sampling?
2. Theoretical foundations for combining evolutionary algorithms with MCMC?
3. How does Hebbian learning fit into MCMC exploration?
4. Key challenges for this hybrid approach?
5. Existing methods achieving similar goals (adaptive MCMC, evolutionary MCMC)?
6. Recommendations for theoretical soundness and practical effectiveness?
7. Connections between neural plasticity, evolution, and sampling efficiency?

---

## Sources

### Direct NEAT/Neuroevolution + MCMC Combinations
1. [Bayesian neuroevolution using distributed swarm optimization and tempered MCMC](https://www.sciencedirect.com/science/article/abs/pii/S1568494622006056) - Kapoor, Nukala, Chandra 2022, Applied Soft Computing
2. [GitHub: pt-bayesian-neuroevolution](https://github.com/sydney-machine-learning/pt-bayesian-neuroevolution)

### Evolutionary MCMC (EMCMC)
3. [Recombination operators and selection strategies for evolutionary MCMC algorithms](https://pmc.ncbi.nlm.nih.gov/articles/PMC2987561/) - Key paper on detailed balance preservation
4. [Evolutionary MCMC Sampling and Optimization in Discrete Spaces](https://aaai.org/papers/icml03-096-evolutionary-mcmc-sampling-and-optimization-in-discrete-spaces/) - AAAI/ICML
5. [Population Markov Chain Monte Carlo](https://link.springer.com/content/pdf/10.1023/A:1020206129842.pdf) - Springer
6. [Evolutionary Markov Chain Monte Carlo](https://link.springer.com/chapter/10.1007/978-3-540-24621-3_6) - Springer

### Neural Network MCMC Proposals
7. [A Neural Network MCMC sampler that maximizes Proposal Entropy](https://arxiv.org/abs/2010.03587)
8. [A-NICE-MC: Adversarial Training for MCMC](https://ermongroup.github.io/blog/a-nice-mc/)
9. [Generalizing Hamiltonian Monte Carlo with Neural Networks](https://openreview.net/forum?id=B1n8LexRZ)
10. [Adaptive Monte Carlo augmented with normalizing flows](https://www.pnas.org/doi/10.1073/pnas.2109420119)
11. [Meta-Learning MCMC Proposals](https://people.eecs.berkeley.edu/~russell/papers/nips18-metamcmc.pdf)

### Adaptive MCMC Theory
12. [Coupling and Ergodicity of Adaptive MCMC - Roberts & Rosenthal](https://probability.ca/jeff/ftpdir/adapt.pdf)
13. [On the ergodicity properties of some adaptive MCMC algorithms](https://arxiv.org/abs/math/0610317) - Andrieu & Moulines
14. [Examples of Adaptive MCMC](http://probability.ca/jeff/ftpdir/adaptex.pdf) - Roberts & Rosenthal
15. [Reinforcement Learning for Adaptive MCMC](https://arxiv.org/html/2405.13574)

### Differential Evolution MCMC
16. [DE-MC: A Markov Chain Monte Carlo version of Differential Evolution](https://link.springer.com/article/10.1007/s11222-006-8769-1)
17. [Differential Evolution MCMC documentation - Pints](https://pints.readthedocs.io/en/stable/mcmc_samplers/differential_evolution_mcmc.html)
18. [Single chain differential evolution Monte-Carlo](https://arxiv.org/abs/2209.10252)

### Hebbian Learning and Reinforcement
19. [Exploration in neo-Hebbian reinforcement learning](https://www.sciencedirect.com/science/article/abs/pii/S0893608022000995)
20. [A Reward-Modulated Hebbian Learning Rule](https://pmc.ncbi.nlm.nih.gov/articles/PMC2917246/)

### Population-Based Training
21. [Population Based Training of Neural Networks - DeepMind](https://deepmind.google/discover/blog/population-based-training-of-neural-networks/)
22. [arXiv: Population Based Training](https://arxiv.org/abs/1711.09846)

### Reversible Jump / Trans-dimensional MCMC
23. [Reversible jump MCMC - Peter Green](https://people.maths.bris.ac.uk/~mapjg/papers/rjmcmc_20090613.pdf)
24. [Trans-dimensional MCMC](https://dictionary.helmholtz-uq.de/content/transdimensional_MCMC.html)

### Ensemble Samplers
25. [emcee: The Python ensemble sampling toolkit](https://emcee.readthedocs.io/)
26. [emcee v3 paper](https://arxiv.org/abs/1911.07688)

### NEAT and Neuroevolution
27. [NEAT Overview - NEAT-Python](https://neat-python.readthedocs.io/en/latest/neat_overview.html)
28. [Original NEAT paper - Stanley & Miikkulainen](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf)
29. [Weight Initialization and Inheritance in Neuroevolution](https://arxiv.org/abs/2009.09644)

### Plasticity Rules and Meta-learning
30. [Evolving interpretable plasticity for spiking networks](https://elifesciences.org/articles/66273)
31. [Learning the Plasticity: Plasticity-Driven Learning Framework](https://arxiv.org/html/2308.12063v2)

### Policy-Guided Monte Carlo
32. [Policy Guided Monte Carlo: Reinforcement Learning Markov Chain Dynamics](https://arxiv.org/abs/1808.09095)

---

## Key Findings

### 1. DIRECT NEUROEVOLUTION + MCMC COMBINATIONS EXIST

**Bayesian Neuroevolution with PSO and Tempered MCMC (Kapoor et al., 2022)**
- Uses PSO operators for forming efficient proposals in tempered MCMC
- Maintains detailed balance via Metropolis-Hastings acceptance criterion
- Results: Better prediction accuracy than random-walk proposals
- Substantial computational time reduction vs gradient-based proposals
- Architecture: Parallel tempering with swarm-based proposals

**Key insight**: The detailed balance condition can be preserved when using evolutionary operators by wrapping them in proper Metropolis-Hastings acceptance.

### 2. EVOLUTIONARY MCMC (EMCMC) - CRITICAL THEORETICAL FRAMEWORK

**Population-based MCMC with evolutionary operators:**
- EMCMCs use populations of chains that exchange information
- At population level, EMCMC is still an MCMC

**CRITICAL WARNING - Detailed Balance:**
- **Elitist acceptance rules DO NOT sample the target distribution correctly**
- "The sampled distribution is skewed: fit states are amplified, less fit states diminished"
- Selection strategies from EC are "more useful for optimization than sampling"

**Correct approaches:**
- Coupled acceptance rule: All children accepted/rejected together
- Individuals interacting in generation must also interact in acceptance
- "Nested EMCMC" framework wraps non-balanced algorithms in coupled acceptance

**Recombination + Mutation:**
- Recombination alone is reducible (cannot reach all states)
- Must combine with mutation for irreducibility
- Proposal distribution = mixture of recombination and mutation

### 3. NEURAL NETWORK MCMC PROPOSALS - STATE OF THE ART

**A-NICE-MC (Adversarial Training for MCMC):**
- Uses NICE (invertible, volume-preserving) networks
- Forward/inverse transformation with 50/50 probability
- Adversarial training: discriminator distinguishes consecutive time steps
- Results: 3-15x better ESS/second than HMC
- Easily moves across multiple modes

**Neural Network MCMC with Proposal Entropy Maximization:**
- Flexible, tractable proposal distributions
- Uses gradient of target distribution for proposals
- Often >10x improvement over previous neural MCMC methods

**Normalizing Flows + MCMC:**
- CNFs learn probability paths between reference and target
- Augment local MCMC with non-local, flow-informed transitions
- Adapted on-the-fly using samples from chain

**Meta-Learning MCMC Proposals:**
- Neural network proposals approximate block Gibbs conditionals
- Learned proposals generalize across different models with common motifs

### 4. ADAPTIVE MCMC THEORY - CRITICAL CONDITIONS

**Roberts & Rosenthal's Ergodicity Conditions:**

1. **Diminishing Adaptation**: lim_{n→∞} D_n = 0 in probability
   - D_n = sup_x ||P_{Γ_{n+1}}(x,·) - P_{Γ_n}(x,·)||
   - Adaptation must decrease over time

2. **Containment/Simultaneous Uniform Ergodicity**:
   - For all ε > 0, exists N such that ||P^N_γ(x,·) - π(·)|| ≤ ε
   - All kernels in adaptation family must be ergodic for target

**Key insight**: If both conditions hold, ergodic averages converge to correct values with central limit theorems.

**Practical implication**: Any learning/adaptation in MCMC must diminish over time to preserve validity.

### 5. DIFFERENTIAL EVOLUTION MCMC (DE-MC) - HIGHLY RELEVANT

**How DE-MC works:**
- Population of chains run in parallel
- Proposals = fixed multiple of differences between random parameter vectors in population
- Selection via usual Metropolis ratio

**Advantages:**
- Automatically scales and orients proposals
- Performance unaffected by correlation of target
- 68%-500% efficiency vs optimal random walk Metropolis
- Simple, fast, even for collinear parameters and multimodal densities

**Theoretical basis:** Uses Metropolis acceptance, preserves detailed balance naturally.

### 6. HEBBIAN LEARNING IN REINFORCEMENT/EXPLORATION CONTEXT

**Neo-Hebbian Plasticity:**
- Combines unsupervised Hebbian rules with value-based modulation
- Inspired by dopamine's role in synaptic modification
- Selectively reinforces associations based on reward

**Exploration mechanisms:**
- Noise sources perturb operation to explore parameter settings
- Stimulus sampling + reward attenuation yields primate-like performance
- Can be used for spatial learning via unsupervised Hebbian learning during exploration

**Key concern for MCMC:** Hebbian learning is inherently reinforcing successful patterns, which could bias sampling toward high-likelihood regions (like elitist selection).

### 7. POPULATION-BASED TRAINING (PBT) - DeepMind

**Relevant concepts:**
- Hybrid of random search and hand-tuning
- Population of models share information
- Poorly performing models replaced with modified versions of better performers
- Discovers hyperparameter schedules rather than fixed settings

**Difference from proposed approach:**
- PBT is for optimization, not sampling
- Selection is elitist (keeps best performers)
- Would need modification for valid MCMC sampling

### 8. REVERSIBLE JUMP / TRANS-DIMENSIONAL MCMC

**Relevant for architectural mutations:**
- RJ-MCMC allows jumps between different dimensional spaces
- Birth/death moves: increase/decrease dimension
- Must maintain detailed balance across dimensions
- Well-studied mathematical framework

**Key insight**: Architectural mutations (adding/removing nodes/connections) have theoretical precedent in RJ-MCMC, but require careful acceptance probability computation.

### 9. REINFORCEMENT LEARNING FOR ADAPTIVE MCMC (2024-2025)

**RL-Metropolis-Hastings:**
- Casts fast-mixing transition kernels as deterministic policies
- Optimized via policy gradient
- Learning rate control ensures ergodicity conditions satisfied
- Reward: contrastive divergence (not acceptance rate - insufficient signal)

**Key insight**: Modern approaches frame MCMC adaptation as RL problem, but must control learning to maintain ergodicity.

### 10. SYNAPTIC PLASTICITY OPTIMIZATION

**Meta-learning plasticity rules:**
- Can optimize plasticity rules rather than weights directly
- Evolutionary strategies, genetic programming used
- Agents with evolved plasticity show superior performance
- Provides interpretable solutions when using polynomial rules

**Key insight**: Evolving learning rules (like Hebbian) is an active research area, could inform proposal adaptation strategies.

---

## THEORETICAL ISSUES WITH PROPOSED APPROACH

### Issue 1: Hebbian Learning May Break Detailed Balance
- Hebbian learning strengthens weights for successful proposals
- This is analogous to elitist selection: preferentially exploring high-likelihood regions
- Risk: Biased sampling toward high-density regions, undersampling of tails
- **Recommendation**: Hebbian updates must either (a) diminish over time, or (b) be incorporated into proposal distribution with proper M-H correction

### Issue 2: Age-Based Removal Has No MCMC Precedent
- Removing walkers based on age is not a standard MCMC operation
- Could introduce bias if not handled carefully
- **Recommendation**: Consider this as part of "burn-in" or use reversible birth-death moves

### Issue 3: Spawning with Mutation Must Maintain Population Validity
- New walkers must be properly initialized for valid sampling
- Architectural mutations change the space being sampled (different network = different proposal mechanism)
- **Recommendation**: Use RJ-MCMC framework for principled dimension-changing moves

### Issue 4: Fitness-Based Survival Selection Breaks Sampling
- Keeping high-likelihood walkers and removing low-likelihood ones is optimization, not sampling
- "Elitist acceptance rules do not sample the target distribution correctly"
- **Recommendation**: All walkers should have equal probability of survival at stationarity, or use resampling schemes from SMC

### Issue 5: Non-Stationarity of Proposal Distributions
- If neural networks continuously learn, proposal distributions continuously change
- Violates diminishing adaptation unless learning rate → 0
- **Recommendation**: Implement explicit diminishing adaptation schedule

---

## RELATED EXISTING METHODS

| Method | Similarity to Proposal | Key Difference |
|--------|----------------------|----------------|
| DE-MC | Population-based, uses population info for proposals | No neural networks, fixed proposal mechanism |
| A-NICE-MC | Neural network proposals | Pre-trained, not evolved online |
| Evolutionary MCMC | Population with recombination/mutation | No neural network brains |
| PBT | Population evolution, survival selection | Optimization not sampling |
| Parallel Tempering | Multiple chains at different temperatures | No evolution, no neural networks |
| SMC | Resampling, adaptation | Importance weights, not MCMC |
| Bayesian Neuroevolution | PSO + tempered MCMC | Fixed topology, swarm-based |
| RL-MCMC | Adaptive proposals via RL | Policy gradient, not evolution |

---

## RECOMMENDATIONS FOR THEORETICAL SOUNDNESS

### Critical Requirements

1. **Preserve Metropolis-Hastings Acceptance**
   - All moves must be accepted/rejected via M-H ratio
   - Neural network proposals inform q(x'|x), but acceptance uses standard formula

2. **Implement Diminishing Adaptation**
   - Learning rate for Hebbian updates: η(t) → 0 as t → ∞
   - Can use η(t) = η_0 / (1 + t/τ) or similar schedule

3. **Remove or Modify Elitist Selection**
   - Option A: All walkers survive (no fitness-based removal)
   - Option B: Use SMC-style resampling with importance weights (but this changes the algorithm fundamentally)
   - Option C: Make survival probabilistic based on M-H-like acceptance

4. **Handle Architectural Mutations Carefully**
   - Consider using RJ-MCMC framework for births/deaths
   - Or: Fix architecture, only evolve weights
   - Or: Use different architectures as different proposal mechanisms (mixture kernel)

5. **Age-Based Removal as Burn-in**
   - Treat "old" walkers that haven't improved as stuck in local modes
   - Replace with spawn from successful walker, but count as new chain requiring burn-in

### Practical Recommendations

1. **Start Simple**: Begin with fixed topology, only evolve weights
2. **Validate with Known Distributions**: Test on Gaussian mixtures where truth is known
3. **Monitor Effective Sample Size**: Should be > 0 if sampling correctly
4. **Compare to Established Methods**: Benchmark against DE-MC, emcee, HMC
5. **Track Proposal Acceptance Rate**: Should be ~23% for high-dimensional, ~44% for 1D

---

## POTENTIAL HYBRID ARCHITECTURES

### Option 1: NEAT-Enhanced DE-MC
- Use NEAT to evolve proposal scale/direction networks
- DE-MC-style population information exchange
- Standard M-H acceptance
- Diminishing adaptation of network learning

### Option 2: Evolutionary Adaptive MCMC
- Population of walkers with neural network proposal generators
- No selection pressure on walkers themselves
- Evolution only on proposal network parameters
- Birth/death via RJ-MCMC if architecture changes

### Option 3: SMC with Learned Proposals
- Sequential Monte Carlo framework (not pure MCMC)
- Neural networks for proposal/mutation operators
- Importance weight resampling handles non-uniform survival
- Most theoretically principled for population evolution

### Option 4: RL-Guided MCMC with Population
- Multiple chains share information (like DE-MC)
- RL-based adaptation of proposal networks
- Contrastive divergence reward signal
- Explicit diminishing adaptation schedule

