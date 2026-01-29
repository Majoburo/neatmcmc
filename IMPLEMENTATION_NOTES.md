# Implementation Notes for NEAT Optimizer

## Code Architecture Overview

### Data Flow

```
PopulationState (all batched)
    ↓
network_forward() → proposals + activations
    ↓
objective_fn() → new fitness
    ↓
hebbian_update() → updated networks
    ↓
compute_pairwise_distances() → distance matrix
    ↓
assign_species() → species IDs
    ↓
fitness_sharing() → adjusted fitness
    ↓
calculate_novelty() → novelty scores
    ↓
New PopulationState
```

All operations preserve batch dimension `(n_pop, ...)`.

## Key Implementation Details

### 1. Network Architecture

```python
Input (n_dim)
   ↓ W_in (n_dim, n_hidden)
Hidden (n_hidden) [tanh activation]
   ↓ W_out (n_hidden, n_dim)
Output (n_dim) [tanh activation]
   ↓
Proposal = current_position + output * 0.5
```

**Why this design:**
- Output is delta from current position (not absolute position)
- tanh activation bounds output to [-1, 1]
- Scale factor (0.5) controls exploration radius
- Simple but effective for learning local structure

### 2. Hebbian Learning Rule

```python
delta_W = lr * reward * (pre_activation * post_activation) - decay * W
```

**Components:**
- `lr`: Per-walker learning rate (evolved)
- `reward`: max(fitness_improvement, 0) - only positive rewards
- `pre * post`: Classic Hebbian term
- `decay`: L2 regularization (0.001) prevents growth

**Why reward-modulated:**
- Only strengthen connections that led to improvements
- Biological inspiration: dopamine-modulated plasticity
- Prevents learning from bad proposals

**Broadcasting:**
```python
reward shape: (n_pop,) → (n_pop, 1, 1)  # for matrix operations
lr shape: (n_pop,) → (n_pop, 1, 1)
activations: (n_pop, n_input, n_hidden)
result: (n_pop, n_input, n_hidden)
```

### 3. Speciation Algorithm

Current implementation: Greedy sequential assignment

```python
For each walker i:
    Find nearest already-assigned walker j
    If distance(i, j) < threshold:
        Assign i to same species as j
    Else:
        Create new species for i
```

**Distance metric:** L2 norm of flattened weight vectors

**Why greedy:**
- Simple to implement
- Deterministic
- Works reasonably well
- Fast enough for now

**Limitations:**
- Order-dependent
- Not optimal clustering
- Could use k-means or hierarchical clustering

**GPU Challenge:**
- Sequential scan not ideal for GPU
- Could parallelize with better algorithm
- Current implementation is JIT-compiled, reasonably fast

### 4. Fitness Sharing

```python
adjusted_fitness[i] = fitness[i] / species_size[species_id[i]]
```

**Purpose:**
- Protects innovation
- New architectures compete only within species
- Prevents premature convergence to single type

**Effect:**
- Lone walker in new species: full fitness
- Walker in large species: reduced fitness
- Maintains diversity of network types

### 5. Novelty Calculation

```python
novelty[i] = mean(distances to k=15 nearest neighbors)
```

**Purpose:**
- Reward exploring sparse regions of parameter space
- Prevents all walkers clustering at same point
- Quality-diversity: balance fitness and diversity

**Combined fitness:**
```python
combined = 0.7 * adjusted_fitness + 0.3 * novelty
```

**Tuning:**
- Higher novelty weight → more exploration
- Lower novelty weight → more exploitation
- 0.3 is reasonable default

**GPU Optimization:**
- Compute full pairwise distance matrix: (n_pop, n_pop)
- Sort each row to find k-nearest
- Fully vectorized, no loops

### 6. JAX-Specific Considerations

**JIT Compilation:**
- All core functions decorated with `@jit`
- First call compiles (slow), subsequent calls fast
- Functions must be pure (no side effects)

**Random Keys:**
- JAX uses explicit PRNG keys (not global state)
- Must split keys for each random operation
- Ensures reproducibility

**Arrays:**
- Use `jnp.ndarray` not `np.ndarray`
- Operations return JAX arrays
- Can convert to numpy with `np.array(jax_array)`

**Shapes:**
- Always preserve batch dimension
- Use `axis=-1` for operations within vectors
- Broadcasting rules same as numpy

**vmap vs loops:**
- Could use `vmap` for some operations
- Current implementation uses array operations (simpler)
- Both work, array ops more readable

## Performance Characteristics

### Bottlenecks

1. **Pairwise distance matrices**: O(n_pop²)
   - Species assignment
   - Novelty calculation
   - Acceptable for n_pop ≤ 500

2. **Network forward pass**: O(n_pop * n_dim * n_hidden)
   - Linear in all dimensions
   - GPU-parallelized, very fast

3. **Speciation scan**: O(n_pop²) sequential
   - Could be improved with better algorithm
   - Not a major bottleneck currently

### Memory Usage

**Population state:**
```
positions: n_pop * n_dim * 4 bytes
networks:
  W_in: n_pop * n_dim * n_hidden * 4 bytes
  W_out: n_pop * n_hidden * n_dim * 4 bytes
  biases: n_pop * (n_hidden + n_dim) * 4 bytes
fitness: n_pop * 4 bytes
other: n_pop * 12 bytes (age, species_id, lr)

Example: n_pop=100, n_dim=10, n_hidden=10
  positions: 4 KB
  networks: 84 KB
  other: 4 KB
  Total: ~92 KB (tiny!)
```

**Temporary arrays (during evolution_step):**
- Distance matrices: 2 * (n_pop²) * 4 bytes
- Example: n_pop=100 → 80 KB

**Total memory:** Very small, GPU memory not a concern

### Scaling

**Population size:**
- Most ops O(n_pop) - linear
- Distance matrices O(n_pop²) - acceptable up to ~1000
- GPU parallelism benefits large populations

**Dimensionality:**
- All ops O(n_dim) - linear
- Network size scales with n_dim
- No fundamental limit

**Hidden layer size:**
- Network forward O(n_hidden) - linear
- Larger networks → more capacity but slower
- Default: min(20, max(10, n_dim)) adaptive

## Known Limitations

### 1. Fixed Architecture
- All networks same topology
- Can't add/remove connections or nodes
- Limits adaptability

**To fix:** Implement architectural mutations
- Need variable-size weight matrices
- Options: masking, padding, or ragged arrays

### 2. No Population Dynamics
- Fixed population size
- No spawning or pruning
- Can't focus resources on promising areas

**To fix:** Implement PBT-style exploit & explore
- Replace bottom 20% with mutated top 20%
- Perturb hyperparameters

### 3. Simple Speciation
- Greedy clustering
- Order-dependent
- Not optimal

**To fix:** Use proper clustering
- k-means for fixed k species
- Hierarchical clustering
- DBSCAN for adaptive k

### 4. Global Hyperparameters
- Novelty weight fixed at 0.3
- Speciation threshold fixed at 3.0
- Exploration scale fixed at 0.5

**To fix:** Make these evolvable
- Per-walker hyperparameters
- Inherit and mutate like Hebbian LR

## Extension Ideas (Maintaining Simplicity)

### Priority 1: Architectural Mutations

Add minimal complexity mutations:
```python
def mutate_architecture(weights, key):
    # Add one random connection (set masked weight to non-zero)
    # Or remove one connection (set weight to zero and mask)
    # Keep matrix sizes fixed, use masking
```

Use weight masking:
```python
networks = NetworkWeights(
    W_in: (n_pop, n_dim, n_hidden),
    W_in_mask: (n_pop, n_dim, n_hidden),  # 0 or 1
    ...
)

# Apply mask in forward pass
hidden = jnp.tanh(x @ (weights.W_in * weights.W_in_mask) + ...)
```

### Priority 2: Population Dynamics

PBT-style evolution every N steps:
```python
if iteration % 50 == 0:
    # Sort by fitness
    bottom_20 = population[:20]
    top_20 = population[-20:]

    # Replace bottom with mutated top
    for i, weak in enumerate(bottom_20):
        strong = random.choice(top_20)
        weak.networks = copy(strong.networks)
        weak.hebbian_lr *= random.choice([0.8, 1.2])
```

### Priority 3: Adaptive Hyperparameters

Make weights evolvable:
```python
class PopulationState:
    ...
    novelty_weight: jnp.ndarray  # (n_pop,) per-walker
    exploration_scale: jnp.ndarray  # (n_pop,)

# Inherit + perturb on spawn
child.novelty_weight = parent.novelty_weight * random.choice([0.8, 1.2])
```

### Priority 4: Better Diagnostics

Track more metrics:
```python
info = {
    'best_fitness': ...,
    'best_position': ...,  # actual position, not just fitness
    'species_sizes': ...,  # histogram
    'network_diversity': ...,  # mean pairwise distance
    'improvement_rate': ...,  # fraction improving each step
}
```

## Debugging Tips

### 1. Check Shapes
```python
# Add shape assertions
assert proposals.shape == (n_pop, n_dim)
assert fitness.shape == (n_pop,)
```

### 2. Check for NaNs
```python
if jnp.any(jnp.isnan(weights.W_in)):
    print("NaN in weights!")
```

### 3. Visualize Population
```python
import matplotlib.pyplot as plt

# Plot positions (2D projection)
plt.scatter(state.positions[:, 0], state.positions[:, 1],
            c=state.fitness, cmap='viridis')
plt.colorbar(label='Fitness')
```

### 4. Monitor Species
```python
unique_species = jnp.unique(state.species_id)
for sp in unique_species:
    count = jnp.sum(state.species_id == sp)
    mean_fit = jnp.mean(state.fitness[state.species_id == sp])
    print(f"Species {sp}: {count} members, mean fitness {mean_fit:.3f}")
```

### 5. Check Learning
```python
# Are networks actually learning?
initial_weights = copy(state.networks)
# ... run some iterations ...
final_weights = state.networks

change = jnp.mean(jnp.abs(final_weights.W_in - initial_weights.W_in))
print(f"Mean weight change: {change}")
```

## Testing Checklist

Before deploying on cluster:
- [ ] Test on simple problem (sphere) locally
- [ ] Verify GPU is detected and used
- [ ] Check convergence plot looks reasonable
- [ ] Verify species are being created (n_species > 1)
- [ ] Check novelty is non-zero
- [ ] Monitor memory usage (should be low)
- [ ] Time single iteration (should be fast)

## Common Pitfalls

1. **Objective function not vectorized**: Must accept (n_pop, n_dim) shape
2. **Forgetting to maximize**: Test problems are set up for maximization
3. **Too small population**: Need n_pop ≥ 50 for diversity
4. **Too few iterations**: Complex problems need 1000+ iterations
5. **Wrong species threshold**: Too low → all separate, too high → all same

## Research Context

This optimizer was designed to combine:
- **NEAT**: Speciation, complexification
- **Hebbian learning**: Local weight updates
- **Novelty search**: Quality-diversity
- **Population-based training**: Hyperparameter evolution

For **optimization** (finding maxima), not sampling.

Key differences from MCMC version:
- Accept all proposals (no M-H acceptance)
- Fitness-based selection is desirable
- Hebbian learning toward improvements is good
- Goal: find maximum, not sample distribution

If you need sampling instead:
- Add Metropolis-Hastings acceptance
- Remove fitness-based selection
- Add diminishing adaptation
- See the deep-research report in neat-mcmc-research/
