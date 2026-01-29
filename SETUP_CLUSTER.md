# Running NEAT Optimizer on GPU Cluster

## Quick Start on Cluster

### 1. Install Dependencies

```bash
cd /Users/majoburo/Work/lifemcmc

# Install JAX with CUDA support (for GPU)
pip install --upgrade "jax[cuda12]"  # or cuda11 depending on cluster

# Or use requirements.txt for CPU version
pip install -r requirements.txt
```

### 2. Verify GPU Access

```bash
python -c "import jax; print(f'Backend: {jax.default_backend()}'); print(f'Devices: {jax.devices()}')"
```

Should show `gpu` as backend and list available GPUs.

### 3. Run Quick Validation

```bash
# Quick test on sphere function (easiest)
python validate.py --problem sphere --dim 10 --runs 1 --quick

# Full validation on all problems (recommended)
python validate.py --quick
```

### 4. Full Benchmark Suite

```bash
# Full validation with multiple runs
python validate.py --dim 10 --runs 5

# High-dimensional test
python validate.py --dim 50 --runs 3
```

## Expected Performance

On GPU (NVIDIA A100/V100):
- 100 walkers, 10D problem: ~0.1s per 100 iterations
- 100 walkers, 50D problem: ~0.2s per 100 iterations
- Scales well with population size due to full vectorization

## Implementation Notes

### Key Design Decisions

1. **Fully Vectorized**: All operations batched over population
   - No Python loops over individuals
   - All tensors have leading dimension `n_pop`
   - JIT compiled for maximum speed

2. **Fixed Architecture**: Networks have same topology
   - Simplifies GPU implementation
   - Weights evolve via Hebbian learning
   - No architectural mutations yet (can add later)

3. **All Proposals Accepted**: For optimization (not sampling)
   - No Metropolis-Hastings needed
   - Fitness-based selection valid for optimization
   - Hebbian learning guides toward improvements

### Core Components

**neat_optimizer.py**:
- `init_population()`: Initialize batched population
- `network_forward()`: Vectorized NN forward pass
- `hebbian_update()`: Batched weight updates based on reward
- `assign_species()`: Vectorized speciation via distance matrix
- `fitness_sharing()`: Adjust fitness by species size
- `calculate_novelty()`: k-NN distances in parameter space
- `evolution_step()`: Single iteration (fully JIT compiled)
- `optimize()`: Main loop

**test_problems.py**:
- 6 standard benchmark problems
- All vectorized and JIT compiled
- Set up to be MAXIMIZED (negated minimization problems)

**validate.py**:
- Test on individual problems or full suite
- Reports success rates, fitness statistics, runtimes
- Configurable dimensions, runs, iterations

### Key Hyperparameters (with defaults)

In `optimize()`:
- `n_pop=100`: Population size (larger = more exploration)
- `n_hidden=10`: Hidden layer neurons (adaptive to n_dim)
- `n_iterations=1000`: Evolution steps

Hardcoded (in implementation):
- Novelty weight: 0.3 (combined: 0.7*fitness + 0.3*novelty)
- Hebbian learning rate: Random init [0.001, 0.1] per walker
- Speciation threshold: 3.0 (network distance)
- k-nearest: 15 (for novelty calculation)
- Weight decay: 0.001 (L2 regularization)
- Exploration scale: 0.5 (proposal delta magnitude)

### Current Limitations

1. **No architectural mutations**: Networks have fixed topology
   - Can add later with careful GPU handling
   - Would need dynamic tensor shapes or masking

2. **No spawning/pruning**: Fixed population size
   - Can add with dynamic arrays or pre-allocated buffers
   - PBT-style exploit/explore could be added

3. **Simple speciation**: Greedy clustering
   - Works but not optimal
   - Could improve with better clustering algorithm

### Potential Issues on Cluster

1. **CUDA Out of Memory**:
   - Reduce `n_pop` (try 50 instead of 100)
   - Reduce `n_dim` if testing very high dimensions
   - Reduce `n_hidden`

2. **Slow Compilation**:
   - First call to `evolution_step()` will JIT compile (~10s)
   - Subsequent calls are fast
   - Normal behavior for JAX

3. **Import Errors**:
   - Make sure in correct directory
   - All 4 files must be in same directory:
     - neat_optimizer.py
     - test_problems.py
     - validate.py
     - requirements.txt

## Example Output

```
======================================================================
Testing: SPHERE
Description: Simple convex quadratic - easiest
Dimensions: 10, Population: 100, Iterations: 1000
======================================================================

Run 1/3:
----------------------------------------------------------------------
Iteration    0: Best=  -5.234, Mean= -15.432, Species= 3, Novelty= 2.145
Iteration  100: Best=  -0.523, Mean=  -3.234, Species= 5, Novelty= 1.234
...
Iteration 1000: Best=  -0.003, Mean=  -0.234, Species= 7, Novelty= 0.987

Run 1 Results:
  Best fitness: -0.003124
  Optimal fitness: 0.000000
  Error: 0.003124
  Success: ✓ (tolerance: 0.01)
  Runtime: 12.34s
```

## Using for Your Own Problem

```python
from neat_optimizer import optimize
import jax.numpy as jnp

# Define your objective function (vectorized!)
def my_likelihood_function(x):
    """
    Args:
        x: (n_pop, n_dim) - batch of parameter vectors
    Returns:
        fitness: (n_pop,) - fitness for each parameter vector
    """
    # Your likelihood calculation here
    # Must return (n_pop,) shaped array
    return jnp.sum(x**2, axis=-1)  # Example

# Run optimization
best_params, best_fitness, history = optimize(
    objective_fn=my_likelihood_function,
    n_dim=20,        # Your parameter dimensionality
    n_iterations=2000,
    n_pop=200,       # Larger population for harder problems
    seed=42,
)

# Extract results
print(f"Best parameters: {best_params}")
print(f"Best fitness: {best_fitness}")

# Plot convergence
import matplotlib.pyplot as plt
plt.plot([h['best_fitness'] for h in history])
plt.xlabel('Iteration')
plt.ylabel('Best Fitness')
plt.show()
```

## Next Steps / Future Work

1. **Add architectural mutations**:
   - Birth/death of connections
   - Add/remove hidden nodes
   - Need to handle variable shapes on GPU

2. **Add spawning mechanism**:
   - Successful walkers spawn offspring
   - Remove low-fitness walkers
   - PBT-style exploit & explore

3. **Evolve hyperparameters**:
   - Copy + perturb from successful walkers
   - Adaptation of learning rates, exploration noise

4. **Better speciation**:
   - Use proper clustering (k-means, spectral)
   - Dynamic number of species

5. **Parallel tempering**:
   - Multiple populations at different "temperatures"
   - Exchanges between chains
   - Better for highly multimodal problems

## Troubleshooting

**Q: "No module named 'jax'"**
A: Install JAX with `pip install --upgrade "jax[cuda12]"`

**Q: "Backend is 'cpu' not 'gpu'"**
A: CUDA not found. Check CUDA installation and JAX version compatibility.

**Q: "Out of memory" errors**
A: Reduce `n_pop` or `n_dim`. Try `n_pop=50` first.

**Q: Very slow first iteration**
A: Normal - JIT compilation. Subsequent iterations will be fast.

**Q: Poor convergence on problem X**
A: Try larger population, more iterations, or different seed.

## Contact

Issues with the code? Check:
1. All functions return correct shapes (batch dimension preserved)
2. JAX arrays, not numpy arrays
3. Functions are pure (no side effects) for JIT
