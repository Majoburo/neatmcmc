"""
GPU-Optimized NEAT-Inspired Evolutionary Optimizer
Uses JAX for vectorization and GPU acceleration
"""

import jax
import jax.numpy as jnp
from jax import random, vmap, jit
from typing import NamedTuple, Callable
from functools import partial


class NetworkWeights(NamedTuple):
    """Batched neural network weights for entire population"""
    W_in: jnp.ndarray   # (n_pop, n_input, n_hidden)
    b_hidden: jnp.ndarray  # (n_pop, n_hidden)
    W_out: jnp.ndarray  # (n_pop, n_hidden, n_output)
    b_out: jnp.ndarray  # (n_pop, n_output)


class PopulationState(NamedTuple):
    """Entire population state - all batched tensors"""
    positions: jnp.ndarray      # (n_pop, n_dim) - parameter space positions
    networks: NetworkWeights    # Batched network weights
    fitness: jnp.ndarray        # (n_pop,) - current fitness values
    age: jnp.ndarray           # (n_pop,) - walker ages
    species_id: jnp.ndarray    # (n_pop,) - species assignments
    hebbian_lr: jnp.ndarray    # (n_pop,) - evolved learning rates


def init_population(key, n_pop, n_dim, n_hidden):
    """Initialize population with minimal random networks"""
    keys = random.split(key, 6)

    # Initialize networks with small random weights
    scale = 0.1
    networks = NetworkWeights(
        W_in=random.normal(keys[0], (n_pop, n_dim, n_hidden)) * scale,
        b_hidden=random.normal(keys[1], (n_pop, n_hidden)) * scale,
        W_out=random.normal(keys[2], (n_pop, n_hidden, n_dim)) * scale,
        b_out=random.normal(keys[3], (n_pop, n_dim)) * scale,
    )

    # Initialize positions randomly in parameter space
    positions = random.uniform(keys[4], (n_pop, n_dim), minval=-5.0, maxval=5.0)

    # Initialize other state
    fitness = jnp.full(n_pop, -jnp.inf)
    age = jnp.zeros(n_pop, dtype=jnp.int32)
    species_id = jnp.zeros(n_pop, dtype=jnp.int32)
    hebbian_lr = random.uniform(keys[5], (n_pop,), minval=0.001, maxval=0.1)

    return PopulationState(positions, networks, fitness, age, species_id, hebbian_lr)


@jit
def network_forward(weights: NetworkWeights, x: jnp.ndarray):
    """
    Forward pass through network - VECTORIZED over population

    Args:
        weights: NetworkWeights for entire population
        x: (n_pop, n_dim) current positions

    Returns:
        proposals: (n_pop, n_dim) proposed moves
        activations: tuple of intermediate activations for Hebbian learning
    """
    # Hidden layer
    hidden = jnp.tanh(x @ weights.W_in + weights.b_hidden)  # (n_pop, n_hidden)

    # Output layer - proposal as delta from current position
    delta = jnp.tanh(hidden @ weights.W_out + weights.b_out)  # (n_pop, n_dim)

    # Scale delta by adaptive exploration noise
    proposals = x + delta * 0.5

    return proposals, (x, hidden, delta)


@jit
def hebbian_update(weights: NetworkWeights, activations: tuple,
                   fitness_improvement: jnp.ndarray, lr: jnp.ndarray):
    """
    Hebbian weight updates - VECTORIZED over population

    Args:
        weights: Current network weights
        activations: (x, hidden, delta) from forward pass
        fitness_improvement: (n_pop,) fitness change
        lr: (n_pop,) learning rates per walker

    Returns:
        Updated network weights
    """
    x, hidden, delta = activations

    # Only update where fitness improved (reward-modulated Hebbian)
    # Shape: (n_pop, 1, 1) for broadcasting
    reward = jnp.maximum(fitness_improvement, 0.0)[:, None, None]
    lr_3d = lr[:, None, None]

    # Hebbian updates: strengthen connections that fired together during success
    dW_in = lr_3d * reward * (x[:, :, None] * hidden[:, None, :])
    dW_out = lr_3d * reward * (hidden[:, :, None] * delta[:, None, :])

    # L2 weight decay to prevent unbounded growth
    decay = 0.001

    return NetworkWeights(
        W_in=weights.W_in + dW_in - decay * weights.W_in,
        b_hidden=weights.b_hidden,  # Keep biases fixed for simplicity
        W_out=weights.W_out + dW_out - decay * weights.W_out,
        b_out=weights.b_out,
    )


@jit
def compute_pairwise_distances(networks: NetworkWeights):
    """
    Compute pairwise distances between all networks - VECTORIZED
    Distance = L2 norm of flattened weight difference

    Returns:
        (n_pop, n_pop) distance matrix
    """
    # Flatten all weights for each walker
    flat_weights = jnp.concatenate([
        networks.W_in.reshape(networks.W_in.shape[0], -1),
        networks.b_hidden,
        networks.W_out.reshape(networks.W_out.shape[0], -1),
        networks.b_out,
    ], axis=1)  # (n_pop, total_weights)

    # Pairwise L2 distances
    diff = flat_weights[:, None, :] - flat_weights[None, :, :]  # (n_pop, n_pop, total_weights)
    distances = jnp.sqrt(jnp.sum(diff**2, axis=-1))  # (n_pop, n_pop)

    return distances


@jit
def assign_species(distances: jnp.ndarray, threshold: float = 3.0):
    """
    Assign species IDs based on network similarity - VECTORIZED

    Args:
        distances: (n_pop, n_pop) pairwise distance matrix
        threshold: Distance threshold for same species

    Returns:
        species_id: (n_pop,) species assignment for each walker
    """
    n_pop = distances.shape[0]

    # Simple greedy clustering: assign to nearest existing species
    # Species representatives are the first occurrence
    species_id = jnp.zeros(n_pop, dtype=jnp.int32)

    # First walker is species 0
    # Each subsequent walker: join nearest species within threshold or create new
    def assign_walker(carry, i):
        assigned_species = carry

        # Distance to each existing species (represented by first member)
        # Find all walkers already assigned
        mask = (assigned_species >= 0) & (jnp.arange(n_pop) < i)

        # For each existing species, find distance to its representative
        # Simplified: assign to species of nearest neighbor within threshold
        distances_to_i = distances[i]
        min_dist = jnp.min(jnp.where(mask, distances_to_i, jnp.inf))

        # Assign to same species as nearest neighbor if within threshold
        nearest_idx = jnp.argmin(jnp.where(mask, distances_to_i, jnp.inf))
        same_species = (min_dist < threshold)

        new_species_id = jnp.where(
            same_species,
            assigned_species[nearest_idx],
            jnp.max(assigned_species) + 1
        )

        assigned_species = assigned_species.at[i].set(new_species_id)
        return assigned_species, None

    species_id, _ = jax.lax.scan(assign_walker, species_id, jnp.arange(1, n_pop))

    return species_id


@jit
def fitness_sharing(fitness: jnp.ndarray, species_id: jnp.ndarray):
    """
    Adjust fitness based on species size - VECTORIZED
    Protects innovation by reducing competition within species

    Returns:
        adjusted_fitness: (n_pop,)
    """
    # Count members in each species
    unique_species = jnp.unique(species_id)

    def count_species(sp_id):
        return jnp.sum(species_id == sp_id)

    species_counts = vmap(count_species)(unique_species)

    # Map each walker to its species count
    def get_count(sp_id):
        idx = jnp.argmax(unique_species == sp_id)
        return species_counts[idx]

    counts = vmap(get_count)(species_id)

    # Adjust fitness by species size
    adjusted_fitness = fitness / jnp.maximum(counts, 1.0)

    return adjusted_fitness


@jit
def calculate_novelty(positions: jnp.ndarray, k: int = 15):
    """
    Calculate novelty scores based on k-nearest neighbors in parameter space

    Returns:
        novelty: (n_pop,) average distance to k nearest neighbors
    """
    # Pairwise distances in parameter space
    diff = positions[:, None, :] - positions[None, :, :]
    distances = jnp.sqrt(jnp.sum(diff**2, axis=-1))

    # For each walker, find k nearest neighbors (excluding self)
    # Set diagonal to inf to exclude self
    distances = distances + jnp.eye(distances.shape[0]) * 1e10

    # Sort and take k nearest
    sorted_distances = jnp.sort(distances, axis=1)
    k_nearest = sorted_distances[:, :k]

    # Novelty = mean distance to k nearest
    novelty = jnp.mean(k_nearest, axis=1)

    return novelty


@jit
def evolution_step(state: PopulationState, key, objective_fn: Callable):
    """
    Single evolution step - fully vectorized

    Args:
        state: Current population state
        key: JAX random key
        objective_fn: Vectorized function (n_pop, n_dim) -> (n_pop,)

    Returns:
        new_state: Updated population state
        info: Dictionary with diagnostics
    """
    keys = random.split(key, 3)

    # 1. Generate proposals using neural networks
    proposals, activations = network_forward(state.networks, state.positions)

    # 2. Evaluate fitness (objective function)
    new_fitness = objective_fn(proposals)

    # 3. Hebbian learning based on improvement
    fitness_improvement = new_fitness - state.fitness
    new_networks = hebbian_update(
        state.networks, activations, fitness_improvement, state.hebbian_lr
    )

    # 4. Update positions (accept all proposals - this is optimization not sampling)
    new_positions = proposals

    # 5. Speciation
    distances = compute_pairwise_distances(new_networks)
    new_species = assign_species(distances)

    # 6. Fitness sharing
    adjusted_fitness = fitness_sharing(new_fitness, new_species)

    # 7. Novelty bonus
    novelty = calculate_novelty(new_positions)
    combined_fitness = 0.7 * adjusted_fitness + 0.3 * novelty

    # 8. Update ages
    new_age = state.age + 1

    # Create new state
    new_state = PopulationState(
        positions=new_positions,
        networks=new_networks,
        fitness=new_fitness,
        age=new_age,
        species_id=new_species,
        hebbian_lr=state.hebbian_lr,
    )

    # Diagnostics
    info = {
        'best_fitness': jnp.max(new_fitness),
        'mean_fitness': jnp.mean(new_fitness),
        'fitness_std': jnp.std(new_fitness),
        'n_species': len(jnp.unique(new_species)),
        'mean_novelty': jnp.mean(novelty),
    }

    return new_state, info


def optimize(objective_fn: Callable, n_dim: int, n_iterations: int = 1000,
             n_pop: int = 100, n_hidden: int = 10, seed: int = 0):
    """
    Main optimization loop

    Args:
        objective_fn: Function to MAXIMIZE, signature (n_pop, n_dim) -> (n_pop,)
        n_dim: Dimensionality of parameter space
        n_iterations: Number of evolution steps
        n_pop: Population size
        n_hidden: Hidden layer size in networks
        seed: Random seed

    Returns:
        best_position: Best parameters found
        best_fitness: Best fitness achieved
        history: List of info dicts from each iteration
    """
    key = random.PRNGKey(seed)
    key, init_key = random.split(key)

    # Initialize population
    state = init_population(init_key, n_pop, n_dim, n_hidden)

    # Initial evaluation
    state = state._replace(fitness=objective_fn(state.positions))

    # Evolution loop
    history = []

    for i in range(n_iterations):
        key, step_key = random.split(key)
        state, info = evolution_step(state, step_key, objective_fn)
        history.append(info)

        # Print progress
        if i % 100 == 0:
            print(f"Iteration {i:4d}: Best={info['best_fitness']:8.3f}, "
                  f"Mean={info['mean_fitness']:8.3f}, "
                  f"Species={info['n_species']:2d}, "
                  f"Novelty={info['mean_novelty']:6.3f}")

    # Return best solution found
    best_idx = jnp.argmax(state.fitness)
    best_position = state.positions[best_idx]
    best_fitness = state.fitness[best_idx]

    return best_position, best_fitness, history
