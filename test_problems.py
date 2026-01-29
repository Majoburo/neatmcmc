"""
Test optimization problems for validating the NEAT optimizer
All functions are vectorized and designed to be MAXIMIZED
"""

import jax.numpy as jnp
from jax import jit


@jit
def sphere(x: jnp.ndarray):
    """
    Sphere function - simple convex quadratic
    Global maximum at x=0 with f(0)=0
    We maximize, so negate the usual minimization version

    Args:
        x: (n_pop, n_dim)
    Returns:
        fitness: (n_pop,) - negative squared sum
    """
    return -jnp.sum(x**2, axis=-1)


@jit
def rosenbrock(x: jnp.ndarray):
    """
    Rosenbrock function - narrow valley, difficult to optimize
    Global maximum at x=[1,1,...,1] with f(1)=0
    We maximize, so negate

    Args:
        x: (n_pop, n_dim)
    Returns:
        fitness: (n_pop,)
    """
    n_dim = x.shape[-1]
    sum_term = jnp.sum(
        100.0 * (x[:, 1:] - x[:, :-1]**2)**2 + (1 - x[:, :-1])**2,
        axis=-1
    )
    return -sum_term


@jit
def rastrigin(x: jnp.ndarray):
    """
    Rastrigin function - highly multimodal with many local optima
    Global maximum at x=0 with f(0)=0
    We maximize, so negate

    Args:
        x: (n_pop, n_dim)
    Returns:
        fitness: (n_pop,)
    """
    n_dim = x.shape[-1]
    A = 10.0
    sum_term = jnp.sum(x**2 - A * jnp.cos(2 * jnp.pi * x), axis=-1)
    return -(A * n_dim + sum_term)


@jit
def ackley(x: jnp.ndarray):
    """
    Ackley function - multimodal with broad basin and many local minima
    Global maximum at x=0 with f(0)=0
    We maximize, so negate

    Args:
        x: (n_pop, n_dim)
    Returns:
        fitness: (n_pop,)
    """
    n_dim = x.shape[-1]
    sum1 = jnp.sum(x**2, axis=-1)
    sum2 = jnp.sum(jnp.cos(2 * jnp.pi * x), axis=-1)

    term1 = -20.0 * jnp.exp(-0.2 * jnp.sqrt(sum1 / n_dim))
    term2 = -jnp.exp(sum2 / n_dim)
    result = term1 + term2 + 20.0 + jnp.e

    return -result


@jit
def schwefel(x: jnp.ndarray):
    """
    Schwefel function - many local minima, difficult to optimize
    Global maximum at x≈420.9687 with f(420.9687)≈0
    We maximize, so negate

    Args:
        x: (n_pop, n_dim)
    Returns:
        fitness: (n_pop,)
    """
    n_dim = x.shape[-1]
    sum_term = jnp.sum(x * jnp.sin(jnp.sqrt(jnp.abs(x))), axis=-1)
    return -(418.9829 * n_dim - sum_term)


@jit
def styblinski_tang(x: jnp.ndarray):
    """
    Styblinski-Tang function - multimodal
    Global maximum at x≈-2.903534 with f(-2.903534)≈39.16599*n_dim
    We maximize, so negate and shift to make max=0

    Args:
        x: (n_pop, n_dim)
    Returns:
        fitness: (n_pop,)
    """
    n_dim = x.shape[-1]
    sum_term = jnp.sum(x**4 - 16*x**2 + 5*x, axis=-1)
    return -(sum_term / 2.0 - 39.16599 * n_dim)  # Shifted so max ≈ 0


# Test problem catalog
PROBLEMS = {
    'sphere': {
        'fn': sphere,
        'optimal_value': 0.0,
        'optimal_point': 0.0,  # All zeros
        'bounds': (-5.0, 5.0),
        'description': 'Simple convex quadratic - easiest',
        'tolerance': 0.01,
    },
    'rosenbrock': {
        'fn': rosenbrock,
        'optimal_value': 0.0,
        'optimal_point': 1.0,  # All ones
        'bounds': (-5.0, 5.0),
        'description': 'Narrow valley - medium difficulty',
        'tolerance': 1.0,
    },
    'rastrigin': {
        'fn': rastrigin,
        'optimal_value': 0.0,
        'optimal_point': 0.0,  # All zeros
        'bounds': (-5.12, 5.12),
        'description': 'Highly multimodal - hard',
        'tolerance': 10.0,
    },
    'ackley': {
        'fn': ackley,
        'optimal_value': 0.0,
        'optimal_point': 0.0,  # All zeros
        'bounds': (-5.0, 5.0),
        'description': 'Multimodal with broad basin - medium',
        'tolerance': 0.1,
    },
    'schwefel': {
        'fn': schwefel,
        'optimal_value': 0.0,
        'optimal_point': 420.9687,  # All 420.9687
        'bounds': (-500.0, 500.0),
        'description': 'Many local minima - very hard',
        'tolerance': 100.0,
    },
    'styblinski_tang': {
        'fn': styblinski_tang,
        'optimal_value': 0.0,
        'optimal_point': -2.903534,  # All -2.903534
        'bounds': (-5.0, 5.0),
        'description': 'Multimodal - medium',
        'tolerance': 1.0,
    },
}


def get_problem(name: str):
    """Get test problem by name"""
    if name not in PROBLEMS:
        raise ValueError(f"Unknown problem '{name}'. Available: {list(PROBLEMS.keys())}")
    return PROBLEMS[name]
