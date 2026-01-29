"""
Validation script for NEAT optimizer
Tests on standard benchmark problems and reports results
"""

import jax
import jax.numpy as jnp
import time
from neat_optimizer import optimize
from test_problems import PROBLEMS, get_problem


def validate_problem(problem_name: str, n_dim: int = 10, n_runs: int = 5,
                     n_iterations: int = 1000, n_pop: int = 100):
    """
    Validate optimizer on a single problem

    Args:
        problem_name: Name of test problem
        n_dim: Problem dimensionality
        n_runs: Number of independent runs
        n_iterations: Iterations per run
        n_pop: Population size

    Returns:
        results: Dictionary with statistics
    """
    problem = get_problem(problem_name)
    objective_fn = problem['fn']
    optimal_value = problem['optimal_value']
    tolerance = problem['tolerance']

    print(f"\n{'='*70}")
    print(f"Testing: {problem_name.upper()}")
    print(f"Description: {problem['description']}")
    print(f"Dimensions: {n_dim}, Population: {n_pop}, Iterations: {n_iterations}")
    print(f"{'='*70}")

    best_values = []
    runtimes = []
    successes = 0

    for run in range(n_runs):
        print(f"\nRun {run + 1}/{n_runs}:")
        print("-" * 70)

        start_time = time.time()

        best_pos, best_fit, history = optimize(
            objective_fn=objective_fn,
            n_dim=n_dim,
            n_iterations=n_iterations,
            n_pop=n_pop,
            n_hidden=min(20, max(10, n_dim)),
            seed=run,
        )

        runtime = time.time() - start_time

        # Check if found optimum within tolerance
        error = abs(best_fit - optimal_value)
        success = error < tolerance

        best_values.append(float(best_fit))
        runtimes.append(runtime)
        if success:
            successes += 1

        print(f"\nRun {run + 1} Results:")
        print(f"  Best fitness: {best_fit:.6f}")
        print(f"  Optimal fitness: {optimal_value:.6f}")
        print(f"  Error: {error:.6f}")
        print(f"  Success: {'✓' if success else '✗'} (tolerance: {tolerance})")
        print(f"  Runtime: {runtime:.2f}s")

    # Compute statistics
    best_values = jnp.array(best_values)
    results = {
        'problem': problem_name,
        'n_dim': n_dim,
        'n_runs': n_runs,
        'success_rate': successes / n_runs,
        'best_fitness_mean': float(jnp.mean(best_values)),
        'best_fitness_std': float(jnp.std(best_values)),
        'best_fitness_min': float(jnp.min(best_values)),
        'best_fitness_max': float(jnp.max(best_values)),
        'mean_runtime': float(jnp.mean(jnp.array(runtimes))),
        'optimal_value': optimal_value,
        'tolerance': tolerance,
    }

    print(f"\n{'='*70}")
    print(f"SUMMARY for {problem_name.upper()}")
    print(f"{'='*70}")
    print(f"Success Rate: {results['success_rate']*100:.1f}% ({successes}/{n_runs})")
    print(f"Best Fitness: {results['best_fitness_mean']:.6f} ± {results['best_fitness_std']:.6f}")
    print(f"Range: [{results['best_fitness_min']:.6f}, {results['best_fitness_max']:.6f}]")
    print(f"Mean Runtime: {results['mean_runtime']:.2f}s")
    print(f"{'='*70}\n")

    return results


def full_validation(n_dim: int = 10, n_runs: int = 3, quick: bool = False):
    """
    Run full validation suite on all test problems

    Args:
        n_dim: Problem dimensionality
        n_runs: Number of runs per problem
        quick: If True, use fewer iterations for faster testing
    """
    print("\n" + "="*70)
    print("NEAT OPTIMIZER - FULL VALIDATION SUITE")
    print("="*70)
    print(f"JAX backend: {jax.default_backend()}")
    print(f"JAX devices: {jax.devices()}")
    print(f"Dimensions: {n_dim}")
    print(f"Runs per problem: {n_runs}")
    print("="*70)

    # Test on all problems
    all_results = []

    # Define test order (easy -> hard)
    test_order = ['sphere', 'ackley', 'rosenbrock', 'styblinski_tang', 'rastrigin', 'schwefel']

    n_iterations = 500 if quick else 1000
    n_pop = 50 if quick else 100

    for problem_name in test_order:
        if problem_name not in PROBLEMS:
            continue

        results = validate_problem(
            problem_name=problem_name,
            n_dim=n_dim,
            n_runs=n_runs,
            n_iterations=n_iterations,
            n_pop=n_pop,
        )
        all_results.append(results)

    # Final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY - ALL PROBLEMS")
    print("="*70)
    print(f"{'Problem':<20} {'Success Rate':<15} {'Best Fitness':<20} {'Runtime':<10}")
    print("-"*70)

    for res in all_results:
        print(f"{res['problem']:<20} "
              f"{res['success_rate']*100:>6.1f}%        "
              f"{res['best_fitness_mean']:>8.3f} ± {res['best_fitness_std']:<6.3f}  "
              f"{res['mean_runtime']:>6.2f}s")

    print("="*70)

    # Overall success rate
    overall_success = sum(r['success_rate'] for r in all_results) / len(all_results)
    print(f"\nOverall Success Rate: {overall_success*100:.1f}%")
    print("="*70 + "\n")

    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate NEAT optimizer")
    parser.add_argument('--problem', type=str, default=None,
                       help='Specific problem to test (default: all)')
    parser.add_argument('--dim', type=int, default=10,
                       help='Problem dimensionality (default: 10)')
    parser.add_argument('--runs', type=int, default=3,
                       help='Number of runs per problem (default: 3)')
    parser.add_argument('--quick', action='store_true',
                       help='Quick test with fewer iterations')

    args = parser.parse_args()

    if args.problem:
        # Test single problem
        validate_problem(args.problem, n_dim=args.dim, n_runs=args.runs,
                        n_iterations=500 if args.quick else 1000,
                        n_pop=50 if args.quick else 100)
    else:
        # Full validation suite
        full_validation(n_dim=args.dim, n_runs=args.runs, quick=args.quick)
