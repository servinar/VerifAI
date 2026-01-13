"""Example demonstrating the use of the NEAT sampler.

This example shows how to use the NEAT (NeuroEvolution of Augmenting Topologies)
sampler for optimization in VerifAI.
"""

import numpy as np
from dotmap import DotMap

from verifai.features import *
from verifai.samplers import NEATSampler, FeatureSampler


def rosenbrock(x):
    """
    Rosenbrock function for testing optimization.
    Global minimum at (1, 1, ..., 1) with value 0.
    """
    sum_val = 0
    for i in range(len(x) - 1):
        sum_val += 100 * (x[i+1] - x[i]**2)**2 + (1 - x[i])**2
    return sum_val


def sphere(x):
    """
    Sphere function for testing optimization.
    Global minimum at (0, 0, ..., 0) with value 0.
    """
    return sum(xi**2 for xi in x)


def example_neat_sampler_basic():
    """Basic example using NEATSampler directly with a Box domain."""
    print("=" * 70)
    print("Example 1: Basic NEAT Sampler with Sphere Function")
    print("=" * 70)
    
    # Create a simple 5-dimensional box domain
    from verifai.features.features import Box
    domain = Box([(-5, 5)] * 5)
    
    # Configure NEAT parameters
    neat_params = DotMap(
        population_size=30,
        num_generations=20,
        mutation_rate=0.3,
        crossover_rate=0.7,
        elite_size=3,
        species_threshold=2.0,
        mutation_power=0.2
    )
    
    # Create NEAT sampler
    sampler = NEATSampler(domain, neat_params)
    
    # Run optimization
    best_sample = None
    best_fitness = float('inf')
    
    generation = 0
    sample_count = 0
    
    try:
        while generation < neat_params.num_generations:
            # Get sample
            sample, info = sampler.getSample()
            
            # Unstandardize to get actual values
            actual_sample = domain.unstandardize(sample)
            
            # Evaluate fitness (sphere function)
            fitness = sphere(actual_sample)
            
            # Track best
            if fitness < best_fitness:
                best_fitness = fitness
                best_sample = actual_sample
                print(f"Generation {generation}, Sample {sample_count}: "
                      f"New best fitness = {fitness:.6f}")
            
            # Update sampler with fitness
            sampler.update(sample, info, fitness)
            
            sample_count += 1
            if sample_count % neat_params.population_size == 0:
                generation += 1
                print(f"Completed generation {generation}")
                
    except Exception as e:
        print(f"Sampling terminated: {e}")
    
    print(f"\nOptimization complete!")
    print(f"Best fitness: {best_fitness:.6f}")
    print(f"Best sample: {best_sample}")
    print(f"Optimal solution: [0, 0, 0, 0, 0] with fitness 0")
    print()


def example_neat_sampler_feature_space():
    """Example using NEAT sampler with FeatureSampler."""
    print("=" * 70)
    print("Example 2: NEAT Sampler with Feature Space")
    print("=" * 70)
    
    # Define a feature space
    space = FeatureSpace({
        'x': Box([-10, 10]),
        'y': Box([-10, 10]),
        'z': Box([-10, 10])
    })
    
    # Configure NEAT parameters
    neat_params = DotMap(
        population_size=25,
        num_generations=15,
        mutation_rate=0.25,
        crossover_rate=0.75,
        elite_size=5,
        species_threshold=2.5,
        mutation_power=0.15
    )
    
    # Create NEAT sampler using FeatureSampler
    sampler = FeatureSampler.neatSamplerFor(space, neat_params)
    
    # Run optimization
    best_sample = None
    best_fitness = float('inf')
    
    generation = 0
    sample_count = 0
    
    try:
        while generation < neat_params.num_generations:
            # Get sample
            sample, info = sampler.getSample()
            
            # Extract values
            values = [sample.x, sample.y, sample.z]
            
            # Evaluate fitness (sphere function)
            fitness = sphere(values)
            
            # Track best
            if fitness < best_fitness:
                best_fitness = fitness
                best_sample = sample
                print(f"Generation {generation}, Sample {sample_count}: "
                      f"New best fitness = {fitness:.6f}, "
                      f"x={sample.x:.3f}, y={sample.y:.3f}, z={sample.z:.3f}")
            
            # Update sampler with fitness
            sampler.update(sample, info, fitness)
            
            sample_count += 1
            if sample_count % neat_params.population_size == 0:
                generation += 1
                print(f"Completed generation {generation}")
                
    except Exception as e:
        print(f"Sampling terminated: {e}")
    
    print(f"\nOptimization complete!")
    print(f"Best fitness: {best_fitness:.6f}")
    print(f"Best sample: x={best_sample.x:.3f}, y={best_sample.y:.3f}, z={best_sample.z:.3f}")
    print(f"Optimal solution: (0, 0, 0) with fitness 0")
    print()


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("NEAT Sampler Examples")
    print("=" * 70 + "\n")
    
    # Run examples
    example_neat_sampler_basic()
    example_neat_sampler_feature_space()
    
    print("=" * 70)
    print("Examples complete!")
    print("=" * 70)
