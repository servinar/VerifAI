"""NEAT (NeuroEvolution of Augmenting Topologies) based samplers"""

from verifai.samplers.domain_sampler import BoxSampler, TerminationException
import numpy as np

class NEATSampler(BoxSampler):
    """NEAT-based sampler for evolutionary optimization.
    
    This sampler uses NEAT (NeuroEvolution of Augmenting Topologies) principles
    to evolve a population of samples towards better fitness values. It maintains
    species of similar samples and uses crossover and mutation operations to
    generate new samples.
    
    Parameters:
        domain: The domain to sample from
        neat_params: Parameters for NEAT algorithm including:
            - population_size: Number of samples in population (default: 50)
            - num_generations: Maximum number of generations (default: 100)
            - mutation_rate: Probability of mutation (default: 0.2)
            - crossover_rate: Probability of crossover (default: 0.7)
            - elite_size: Number of top samples to preserve (default: 5)
            - species_threshold: Distance threshold for speciation (default: 3.0)
            - mutation_power: Standard deviation for Gaussian mutation (default: 0.1)
    """
    
    def __init__(self, domain, neat_params):
        super().__init__(domain)
        
        # NEAT parameters
        self.population_size = neat_params.get('population_size', 50)
        self.num_generations = neat_params.get('num_generations', 100)
        self.mutation_rate = neat_params.get('mutation_rate', 0.2)
        self.crossover_rate = neat_params.get('crossover_rate', 0.7)
        self.elite_size = neat_params.get('elite_size', 5)
        self.species_threshold = neat_params.get('species_threshold', 3.0)
        self.mutation_power = neat_params.get('mutation_power', 0.1)
        
        # Population state
        self.population = []
        self.fitness_values = []
        self.generation = 0
        self.sample_index = 0
        self.current_sample = None
        self.species = []
        
        # Initialize population with random samples
        self._initialize_population()
        
    def _initialize_population(self):
        """Initialize population with random samples from the domain."""
        self.population = [
            np.random.uniform(0, 1, self.dimension)
            for _ in range(self.population_size)
        ]
        self.fitness_values = [None] * self.population_size
        
    def _distance(self, sample1, sample2):
        """Calculate Euclidean distance between two samples."""
        return np.linalg.norm(sample1 - sample2)
    
    def _speciate(self):
        """Group population into species based on distance threshold."""
        self.species = []
        
        for i, sample in enumerate(self.population):
            # Try to add to existing species
            added_to_species = False
            for species in self.species:
                # Compare to representative (first member) of species
                if self._distance(sample, self.population[species[0]]) < self.species_threshold:
                    species.append(i)
                    added_to_species = True
                    break
            
            # Create new species if no match found
            if not added_to_species:
                self.species.append([i])
    
    def _mutate(self, sample):
        """Apply Gaussian mutation to a sample."""
        mutated = sample.copy()
        for i in range(self.dimension):
            if np.random.random() < self.mutation_rate:
                mutated[i] += np.random.normal(0, self.mutation_power)
                # Clip to valid range [0, 1]
                mutated[i] = np.clip(mutated[i], 0, 1)
        return mutated
    
    def _crossover(self, parent1, parent2):
        """Perform uniform crossover between two parents."""
        child = np.zeros(self.dimension)
        for i in range(self.dimension):
            if np.random.random() < 0.5:
                child[i] = parent1[i]
            else:
                child[i] = parent2[i]
        return child
    
    def _select_parent(self, species_indices):
        """Select a parent from a species using fitness-proportionate selection."""
        if not species_indices:
            return None
            
        # Get fitness values for this species (handle None values)
        species_fitness = []
        valid_indices = []
        for idx in species_indices:
            if self.fitness_values[idx] is not None:
                # Lower rho is better (minimization), so invert for selection
                species_fitness.append(-self.fitness_values[idx])
                valid_indices.append(idx)
        
        if not valid_indices:
            # If no fitness values yet, select randomly
            return np.random.choice(species_indices)
        
        # Convert to probabilities (handle negative values)
        min_fitness = min(species_fitness)
        if min_fitness < 0:
            species_fitness = [f - min_fitness + 1 for f in species_fitness]
        
        total_fitness = sum(species_fitness)
        if total_fitness == 0:
            return np.random.choice(valid_indices)
            
        probabilities = [f / total_fitness for f in species_fitness]
        return np.random.choice(valid_indices, p=probabilities)
    
    def _evolve_population(self):
        """Evolve population to next generation using NEAT principles."""
        # Sort population by fitness (lower is better)
        valid_fitness = [(i, f) for i, f in enumerate(self.fitness_values) if f is not None]
        if not valid_fitness:
            # No fitness values yet, just return
            return
            
        sorted_indices = [i for i, f in sorted(valid_fitness, key=lambda x: x[1])]
        
        # Preserve elite samples
        new_population = [self.population[i].copy() for i in sorted_indices[:self.elite_size]]
        
        # Speciate current population
        self._speciate()
        
        # Generate offspring
        while len(new_population) < self.population_size:
            # Select species proportionally to fitness
            if self.species:
                # Choose a random species (could be weighted by species fitness)
                species = np.random.choice(range(len(self.species)))
                species_indices = self.species[species]
                
                # Select parents from species
                parent1_idx = self._select_parent(species_indices)
                
                if parent1_idx is None:
                    # Fallback to random sample
                    offspring = np.random.uniform(0, 1, self.dimension)
                elif np.random.random() < self.crossover_rate and len(species_indices) > 1:
                    # Perform crossover
                    parent2_idx = self._select_parent(species_indices)
                    offspring = self._crossover(
                        self.population[parent1_idx],
                        self.population[parent2_idx]
                    )
                else:
                    # Just copy parent
                    offspring = self.population[parent1_idx].copy()
                
                # Apply mutation
                offspring = self._mutate(offspring)
                new_population.append(offspring)
            else:
                # No species yet, generate random sample
                new_population.append(np.random.uniform(0, 1, self.dimension))
        
        # Update population
        self.population = new_population[:self.population_size]
        self.fitness_values = [None] * self.population_size
        self.sample_index = 0
        self.generation += 1
    
    def getVector(self):
        """Get the next sample from the population."""
        # Check if we've exceeded generation limit
        if self.generation >= self.num_generations:
            raise TerminationException("Maximum number of generations reached")
        
        # If we've evaluated all samples in current generation, evolve to next
        if self.sample_index >= self.population_size:
            self._evolve_population()
        
        # Return current sample
        sample = self.population[self.sample_index]
        self.current_sample = sample.copy()
        return self.current_sample, self.sample_index
    
    def updateVector(self, vector, info, rho):
        """Update the fitness value for the current sample."""
        if info is not None and info < len(self.fitness_values):
            self.fitness_values[info] = rho
        
        # Move to next sample in population
        self.sample_index += 1
