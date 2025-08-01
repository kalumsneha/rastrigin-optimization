import numpy as np
from rastrigin import rastrigin

def ga_optimize(pop_size=50, generations=100, crossover_rate=0.8, mutation_rate=0.1):
    """
    Genetic Algorithm for minimizing the Rastrigin function.
    Parameters:
        pop_size: number of individuals in the population
        generations: number of iterations
        crossover_rate: probability of crossover
        mutation_rate: probability of mutation
    Returns:
        best_fitness: list of best fitness values over generations
    """
    bounds = [-5.12, 5.12]
    dim = 2
    pop = np.random.uniform(bounds[0], bounds[1], (pop_size, dim))
    fitness = np.array([rastrigin(ind) for ind in pop])
    best_fitness = []

    for gen in range(generations):
        new_pop = []
        for _ in range(pop_size // 2):
            # Select parents
            i, j = np.random.choice(range(pop_size), 2, replace=False)
            parent1, parent2 = pop[i], pop[j]

            # Crossover
            if np.random.rand() < crossover_rate:
                alpha = np.random.rand()
                child1 = alpha * parent1 + (1 - alpha) * parent2
                child2 = alpha * parent2 + (1 - alpha) * parent1
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            # Mutation
            for child in [child1, child2]:
                if np.random.rand() < mutation_rate:
                    child += np.random.normal(0, 0.1, size=dim)
                    child = np.clip(child, bounds[0], bounds[1])
                new_pop.append(child)

        # Update population and record best fitness
        pop = np.array(new_pop)
        fitness = np.array([rastrigin(ind) for ind in pop])
        best_fitness.append(np.min(fitness))

    return best_fitness
