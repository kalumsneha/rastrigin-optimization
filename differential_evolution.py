import numpy as np
from rastrigin import rastrigin

def de_optimize(pop_size=50, generations=100, F=0.8, CR=0.9):
    """
    Differential Evolution to optimize Rastrigin function.
    Parameters:
        F: mutation factor
        CR: crossover rate
    Returns:
        best_fitness: best fitness value per generation
    """
    bounds = [-5.12, 5.12]
    dim = 2
    pop = np.random.uniform(bounds[0], bounds[1], (pop_size, dim))
    fitness = np.array([rastrigin(ind) for ind in pop])
    best_fitness = []

    for gen in range(generations):
        for i in range(pop_size):
            # Mutation
            idxs = [idx for idx in range(pop_size) if idx != i]
            a, b, c = pop[np.random.choice(idxs, 3, replace=False)]
            mutant = np.clip(a + F * (b - c), bounds[0], bounds[1])

            # Crossover
            cross_points = np.random.rand(dim) < CR
            if not np.any(cross_points):
                cross_points[np.random.randint(0, dim)] = True
            trial = np.where(cross_points, mutant, pop[i])

            # Selection
            trial_fitness = rastrigin(trial)
            if trial_fitness < fitness[i]:
                pop[i] = trial
                fitness[i] = trial_fitness

        best_fitness.append(np.min(fitness))

    return best_fitness
