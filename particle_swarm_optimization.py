import numpy as np
from rastrigin import rastrigin

def pso_optimize(pop_size=50, generations=100, w=0.5, c1=1.5, c2=1.5):
    """
    Particle Swarm Optimization for minimizing Rastrigin function.
    Parameters:
        w: inertia weight
        c1: personal best coefficient
        c2: global best coefficient
    Returns:
        best_fitness: best fitness over generations
    """
    bounds = [-5.12, 5.12]
    dim = 2
    X = np.random.uniform(bounds[0], bounds[1], (pop_size, dim))  # Positions
    V = np.random.uniform(-1, 1, (pop_size, dim))                  # Velocities
    P = X.copy()  # Personal bests
    fitness = np.array([rastrigin(p) for p in P])
    g_best = P[np.argmin(fitness)]  # Global best
    best_fitness = []

    for gen in range(generations):
        for i in range(pop_size):
            r1, r2 = np.random.rand(), np.random.rand()
            # Update velocity
            V[i] = w * V[i] + c1 * r1 * (P[i] - X[i]) + c2 * r2 * (g_best - X[i])
            # Update position
            X[i] += V[i]
            X[i] = np.clip(X[i], bounds[0], bounds[1])
            fit = rastrigin(X[i])
            if fit < fitness[i]:
                P[i] = X[i]
                fitness[i] = fit
        g_best = P[np.argmin(fitness)]
        best_fitness.append(np.min(fitness))

    return best_fitness
