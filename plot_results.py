import matplotlib.pyplot as plt
from genetic_algorithm import ga_optimize
from differential_evolution import de_optimize
from particle_swarm_optimization import pso_optimize

# Run all algorithms
ga = ga_optimize()
de = de_optimize()
pso = pso_optimize()

# Plot convergence
plt.figure(figsize=(10, 6))
plt.plot(ga, label='GA', linewidth=2)
plt.plot(de, label='DE', linewidth=2)
plt.plot(pso, label='PSO', linewidth=2)
plt.xlabel('Generation')
plt.ylabel('Best Fitness')
plt.title('Convergence on Rastrigin Function')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("plots/convergence_comparison.png", dpi=300)
plt.show()
