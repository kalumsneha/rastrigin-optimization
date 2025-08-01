import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from particle_swarm_optimization import pso_optimize

def pso_sensitivity_analysis():
    # Parameter ranges for PSO
    w_values = [0.2, 0.5, 0.8]    # Inertia weight
    c1_values = [0.5, 1.5]        # Cognitive (personal) coefficient
    c2_values = [0.5, 2.5]        # Social (global) coefficient
    generations = 100

    results = []

    # Run PSO for all combinations of w, c1, and c2
    for w in w_values:
        for c1 in c1_values:
            for c2 in c2_values:
                print(f"Running PSO with w={w}, c1={c1}, c2={c2}")
                fitness_history = pso_optimize(
                    pop_size=50,
                    generations=generations,
                    w=w,
                    c1=c1,
                    c2=c2,
                )
                # Save generation-wise fitness to CSV
                df = pd.DataFrame({
                    'generation': range(1, generations + 1),
                    'fitness': fitness_history
                })
                filename = f"data/pso_w{w}_c1{c1}_c2{c2}.csv"
                df.to_csv(filename, index=False)
                results.append((w, c1, c2, fitness_history))

    # Plot all convergence results
    plt.figure(figsize=(12, 7))
    for w, c1, c2, fitness_history in results:
        label = f"w={w}, c1={c1}, c2={c2}"
        plt.plot(fitness_history, label=label)
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title("PSO Sensitivity Analysis: Inertia Weight (w), c1, c2")
    plt.legend(loc='upper right', fontsize='small')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plots/pso_sensitivity_analysis.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    pso_sensitivity_analysis()
