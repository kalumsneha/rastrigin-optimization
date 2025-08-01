import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from differential_evolution import de_optimize

def de_sensitivity_analysis():
    # Parameter ranges for Differential Evolution
    F_values = [0.3, 0.5, 0.8, 1.2]   # Mutation factor
    CR_values = [0.3, 0.7, 0.9]       # Crossover rate
    generations = 100

    results = []

    # Run DE with each combination of F and CR
    for F in F_values:
        for CR in CR_values:
            print(f"Running DE with F={F}, CR={CR}")
            fitness_history = de_optimize(
                pop_size=50,
                generations=generations,
                F=F,
                CR=CR,
            )
            # Save results to CSV
            df = pd.DataFrame({
                'generation': range(1, generations + 1),
                'fitness': fitness_history
            })
            filename = f"data/de_F{F}_CR{CR}.csv"
            df.to_csv(filename, index=False)
            results.append((F, CR, fitness_history))

    # Plot convergence curves for all runs
    plt.figure(figsize=(10, 6))
    for F, CR, fitness_history in results:
        label = f"F={F}, CR={CR}"
        plt.plot(fitness_history, label=label)
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title("DE Sensitivity Analysis: Mutation Factor (F) and Crossover Rate (CR)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plots/de_sensitivity_analysis.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    de_sensitivity_analysis()
