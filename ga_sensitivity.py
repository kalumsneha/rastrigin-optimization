import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from genetic_algorithm import ga_optimize

def ga_sensitivity_analysis():
    # Parameter ranges to test
    mutation_rates = [0.01, 0.05, 0.1, 0.2]
    crossover_rates = [0.6, 0.8, 0.95]
    generations = 100

    results = []

    # Run GA with each combination of mutation and crossover rates
    for mut_rate in mutation_rates:
        for cross_rate in crossover_rates:
            print(f"Running GA with mutation={mut_rate}, crossover={cross_rate}")
            fitness_history = ga_optimize(
                pop_size=50,
                generations=generations,
                mutation_rate=mut_rate,
                crossover_rate=cross_rate,
            )
            # Save generation-wise fitness for this run
            df = pd.DataFrame({
                'generation': range(1, generations + 1),
                'fitness': fitness_history
            })
            filename = f"data/ga_mut{mut_rate}_cross{cross_rate}.csv"
            df.to_csv(filename, index=False)
            results.append((mut_rate, cross_rate, fitness_history))

    # Plot all convergence curves
    plt.figure(figsize=(10, 6))
    for mut_rate, cross_rate, fitness_history in results:
        label = f"mut={mut_rate}, cross={cross_rate}"
        plt.plot(fitness_history, label=label)
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title("GA Sensitivity Analysis: Mutation and Crossover Rates")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plots/ga_sensitivity_analysis.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    ga_sensitivity_analysis()
