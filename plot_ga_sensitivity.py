import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

def plot_ga_sensitivity():
    # Find all GA CSV files matching the naming pattern
    files = glob.glob("data/ga_mut*_cross*.csv")
    plt.figure(figsize=(10, 6))

    for file in files:
        df = pd.read_csv(file)
        # Extract mutation and crossover rates from filename
        base = os.path.basename(file)
        params = base.replace("ga_", "").replace(".csv", "").split("_")
        mut = params[0].replace("mut", "")
        cross = params[1].replace("cross", "")
        label = f"mut={mut}, cross={cross}"
        plt.plot(df['generation'], df['fitness'], label=label)

    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title("GA Sensitivity Analysis: Mutation and Crossover Rates")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plots/ga_sensitivity_plot.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    plot_ga_sensitivity()
