import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

def plot_de_sensitivity():
    # Find all DE CSV files matching the naming pattern
    files = glob.glob("data/de_F*_CR*.csv")
    plt.figure(figsize=(10, 6))

    for file in files:
        df = pd.read_csv(file)
        # Extract F and CR from filename
        base = os.path.basename(file)
        params = base.replace("de_", "").replace(".csv", "").split("_")
        F = params[0].replace("F", "")
        CR = params[1].replace("CR", "")
        label = f"F={F}, CR={CR}"
        plt.plot(df['generation'], df['fitness'], label=label)

    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title("DE Sensitivity Analysis: Mutation Factor (F) and Crossover Rate (CR)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plots/de_sensitivity_plot.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    plot_de_sensitivity()
