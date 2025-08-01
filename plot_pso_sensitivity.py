import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

def plot_pso_sensitivity():
    # Find all PSO CSV files matching the naming pattern
    files = glob.glob("data/pso_w*_c1*_c2*.csv")
    plt.figure(figsize=(12, 7))

    for file in files:
        df = pd.read_csv(file)
        base = os.path.basename(file)
        params = base.replace("pso_", "").replace(".csv", "").split("_")
        w = params[0].replace("w", "")
        c1 = params[1].replace("c1", "")
        c2 = params[2].replace("c2", "")
        label = f"w={w}, c1={c1}, c2={c2}"
        plt.plot(df['generation'], df['fitness'], label=label)

    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title("PSO Sensitivity Analysis: Inertia Weight (w), c1, c2")
    plt.legend(loc='upper right', fontsize='small')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plots/pso_sensitivity_plot.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    plot_pso_sensitivity()
