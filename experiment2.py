import numpy as np
import matplotlib.pyplot as plt
from model import LinearRegression

X_small = np.array([1, 2, 3, 4, 5], dtype=float).reshape(-1, 1)
y = np.array([2, 4, 6, 8, 10], dtype=float)

X_large = X_small * 100
X_norm = (X_large - X_large.mean(axis=0)) / X_large.std(axis=0)

datasets = [
    ("Small", X_small),
    ("Large (x100)", X_large),
    ("Normalized", X_norm),
]

learning_rates = [0.001, 0.01, 0.1]

plt.figure(figsize=(12, 8))
plot_idx = 1

for name, X in datasets:
    for lr in learning_rates:
        model = LinearRegression()
        model.fit(X, y, lr=lr, epochs=100)

        losses = np.array(model.losses)

        losses = losses[np.isfinite(losses)]

        if len(losses) == 0:
            continue

        plt.subplot(3, 3, plot_idx)
        plt.plot(losses)
        plt.yscale("log")
        plt.title(f"{name} | lr={lr}")
        plt.xlabel("Epoch")
        plt.ylabel("Loss (log)")

        plot_idx += 1

plt.tight_layout()
plt.savefig("scaling_experiment.png")
plt.show()