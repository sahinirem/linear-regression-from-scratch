import numpy as np
import matplotlib.pyplot as plt
from model import LinearRegression

X = np.array([1, 2, 3, 4, 5], dtype=float).reshape(-1, 1)
y = np.array([2, 4, 6, 8, 10], dtype=float)

learning_rates = [0.001, 0.01, 0.1, 0.5, 0.9]

plt.figure(figsize=(14, 8))

for i, lr in enumerate(learning_rates):
    model = LinearRegression()
    model.fit(X, y, lr=lr, epochs=100)

    plt.subplot(2, 3, i + 1)
    plt.plot(model.losses)
    plt.yscale("log")  # KRİTİK
    plt.title(f"lr = {lr}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (log)")

    print(f"lr={lr} → final loss={model.losses[-1]}")

plt.tight_layout()
plt.savefig("lr_experiment.png")  # KAYDET
plt.show()