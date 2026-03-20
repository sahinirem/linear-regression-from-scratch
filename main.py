import numpy as np
from model import LinearRegression

# dataset
X = np.array([
    [1, 50],
    [2, 60],
    [3, 70],
    [4, 80],
    [5, 90],
    [6, 100],
    [7, 110],
    [8, 120],
], dtype=float)

y = np.array([150, 180, 210, 240, 270, 300, 330, 360], dtype=float)

# split
split = int(0.75 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# normalization 
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# model
model = LinearRegression()
model.fit(X_train, y_train, lr=0.01, epochs=1000)

# results
print("Weights:", model.w)
print("Bias:", model.b)
print("Train R2:", model.score(X_train, y_train))
print("Test R2:", model.score(X_test, y_test))