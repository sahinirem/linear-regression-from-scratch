import numpy as np


class LinearRegression:
    def __init__(self):
        self.w = None
        self.b = 0.0
        self.losses = []

    def fit(self, X, y, lr=0.01, epochs=1000):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.losses = []

        for _ in range(epochs):
            y_pred = self.predict(X)

            loss = np.mean((y - y_pred) ** 2)
            self.losses.append(loss)

            dw = -2 * np.dot(X.T, (y - y_pred)) / n_samples
            db = -2 * np.mean(y - y_pred)

            self.w -= lr * dw
            self.b -= lr * db

    def predict(self, X):
        return np.dot(X, self.w) + self.b

    def score(self, X, y):
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)

        if ss_tot == 0:
            return 0.0

        return 1 - (ss_res / ss_tot)