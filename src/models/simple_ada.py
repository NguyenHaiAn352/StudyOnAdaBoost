import numpy as np

from .stump import DecisionStump


class SimpleAdaBoost:
    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators
        self.estimators = []
        self.weights = []  # Store the weights after each iteration

    def fit(self, X, y):
        self.weights = [] # Clear previous weights
        X = np.asarray(X)
        y = np.asarray(y)

        n_samples = X.shape[0]

        weights = np.ones(n_samples) / n_samples

        self.estimators = []
        self.weights = []

        for _ in range(self.n_estimators):
            stump = DecisionStump()
            stump.fit(X, y, sample_weight=weights)

            predictions = stump.predict(X)

            incorrect = predictions != y

            # Double weights of incorrectly classified samples
            weights[incorrect] *= 2

            # Normalize weights
            weights /= np.sum(weights)

            self.estimators.append(stump)
            self.weights.append(weights.copy())  # Store the weights after each iteration

        return self

    def predict(self, X):
        predictions = np.array([
            stump.predict(X)
            for stump in self.estimators
        ])

        votes = np.sum(predictions, axis=0)

        # Majority voting; ties predict class 0
        return (votes > len(self.estimators) / 2).astype(int)