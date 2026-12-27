import numpy as np

from .stump import DecisionStump


class StandardAdaBoost:
    def __init__(self, n_estimators=50, learning_rate=1.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate

        self.estimators = []
        self.estimator_weights = []
        self.weights = []

    def fit(self, X, y):
        self.weights = [] # Clear previous weights
        X = np.asarray(X)
        y = np.asarray(y)

        n_samples = X.shape[0]

        weights = np.ones(n_samples) / n_samples

        self.estimators = []
        self.estimator_weights = []

        y_signed = 2 * y - 1

        for _ in range(self.n_estimators):
            stump = DecisionStump()
            stump.fit(X, y, sample_weight=weights)

            predictions = stump.predict(X)
            pred_signed = 2 * predictions - 1

            error = np.sum(weights[predictions != y])

            # A weak learner must outperform random guessing.
            if error >= 0.5:
                break

            # Avoid log(0)
            error = np.clip(error, 1e-10, 1 - 1e-10)

            alpha = (
                0.5 * np.log((1 - error) / error)
                * self.learning_rate
            )

            weights *= np.exp(
                -alpha * y_signed * pred_signed
            )

            weights /= np.sum(weights)

            self.estimators.append(stump)
            self.estimator_weights.append(alpha)
            self.weights.append(weights.copy())  # Store the weights after each iteration

            # Stop if the stump classifies everything correctly.
            if error <= 1e-10:
                break

        if not self.estimators:
            raise ValueError("No usable weak learner was found.")

        return self

    def predict(self, X):
        scores = np.zeros(len(X))

        for stump, alpha in zip(
            self.estimators,
            self.estimator_weights
        ):
            predictions = stump.predict(X)
            scores += alpha * (2 * predictions - 1)

        return (scores > 0).astype(int)