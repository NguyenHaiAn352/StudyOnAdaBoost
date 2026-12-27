import numpy as np


# Old version; threshold search was implemented through brute forcing, which will become expensive as dataset grows

# class DecisionStump:
#     def __init__(self):
#         self.feature_index = None
#         self.threshold = None
#         self.left_class = None
#         self.right_class = None

#     def fit(self, X, y, sample_weight=None):
#         X = np.asarray(X)
#         y = np.asarray(y)

#         n_samples, n_features = X.shape

#         if sample_weight is None:
#             sample_weight = np.ones(n_samples) / n_samples
#         else:
#             sample_weight = np.asarray(sample_weight)

#         best_error = float("inf")

#         for feature in range(n_features):
#             values = np.unique(X[:, feature])

#             # Candidate thresholds include the outer intervals.
#             thresholds = [-np.inf]
#             thresholds.extend(
#                 (values[:-1] + values[1:]) / 2
#             )
#             thresholds.append(np.inf)

#             for threshold in thresholds:
#                 left_mask = X[:, feature] <= threshold
#                 right_mask = ~left_mask

#                 for left_class, right_class in [(0, 1), (1, 0)]:
#                     predictions = np.where(
#                         left_mask, left_class, right_class
#                     )

#                     error = np.sum(
#                         sample_weight[predictions != y]
#                     )

#                     if error < best_error:
#                         best_error = error
#                         self.feature_index = feature
#                         self.threshold = threshold
#                         self.left_class = left_class
#                         self.right_class = right_class

#         return self

#     def predict(self, X):
#         X = np.asarray(X)

#         return np.where(
#             X[:, self.feature_index] <= self.threshold,
#             self.left_class,
#             self.right_class
#         )

import numpy as np


class DecisionStump:
    def __init__(self):
        self.feature_index = None
        self.threshold = None
        self.left_class = None
        self.right_class = None
        self.best_error = None

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        n_samples, n_features = X.shape

        if n_samples == 0 or n_features == 0:
            raise ValueError("X must contain samples and features.")

        if y.shape != (n_samples,):
            raise ValueError("y must contain one label per sample.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("DecisionStump supports binary labels 0 and 1.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        # Initialize sample weights
        if sample_weight is None:
            weights = np.full(n_samples, 1.0 / n_samples)
        else:
            weights = np.asarray(sample_weight, dtype=float)

            if weights.shape != (n_samples,):
                raise ValueError("Invalid sample_weight shape.")

            if not np.all(np.isfinite(weights)) or np.any(weights < 0):
                raise ValueError("Sample weights must be finite and nonnegative.")

            total_weight = weights.sum()

            if total_weight <= 0:
                raise ValueError("Sample weights must have a positive sum.")

            weights = weights / total_weight

        best_error = np.inf

        # Reset parameters when fitting again
        self.feature_index = None
        self.threshold = None
        self.left_class = None
        self.right_class = None

        for feature in range(n_features):

            # Sort samples by feature value
            order = np.argsort(X[:, feature], kind="mergesort")

            values = X[order, feature]
            labels = y[order]
            sorted_weights = weights[order]

            # Weighted class indicators
            weights_0 = sorted_weights * (labels == 0)
            weights_1 = sorted_weights * (labels == 1)

            # Cumulative class weights
            cumulative_0 = np.cumsum(weights_0)
            cumulative_1 = np.cumsum(weights_1)

            total_0 = cumulative_0[-1]
            total_1 = cumulative_1[-1]

            # Candidate split positions:
            # 0 means everything goes right.
            # n_samples means everything goes left.
            valid_positions = np.concatenate((
                [0],
                np.flatnonzero(values[:-1] < values[1:]) + 1,
                [n_samples]
            ))

            # Weights on the left of each split
            left_0 = np.zeros(len(valid_positions))
            left_1 = np.zeros(len(valid_positions))

            nonzero = valid_positions > 0

            left_0[nonzero] = cumulative_0[
                valid_positions[nonzero] - 1
            ]

            left_1[nonzero] = cumulative_1[
                valid_positions[nonzero] - 1
            ]

            # Weights on the right
            right_0 = total_0 - left_0
            right_1 = total_1 - left_1

            # Direction A:
            # Left predicts 0, right predicts 1
            errors_01 = left_1 + right_0

            # Direction B:
            # Left predicts 1, right predicts 0
            errors_10 = left_0 + right_1

            # Find best split for each direction
            index_01 = np.argmin(errors_01)
            index_10 = np.argmin(errors_10)

            if errors_01[index_01] <= errors_10[index_10]:
                index = index_01
                error = errors_01[index]
                left_class = 0
                right_class = 1
            else:
                index = index_10
                error = errors_10[index]
                left_class = 1
                right_class = 0

            if error < best_error:
                best_error = error

                position = valid_positions[index]

                if position == 0:
                    threshold = -np.inf

                elif position == n_samples:
                    threshold = np.inf

                else:
                    left_value = values[position - 1]
                    right_value = values[position]

                    # Overflow-resistant midpoint
                    threshold = (
                        left_value / 2.0
                        + right_value / 2.0
                    )

                self.feature_index = feature
                self.threshold = threshold
                self.left_class = left_class
                self.right_class = right_class

        self.best_error = best_error

        return self

    def predict(self, X):
        if self.feature_index is None:
            raise ValueError("DecisionStump must be fitted before prediction.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] <= self.feature_index:
            raise ValueError("X has insufficient features.")

        return np.where(
            X[:, self.feature_index] <= self.threshold,
            self.left_class,
            self.right_class
        )