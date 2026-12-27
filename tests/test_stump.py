import numpy as np
from src.models.stump import DecisionStump

def test_find_best_split():
    # Create a simple dataset
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([0, 0, 1, 1, 1])

    # Initialize and fit the DecisionStump
    stump = DecisionStump()
    stump.fit(X, y)

    # Check if the best split is found correctly
    assert stump.feature_index == 0, f"Expected feature index 0, but got {stump.feature_index}"
    assert stump.threshold == 2.5, f"Expected threshold 2.5, but got {stump.threshold}"
    assert stump.left_class == 0, f"Expected left class 0, but got {stump.left_class}"
    assert stump.right_class == 1, f"Expected right class 1, but got {stump.right_class}"

def test_decision_stump_fit_predict():
    # Create a simple dataset
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([0, 0, 1, 1, 1])

    # Initialize and fit the DecisionStump
    stump = DecisionStump()
    stump.fit(X, y)

    # Make predictions
    predictions = stump.predict(X)

    # Check if the predictions match the expected output
    expected_predictions = np.array([0, 0, 1, 1, 1])
    assert np.array_equal(predictions, expected_predictions), f"Expected {expected_predictions}, but got {predictions}"