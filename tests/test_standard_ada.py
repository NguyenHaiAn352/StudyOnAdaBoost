import numpy as np

from src.models.stump import DecisionStump
from src.models.standard_ada import StandardAdaBoost

def test_weight_update():
    # Create a simple dataset
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([0, 0, 1, 1, 1])

    # Initialize and fit the StandardAdaBoost
    ada = StandardAdaBoost(n_estimators=3)
    ada.fit(X, y)

    # Check if the weights are updated correctly after fitting
    assert np.all(ada.weights > 0), "Sample weights should be positive after fitting."

def test_predict():
    # Create a simple dataset
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([0, 0, 1, 1, 1])

    # Initialize and fit the StandardAdaBoost
    ada = StandardAdaBoost(n_estimators=3)
    ada.fit(X, y)

    # Make predictions
    predictions = ada.predict(X)

    # Check if predictions are in the expected range (0 or 1)
    assert np.all(np.isin(predictions, [0, 1])), "Predictions should be either 0 or 1."