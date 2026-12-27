import time
import csv
from pathlib import Path
from datetime import datetime

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Output directory
RESULTS_DIR = BASE_DIR / "results" / "metrics"


def evaluate_model(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    model_name=None,
    experiment_name="model_comparison",
    **parameters
):
    """
    Train and evaluate a model, then save its metrics to CSV.

    Parameters
    ----------
    model : object
        Model implementing fit() and predict().

    X_train, X_test : array-like
        Training and testing features.

    y_train, y_test : array-like
        Training and testing labels.

    model_name : str, optional
        Name of the model being evaluated.

    experiment_name : str
        Name used for the CSV output file.

    **parameters
        Additional experiment parameters, such as:
        dataset_size, n_estimators, learning_rate.

    Returns
    -------
    dict
        Evaluation metrics.
    """

    # Create results directory
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Model name
    if model_name is None:
        model_name = model.__class__.__name__

    # Measure training time
    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    # Measure prediction time
    start = time.perf_counter()

    predictions = model.predict(X_test)

    prediction_time = time.perf_counter() - start

    # Calculate metrics
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "training_time": training_time,
        "prediction_time": prediction_time
    }

    # Prepare record
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model_name,
        "experiment": experiment_name,
        "dataset_size": len(X_train),
        **parameters,
        **metrics
    }

    # CSV output path
    csv_path = RESULTS_DIR / f"{experiment_name}.csv"

    # Check if file exists
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0

    # Save results
    with open(csv_path, mode="a", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=record.keys()
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)

    print(f"[Saved] Results appended to: {csv_path}")

    return metrics