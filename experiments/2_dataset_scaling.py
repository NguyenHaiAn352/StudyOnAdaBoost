# Run classifiers on datasets of varying sizes
# and compare their performance

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from src.data.load_data import load_covertype_data
from src.models.standard_ada import StandardAdaBoost
from src.models.simple_ada import SimpleAdaBoost

from src.evaluation.metrics import evaluate_model
from src.evaluation.visualization import plot_dataset_scaling


def main():
    # Load the Covertype dataset
    X_train, X_test, y_train, y_test = X_train, X_test, y_train, y_test = load_covertype_data(
    train_size=100000,
    test_size=2000,
    random_state=42
)

    # Define different dataset sizes to test
    dataset_sizes = [1000, 5000, 10000, 20000, 50000, 100000]

    # Initialize models
    models = {
        "Standard AdaBoost": StandardAdaBoost(n_estimators=50),
        "Simple AdaBoost": SimpleAdaBoost(n_estimators=50),
    }

    results = []

    # Shuffle training data once so larger subsets
    # contain the smaller subsets
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X_train))

    X_train = X_train[indices]
    y_train = y_train[indices]

    # Evaluate each model on datasets of varying sizes
    for size in dataset_sizes:

        if size > len(X_train):
            print(f"Skipping {size}: not enough training samples.")
            continue

        print(f"\n{'=' * 50}")
        print(f"Dataset size: {size}")
        print(f"{'=' * 50}")

        X_subset = X_train[:size]
        y_subset = y_train[:size]

        for name, model in models.items():

            print(f"\nTraining {name}...")

            metrics = evaluate_model(
                model,
                X_subset,
                X_test,
                y_subset,
                y_test,
                model_name=name,
                experiment_name="dataset_scaling",
                n_estimators=50,
                dataset="Covertype"
            )

            results.append({
                "model": name,
                "dataset_size": size,
                **metrics
            })

            print(f"Accuracy: {metrics['accuracy']:.4f}")
            print(f"F1 Score: {metrics['f1_score']:.4f}")
            print(
                f"Training Time: "
                f"{metrics['training_time']:.4f} seconds"
            )

    # Save results to a DataFrame for visualization
    results_df = pd.DataFrame(results)

    if results_df.empty:
        print("No experiments were completed.")
        return

    print("\nExperiment Results:")
    print(results_df.to_string(index=False))

    # Generate visualization
    plot_dataset_scaling(results_df)

    print("\nDataset scaling experiment completed!")


if __name__ == "__main__":
    main()