# Experiment 05: Effect of learning rate

import pandas as pd

from src.data.load_data import load_covertype_data

from src.models.standard_ada import StandardAdaBoost

from src.evaluation.metrics import evaluate_model
from src.evaluation.visualization import plot_learning_rate

def main():
    # Load Covertype dataset
    X_train, X_test, y_train, y_test = load_covertype_data(
        train_size=10000,
        test_size=2000,
        random_state=42
    )

    # Learning rates to test
    learning_rates = [
        0.01,
        0.05,
        0.1,
        0.2,
        0.5,
        0.75,
        1.0
    ]

    # Fixed number of estimators
    n_estimators = 50

    results = []

    for learning_rate in learning_rates:

        print(f"\n{'=' * 50}")
        print(f"Learning Rate: {learning_rate}")
        print(f"{'=' * 50}")

        model = StandardAdaBoost(
            n_estimators=n_estimators,
            learning_rate=learning_rate
        )

        metrics = evaluate_model(
            model,
            X_train,
            X_test,
            y_train,
            y_test,
            model_name="Standard AdaBoost",
            experiment_name="learning_rate",
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            dataset="Covertype"
        )

        results.append({
            "model": "Standard AdaBoost",
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            **metrics
        })

        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
        print(
            f"Training Time: "
            f"{metrics['training_time']:.4f} seconds"
        )

    results_df = pd.DataFrame(results)

    print("\nExperiment 4 Results:")
    print(results_df.to_string(index=False))

    plot_learning_rate(results_df)

    print("\nExperiment 4 completed!")


if __name__ == "__main__":
    main()