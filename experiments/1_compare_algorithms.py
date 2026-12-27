import pandas as pd

from src.data.load_data import load_covertype_data

from src.models.standard_ada import StandardAdaBoost
from src.models.simple_ada import SimpleAdaBoost

from src.evaluation.metrics import evaluate_model

from src.evaluation.visualization import (
    plot_model_comparison,
    plot_confusion_matrix
)


def main():

    X_train, X_test, y_train, y_test = load_covertype_data(
        train_size=10000,
        test_size=2000,
        random_state=42
    )

    models = {
        "Standard AdaBoost": StandardAdaBoost(
            n_estimators=50
        ),
        "Simple AdaBoost": SimpleAdaBoost(
            n_estimators=50
        )
    }

    results = []

    for model_name, model in models.items():

        print(f"\nEvaluating {model_name}...")

        # Train and evaluate
        metrics = evaluate_model(
            model,
            X_train,
            X_test,
            y_train,
            y_test,
            model_name=model_name,
            experiment_name="model_comparison",
            n_estimators=50,
            dataset="Covertype"
        )

        results.append({
            "model": model_name,
            **metrics
        })

        # Model is already trained
        predictions = model.predict(X_test)

        # Generate confusion matrix
        plot_confusion_matrix(
            y_test,
            predictions,
            model_name
        )

    results_df = pd.DataFrame(results)

    plot_model_comparison(results_df)


if __name__ == "__main__":
    main()