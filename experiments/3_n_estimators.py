import pandas as pd

from src.data.load_data import load_covertype_data

from src.models.standard_ada import StandardAdaBoost
from src.models.simple_ada import SimpleAdaBoost

from src.evaluation.metrics import evaluate_model
from src.evaluation.visualization import plot_n_estimators, plot_confusion_matrix

def main():
    # Load Covertype dataset
    X_train, X_test, y_train, y_test = load_covertype_data(
        train_size=10000,
        test_size=2000,
        random_state=42
    )

    # Number of weak learners to test
    n_estimators_values = [10, 25, 50, 100, 200, 500]

    results = []

    for n_estimators in n_estimators_values:

        print(f"\n{'=' * 50}")
        print(f"Number of estimators: {n_estimators}")
        print(f"{'=' * 50}")

        # Create fresh models
        models = {
            "Simple AdaBoost": SimpleAdaBoost(
                n_estimators=n_estimators
            ),
            "Standard AdaBoost": StandardAdaBoost(
                n_estimators=n_estimators
            )
        }

        for name, model in models.items():

            print(f"\nTraining {name}...")

            metrics = evaluate_model(
                model,
                X_train,
                X_test,
                y_train,
                y_test,
                model_name=name,
                experiment_name="n_estimators",
                n_estimators=n_estimators,
                dataset="Covertype"
            )

            results.append({
                "model": name,
                "n_estimators": n_estimators,
                **metrics
            })

            if n_estimators in [25, 50, 100]:

                predictions = model.predict(X_test)

                plot_confusion_matrix(
                    y_test,
                    predictions,
                    f"{name}_{n_estimators}_estimators"
                )
            
            print(f"Accuracy: {metrics['accuracy']:.4f}")
            print(f"F1 Score: {metrics['f1_score']:.4f}")
            print(
                f"Training Time: "
                f"{metrics['training_time']:.4f} seconds"
            )

    results_df = pd.DataFrame(results)

    print("\nExperiment 04 Results:")
    print(results_df.to_string(index=False))

    plot_n_estimators(results_df)

    print("\nExperiment 3 completed!")


if __name__ == "__main__":
    main()