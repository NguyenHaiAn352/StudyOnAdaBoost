import os

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from sklearn.metrics import confusion_matrix

OUTPUT_DIR = "results/figures"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def plot_model_comparison(df):
    """
    Compare models using accuracy, F1-score,
    and training time.

    Expected columns:
        model, accuracy, f1_score, training_time, prediction_time
    """

    metrics = [
        ("accuracy", "Accuracy"),
        ("f1_score", "F1 Score"),
        ("training_time", "Training Time (seconds)"),
        ("prediction_time", "Prediction Time (seconds)")
    ]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    for ax, (column, title) in zip(axes, metrics):

        sns.barplot(
            data=df,
            x="model",
            y=column,
            ax=ax
        )

        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)

        if column in ["accuracy", "f1_score"]:
            ax.set_ylim(0.0, 1.0)
            # ax.set_yticks(
            #     [0.90, 0.92, 0.94, 0.96, 0.98, 1.00]
            # )

        # Zoom in on training and prediction time
        if column in ["training_time"]:
            ax.set_ylim(0.0, 2)
            # ax.set_yticks(
            #     [0.90, 0.92, 0.94, 0.96, 0.98, 1.00]
            # )

        if column in ["prediction_time"]:
                    ax.set_ylim(0.0, 0.002)
                    # ax.set_yticks(
                    #     [0.90, 0.92, 0.94, 0.96, 0.98, 1.00]
                    # )
        

        # Display values above bars
        for container in ax.containers:
            ax.bar_label(
                container,
                fmt="%.4f" if column != "training_time" else "%.2f",
                padding=3
            )

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/model_comparison.png",
        dpi=300
    )

    plt.close()

def plot_dataset_scaling(df):
    """
    Visualize dataset scaling performance.

    Required columns:
        model, dataset_size, training_time,
        f1_score, accuracy
    """

    # Create figure with GridSpec
    fig = plt.figure(figsize=(15, 10))

    gs = fig.add_gridspec(
        2, 4,
        hspace=0.45,
        wspace=0.5
    )

    # Top row: two graphs
    ax_time = fig.add_subplot(gs[0, 0:2])
    ax_f1 = fig.add_subplot(gs[0, 2:4])

    # Three graphs: center bottom graph
    ax_accuracy = fig.add_subplot(gs[1, 1:3])

    plots = [
        (ax_time, "training_time",
            "Training Time vs Dataset Size",
            "Training Time (seconds)"),

        (ax_f1, "f1_score",
            "Test F1 Score vs Dataset Size",
            "F1 Score"),

        (ax_accuracy, "accuracy",
            "Accuracy vs Dataset Size",
            "Accuracy")
    ]

    dataset_sizes = sorted(df["dataset_size"].unique())

    for ax, column, title, ylabel in plots:

        sns.lineplot(
            data=df,
            x="dataset_size",
            y=column,
            hue="model",
            marker="o",
            ax=ax
        )

        ax.set_title(title, fontsize=12, pad=12)
        ax.set_xlabel("Number of Training Samples")
        ax.set_ylabel(ylabel)

        # Logarithmic X-axis
        ax.set_xscale("log")

        # Display actual dataset sizes
        ax.set_xticks(dataset_sizes)
        ax.set_xticklabels(
            [f"{int(size):,}" for size in dataset_sizes],
            rotation=30,
            ha="right"
        )

        # Add grid
        ax.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

        # Appropriate limits for classification metrics
        if column in ["accuracy", "f1_score"]:
            ax.set_ylim(0, 1.05)

        # Legend
        ax.legend(
            title="Model",
            loc="best",
            fontsize=9
        )

    # Save figure
    fig.savefig(
        f"{OUTPUT_DIR}/dataset_scaling.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_n_estimators(df):
    """
    Visualize the effect of the number of estimators.

    Expected columns:
        model
        n_estimators
        accuracy
        f1_score
        training_time
    """
    # Create figure
    fig = plt.figure(figsize=(15, 10))

    # 2 rows, 4 columns
    gs = fig.add_gridspec(
        2, 4,
        hspace=0.45,
        wspace=0.5
    )

    # Top row
    ax_accuracy = fig.add_subplot(gs[0, 0:2])
    ax_f1 = fig.add_subplot(gs[0, 2:4])

    # # Bottom row (centered)
    # ax_time = fig.add_subplot(gs[1, 1:3])

    plots = [
        (
            ax_accuracy,
            "accuracy",
            "Accuracy vs Number of Estimators",
            "Accuracy"
        ),
        (
            ax_f1,
            "f1_score",
            "F1 Score vs Number of Estimators",
            "F1 Score"
        )
        # (
        #     ax_time,
        #     "training_time",
        #     "Training Time vs Number of Estimators",
        #     "Training Time (seconds)"
        # )
    ]

    estimator_values = sorted(df["n_estimators"].unique())

    for ax, column, title, ylabel in plots:

        sns.lineplot(
            data=df,
            x="n_estimators",
            y=column,
            hue="model",
            marker="o",
            ax=ax
        )

        ax.set_title(title, fontsize=12, pad=12)
        ax.set_xlabel("Number of Estimators")
        ax.set_ylabel(ylabel)

        # Display tested estimator values
        ax.set_xticks(estimator_values)

        ax.tick_params(
            axis="x",
            rotation=30
        )

        # Add grid
        ax.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

        # Set classification metric limits
        if column in ["accuracy", "f1_score"]:
            ax.set_ylim(0, 1.05)

        # Legend
        ax.legend(
            title="Model",
            loc="best",
            fontsize=9
        )

    # Save visualization
    fig.savefig(
        f"{OUTPUT_DIR}/n_estimators_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_learning_rate(df):
    """
    Visualize the effect of learning rate on AdaBoost.

    Expected columns:
        model
        learning_rate
        accuracy
        f1_score
        training_time
    """

    # Create figure
    fig = plt.figure(figsize=(15, 10))

    # Create a 2-row, 4-column grid
    gs = fig.add_gridspec(
        2, 4,
        hspace=0.45,
        wspace=0.5
    )

    # Top row: Accuracy and F1 Score
    ax_accuracy = fig.add_subplot(gs[0, 0:2])
    ax_f1 = fig.add_subplot(gs[0, 2:4])

    # # Bottom row: Training Time (centered)
    # ax_time = fig.add_subplot(gs[1, 1:3])

    plots = [
        (
            ax_accuracy,
            "accuracy",
            "Accuracy vs Learning Rate",
            "Accuracy"
        ),
        (
            ax_f1,
            "f1_score",
            "F1 Score vs Learning Rate",
            "F1 Score"
        )
        # (
        #     ax_time,
        #     "training_time",
        #     "Training Time vs Learning Rate",
        #     "Training Time (seconds)"
        # )
    ]

    learning_rates = sorted(df["learning_rate"].unique())

    for ax, column, title, ylabel in plots:

        sns.lineplot(
            data=df,
            x="learning_rate",
            y=column,
            hue="model",
            marker="o",
            ax=ax
        )

        ax.set_title(title, fontsize=12, pad=12)
        ax.set_xlabel("Learning Rate")
        ax.set_ylabel(ylabel)

        # Display tested learning rates
        ax.set_xticks(learning_rates)

        ax.tick_params(
            axis="x",
            rotation=30
        )

        # Add grid
        ax.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

        # Set appropriate limits for classification metrics
        if column in ["accuracy", "f1_score"]:
            ax.set_ylim(0, 1.05)

        # Display legend
        ax.legend(
            title="Model",
            loc="best",
            fontsize=9
        )

    # Save figure
    fig.savefig(
        f"{OUTPUT_DIR}/learning_rate_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def plot_confusion_matrix(y_true, y_pred, model_name):
    """
    Plot raw and normalized confusion matrices.

    Binary classification:
        0 = Other cover types
        1 = Cover type 1
    """

    # Calculate confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    # Normalize by actual class
    row_totals = cm.sum(axis=1, keepdims=True)

    cm_normalized = np.divide(
        cm,
        row_totals,
        out=np.zeros_like(cm, dtype=float),
        where=row_totals != 0
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    labels = [
        "Other Cover Types (0)",
        "Cover Type 1 (1)"
    ]

    # Raw confusion matrix
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=axes[0]
    )

    axes[0].set_title("Confusion Matrix (Counts)")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("Actual Label")

    # Normalized confusion matrix
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=labels,
        yticklabels=labels,
        ax=axes[1]
    )

    axes[1].set_title("Confusion Matrix (Normalized)")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("Actual Label")

    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")

    fig.savefig(
        f"{OUTPUT_DIR}/confusion_matrix_{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)