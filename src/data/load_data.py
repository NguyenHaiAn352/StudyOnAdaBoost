from sklearn.datasets import load_breast_cancer, fetch_covtype
from sklearn.model_selection import train_test_split


def load_breast_cancer_data():

    X,y = load_breast_cancer(return_X_y=True)
    X_train, X_test = X[:400], X[400:]
    y_train, y_test = y[:400], y[400:]


    return X_train, X_test, y_train, y_test


def load_covertype_data(
    train_size=10000,
    test_size=2000,
    random_state=42):
    # Load the Covertype dataset
    X, y = fetch_covtype(return_X_y=True)

    # Convert to binary classification
    y = (y == 1).astype(int)

    # Create stratified train/test subsets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=train_size,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    return X_train, X_test, y_train, y_test
    X, y = fetch_covtype(return_X_y=True)
    y = (y == 1).astype(int)

    # Split the dataset into training and testing sets
    split_index = int(0.8 * len(X))
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    return X_train, X_test, y_train, y_test