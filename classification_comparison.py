"""
Reproducible comparison of supervised classification models.

Dataset: Breast Cancer Wisconsin (Diagnostic), bundled with scikit-learn.
Target: malignant (0) vs benign (1).
The test set is held out until model selection is complete.
Hyperparameter tuning uses 5-fold stratified CV on the training set only.
"""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def make_pipeline(model, scale=False):
    """Build preprocessing + estimator pipeline to avoid data leakage."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", model))
    return Pipeline(steps)


def main():
    warnings.filterwarnings("ignore", category=UserWarning)

    # 1. Load a well-documented binary tabular classification dataset.
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    # Original sklearn target: 0=malignant, 1=benign.
    y = dataset.target
    class_names = ["malignant", "benign"]

    print("DATASET")
    print(f"Rows: {X.shape[0]} | Features: {X.shape[1]}")
    print("Class counts:")
    print(y.map({0: "malignant", 1: "benign"}).value_counts().to_string())
    print(f"Positive class for precision/recall: benign (label=1)")

    # 2. One stratified hold-out split; preserve class proportions.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    cv = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )

    # 3. Define four required supervised models.
    # Scaling is performed inside pipelines for LR and SVM.
    model_pipelines = {
        "Logistic Regression": make_pipeline(
            LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
            scale=True,
        ),
        "Decision Tree": make_pipeline(
            DecisionTreeClassifier(random_state=RANDOM_STATE)
        ),
        "Random Forest": make_pipeline(
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)
        ),
        "SVM (RBF)": make_pipeline(
            SVC(probability=True, random_state=RANDOM_STATE),
            scale=True,
        ),
    }

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    # 4. Hyperparameter tuning for at least two models.
    # All searches are restricted to training data and use the same CV.
    param_grids = {
        "Logistic Regression": {
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
            "classifier__class_weight": [None, "balanced"],
        },
        "Random Forest": {
            "classifier__n_estimators": [200, 400],
            "classifier__max_depth": [None, 5, 10],
            "classifier__min_samples_leaf": [1, 2],
            "classifier__max_features": ["sqrt", 0.8],
        },
    }

    best_models = {}
    tuning_summary = []

    for name, pipeline in model_pipelines.items():
        if name in param_grids:
            print(f"\nTuning {name}...")
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grids[name],
                scoring="f1",
                cv=cv,
                n_jobs=1,
                refit=True,
                return_train_score=True,
            )
            search.fit(X_train, y_train)
            best_models[name] = search.best_estimator_
            tuning_summary.append({
                "Model": name,
                "Best CV F1": search.best_score_,
                "Best parameters": str(search.best_params_),
            })
            print(f"Best CV F1: {search.best_score_:.4f}")
            print(f"Best parameters: {search.best_params_}")
        else:
            best_models[name] = pipeline

    # 5. Evaluate each selected model with 5-fold CV on training set.
    # CV results are diagnostic; final generalisation estimate is test set.
    rows = []
    for name, model in best_models.items():
        cv_results = cross_validate(
            model, X_train, y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=1,
        )
        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        # All four models support predict_proba in this project.
        test_prob = model.predict_proba(X_test)[:, 1]

        rows.append({
            "Model": name,
            "CV Accuracy": cv_results["test_accuracy"].mean(),
            "CV Precision": cv_results["test_precision"].mean(),
            "CV Recall": cv_results["test_recall"].mean(),
            "CV F1": cv_results["test_f1"].mean(),
            "CV ROC-AUC": cv_results["test_roc_auc"].mean(),
            "Train Accuracy": accuracy_score(y_train, train_pred),
            "Test Accuracy": accuracy_score(y_test, test_pred),
            "Test Precision": precision_score(y_test, test_pred, zero_division=0),
            "Test Recall": recall_score(y_test, test_pred, zero_division=0),
            "Test F1": f1_score(y_test, test_pred, zero_division=0),
            "Test ROC-AUC": roc_auc_score(y_test, test_prob),
        })

        # Save a confusion matrix for every model.
        cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names
        )
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plt.savefig(OUTPUT_DIR / f"confusion_matrix_{safe_name}.png", dpi=150)
        plt.close()

    results = pd.DataFrame(rows).sort_values(
        by=["Test F1", "Test ROC-AUC"], ascending=False
    )
    results.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    if tuning_summary:
        pd.DataFrame(tuning_summary).to_csv(
            OUTPUT_DIR / "tuning_summary.csv", index=False
        )

    print("\nMODEL COMPARISON (sorted by test F1)")
    print(results.round(4).to_string(index=False))

    # 6. Recommend using held-out test metrics, CV consistency and overfitting gap.
    results["Accuracy Gap"] = results["Train Accuracy"] - results["Test Accuracy"]
    best = results.iloc[0]
    print("\nRECOMMENDATION")
    print(
        f"Top model by held-out test F1: {best['Model']} "
        f"(F1={best['Test F1']:.4f}, ROC-AUC={best['Test ROC-AUC']:.4f})."
    )
    print(
        f"Its train-test accuracy gap is {best['Accuracy Gap']:.4f}. "
        "Consider this gap together with cross-validation scores when judging overfitting."
    )
    print(
        "The target classes are not perfectly balanced. Stratified splitting and "
        "StratifiedKFold preserve class proportions; precision, recall and F1 "
        "are reported alongside accuracy."
    )

    # Save the exact split class proportions for documentation.
    balance = pd.DataFrame({
        "Partition": ["Full dataset", "Training set", "Test set"],
        "Malignant (0)": [
            int((y == 0).sum()), int((y_train == 0).sum()), int((y_test == 0).sum())
        ],
        "Benign (1)": [
            int((y == 1).sum()), int((y_train == 1).sum()), int((y_test == 1).sum())
        ],
    })
    balance.to_csv(OUTPUT_DIR / "class_balance.csv", index=False)
    print("\nSaved results and confusion-matrix plots in the outputs/ folder.")


if __name__ == "__main__":
    main()
