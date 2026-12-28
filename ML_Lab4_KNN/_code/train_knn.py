## Scale the data, choose K on validation, then evaluate once on test
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
K_VALUES = [3, 5, 7, 11, 15, 21]


def get_scores(y_true, y_pred):
    ## "macro" gives every class the same weight
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def run_experiment(name, data, class_names):
    X_train, y_train, X_val, y_val, X_test, y_test = data
    print(f"train {len(y_train):,} | validation {len(y_val):,} | test {len(y_test):,}")

    ## Fit the scaler on training data only
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    ## Try each K and keep the best one (a tie keeps the smaller K)
    val_scores = {}
    best_k, best_model = None, None
    for k in K_VALUES:
        model = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
        val_scores[k] = f1_score(y_val, model.predict(X_val), average="macro")
        print(f"K={k:<2}  validation macro F1 = {val_scores[k]:.4f}")
        if best_k is None or val_scores[k] > val_scores[best_k]:
            best_k, best_model = k, model

    ## Final test, compared with always guessing the most common class
    y_pred = best_model.predict(X_test)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    scores = get_scores(y_test, y_pred)
    baseline_scores = get_scores(y_test, baseline.predict(X_test))
    print(f"Best K={best_k} | test accuracy {scores['accuracy']:.4f}"
          f" | test macro F1 {scores['f1_macro']:.4f}")

    ## Save tables
    (ROOT / "_evaluation").mkdir(exist_ok=True)
    (ROOT / "_result").mkdir(exist_ok=True)
    report = classification_report(y_test, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(ROOT / "_evaluation" / f"{name}_report.csv")
    pd.DataFrame({"actual": y_test, "predicted": y_pred}).to_csv(
        ROOT / "_result" / f"{name}_predictions.csv", index=False)

    return {
        "name": name,
        "class_names": class_names,
        "best_k": best_k,
        "val_scores": val_scores,
        "scores": scores,
        "baseline": baseline_scores,
        "matrix": confusion_matrix(y_test, y_pred),
    }
