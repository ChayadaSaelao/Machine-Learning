"""Step 6: test + compare models -> result_csv/06_*.csv, result_plot/06_*.png"""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             precision_recall_fscore_support)
import decision_tree
import fine_tune
from preprocess import load_split
from config import *


def main():
    if not all((MODEL / f"dt_base_{ds}.pkl").exists() for ds in CLASSES):
        decision_tree.main()
    if not all((MODEL / f"dt_best_{ds}.pkl").exists() for ds in CLASSES):
        fine_tune.main()

    rows = []
    for ds, names in CLASSES.items():
        _, test = load_split(ds)
        y, labels = test["Label"], list(range(len(names)))
        for kind in ["base", "best"]:
            model = joblib.load(MODEL / f"dt_{kind}_{ds}.pkl")
            pred = model.predict(test[FEATURES])
            name = "baseline" if kind == "base" else "tuned"
            p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
            rows.append(dict(dataset=ds, model=name, accuracy=accuracy_score(y, pred),
                             precision=p, recall=r, f1=f1,
                             depth=model.get_depth(), leaves=model.get_n_leaves()))
            report = classification_report(y, pred, labels=labels, target_names=names,
                                           output_dict=True, zero_division=0)
            pd.DataFrame(report).T.to_csv(CSV / f"06_report_{ds}_{name}.csv")
            ConfusionMatrixDisplay.from_predictions(y, pred, labels=labels, display_labels=names,
                                                    cmap="Blues", values_format="d")
            plt.title(f"{ds} ({name})"); plt.tight_layout()
            plt.savefig(PLOT / f"06_confusion_{ds}_{name}.png", dpi=150); plt.close()

    result = pd.DataFrame(rows)
    result.to_csv(CSV / "06_compare_models.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
