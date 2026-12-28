## Save the summary tables and graphs
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  ## save images without opening windows
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent.parent
PLOT_DIR = ROOT / "_plot_result"


def save(figure, filename):
    figure.tight_layout()
    figure.savefig(PLOT_DIR / filename, dpi=150)
    plt.close(figure)


def save_all_plots(results):
    PLOT_DIR.mkdir(exist_ok=True)
    names = [r["name"] for r in results]

    ## Summary tables
    summary = pd.DataFrame([
        {"experiment": r["name"], "best_k": r["best_k"], **r["scores"],
         "baseline_accuracy": r["baseline"]["accuracy"],
         "baseline_f1_macro": r["baseline"]["f1_macro"]}
        for r in results
    ])
    summary.to_csv(ROOT / "_evaluation" / "experiment_summary.csv", index=False)
    pd.DataFrame({r["name"]: r["val_scores"] for r in results}).rename_axis("k").to_csv(
        ROOT / "_evaluation" / "k_comparison.csv")

    ## Validation macro F1 for each K
    figure, axis = plt.subplots(figsize=(7, 4))
    for r in results:
        axis.plot(list(r["val_scores"]), [v * 100 for v in r["val_scores"].values()],
                  marker="o", label=r["name"])
    axis.set(xlabel="K", ylabel="Validation macro F1 (%)", ylim=(0, 100))
    axis.legend()
    save(figure, "k_comparison.png")

    ## KNN against the baseline
    table = pd.DataFrame({
        "KNN": [r["scores"]["f1_macro"] * 100 for r in results],
        "Baseline": [r["baseline"]["f1_macro"] * 100 for r in results],
    }, index=names)
    figure, axis = plt.subplots(figsize=(7, 4))
    table.plot.bar(ax=axis, rot=0, ylim=(0, 100), ylabel="Test macro F1 (%)")
    save(figure, "experiment_comparison.png")

    ## Confusion matrices: each actual-class row adds up to 100%
    figure, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    for axis, r in zip(axes, results):
        percent = r["matrix"] / r["matrix"].sum(axis=1, keepdims=True) * 100
        display = ConfusionMatrixDisplay(percent, display_labels=r["class_names"])
        display.plot(ax=axis, cmap="Blues", values_format=".1f", colorbar=False,
                     im_kw={"vmin": 0, "vmax": 100})
        axis.set_title(r["name"])
    save(figure, "confusion_matrices.png")
