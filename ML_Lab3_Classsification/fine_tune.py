"""Step 5: GridSearchCV -> result_csv/05_*.csv, result_plot/05_*.png, model/dt_best_<dataset>.pkl"""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from preprocess import load_split
from config import *

GRID = {"max_depth": [8, 12, 16, 20, None],
        "min_samples_leaf": [1, 5, 20],
        "criterion": ["gini", "entropy"]}          # 5 x 3 x 2 = 30 ชุด


def main():
    for ds in CLASSES:
        train, _ = load_split(ds)
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        # ข้อมูลไม่สมดุล จึงเลือกโมเดลด้วย F1 (macro)
        search = GridSearchCV(DecisionTreeClassifier(random_state=SEED), GRID, cv=cv,
                              scoring="f1_macro", return_train_score=True, n_jobs=-1, verbose=1)
        search.fit(train[FEATURES], train["Label"])
        joblib.dump(search.best_estimator_, MODEL / f"dt_best_{ds}.pkl")

        res = pd.DataFrame(search.cv_results_)
        res.sort_values("rank_test_score").to_csv(CSV / f"05_grid_search_{ds}.csv", index=False)
        pd.DataFrame([{**search.best_params_, "cv_f1_macro": search.best_score_}]).to_csv(
            CSV / f"05_best_params_{ds}.csv", index=False)

        same = res[(res["param_min_samples_leaf"] == search.best_params_["min_samples_leaf"])
                   & (res["param_criterion"] == search.best_params_["criterion"])]
        names = [str(d) for d in same["param_max_depth"]]
        plt.figure(figsize=(7, 4))
        plt.plot(names, same["mean_train_score"], "o-", label="train")
        plt.plot(names, same["mean_test_score"], "o-", label="validation")
        plt.xlabel("max_depth"); plt.ylabel("F1 (macro)"); plt.title(ds); plt.legend(); plt.tight_layout()
        plt.savefig(PLOT / f"05_depth_curve_{ds}.png", dpi=150); plt.close()

        plt.figure(figsize=(8, 4))
        plt.bar(range(len(FEATURES)), search.best_estimator_.feature_importances_)
        plt.xlabel("Sample position"); plt.ylabel("Importance"); plt.title(ds); plt.tight_layout()
        plt.savefig(PLOT / f"05_feature_importance_{ds}.png", dpi=150); plt.close()
        print(ds, "best:", search.best_params_, f"CV F1 = {search.best_score_:.3f}")


if __name__ == "__main__":
    main()
