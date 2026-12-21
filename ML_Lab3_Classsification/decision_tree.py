"""Step 4: baseline Decision Tree -> result_csv/04_*.csv, model/dt_base_<dataset>.pkl"""
import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from preprocess import load_split
from config import *


def main():
    for ds in CLASSES:
        train, test = load_split(ds)
        model = DecisionTreeClassifier(random_state=SEED).fit(train[FEATURES], train["Label"])
        joblib.dump(model, MODEL / f"dt_base_{ds}.pkl")
        result = pd.DataFrame([{
            "train_accuracy": model.score(train[FEATURES], train["Label"]),
            "test_accuracy": model.score(test[FEATURES], test["Label"]),
            "depth": model.get_depth(), "leaves": model.get_n_leaves()}])
        result.to_csv(CSV / f"04_baseline_{ds}.csv", index=False)
        print(ds); print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
