"""Step 1: ECG csv files -> result_csv/01_data_summary.csv"""
import pandas as pd
from config import *


def read(*files):
    for f in files:
        if not (DATA / f).exists():
            raise SystemExit(f"Data file not found: {DATA / f}")
    df = pd.concat([pd.read_csv(DATA / f, header=None) for f in files], ignore_index=True)
    df.columns = FEATURES + ["Label"]
    df["Label"] = df["Label"].astype(int)
    return df


def load():
    """คืนข้อมูลดิบของแต่ละชุด"""
    return {"mitbih_train": read("mitbih_train.csv"), "mitbih_test": read("mitbih_test.csv"),
            "ptbdb": read("ptbdb_normal.csv", "ptbdb_abnormal.csv")}


def main():
    summary = pd.DataFrame({name: df["Label"].value_counts() for name, df in load().items()})
    summary = summary.sort_index().fillna(0).astype(int)
    summary.to_csv(CSV / "01_data_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
