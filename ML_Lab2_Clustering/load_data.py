"""Step 1: ECG csv files -> results/ecg_raw.csv"""
import pandas as pd
from config import *

def read(files, name):
    d = pd.concat([pd.read_csv(DATA/f, header=None) for f in files], ignore_index=True)
    d = d.rename(columns={187: "label"}); d["label"] = d["label"].astype(int)
    d = d.copy(); d["dataset"] = name
    if N_PER_DATASET and len(d) > N_PER_DATASET:       # stratified sample, keeps class proportions
        d = d.groupby("label", group_keys=False).sample(frac=N_PER_DATASET/len(d), random_state=SEED)
    return d

def main():
    df = pd.concat([read(["mitbih_train.csv", "mitbih_test.csv"], "mitbih"),
                    read(["ptbdb_normal.csv", "ptbdb_abnormal.csv"], "ptbdb")], ignore_index=True)
    df.to_csv(RES/"ecg_raw.csv", index=False)
    print(df.groupby(["dataset", "label"]).size())

if __name__ == "__main__":
    main()
