## Read the CSV files and split them into train / validation / test
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "_data"
SEED = 42


def read_csv(filename):
    ## No header row: columns 0-186 are the signal, column 187 is the class
    table = pd.read_csv(DATA_DIR / filename, header=None)
    X = table.iloc[:, :-1].to_numpy(dtype="float32")
    y = table.iloc[:, -1].to_numpy(dtype=int)
    return X, y


def split(X, y, test_size):
    ## stratify keeps the same class ratio in both parts
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def load_mitbih():
    ## The test set is already provided, so only take validation from train
    X, y = read_csv("mitbih_train.csv")
    X_test, y_test = read_csv("mitbih_test.csv")
    X_train, X_val, y_train, y_val = split(X, y, test_size=0.2)
    return X_train, y_train, X_val, y_val, X_test, y_test


def load_ptbdb():
    ## Join both files and remove repeated rows so they cannot leak into test
    table = pd.concat(
        [pd.read_csv(DATA_DIR / name, header=None)
         for name in ("ptbdb_normal.csv", "ptbdb_abnormal.csv")]
    ).drop_duplicates()
    X = table.iloc[:, :-1].to_numpy(dtype="float32")
    y = table.iloc[:, -1].to_numpy(dtype=int)

    ## 60 / 20 / 20
    X_train, X_rest, y_train, y_rest = split(X, y, test_size=0.4)
    X_val, X_test, y_val, y_test = split(X_rest, y_rest, test_size=0.5)
    return X_train, y_train, X_val, y_val, X_test, y_test
