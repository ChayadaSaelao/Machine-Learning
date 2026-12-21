"""Step 3: train/test -> result_csv/train_<dataset>.csv, test_<dataset>.csv"""
import pandas as pd
from sklearn.model_selection import train_test_split
from load_data import load
from config import *


def main():
    data = load()
    ptb_train, ptb_test = train_test_split(data["ptbdb"], test_size=0.2,
                                           stratify=data["ptbdb"]["Label"], random_state=SEED)
    splits = {"mitbih": (data["mitbih_train"], data["mitbih_test"]),   # Kaggle แบ่งมาให้แล้ว
              "ptbdb": (ptb_train, ptb_test)}
    for ds, (train, test) in splits.items():
        train.to_csv(CSV / f"train_{ds}.csv", index=False)
        test.to_csv(CSV / f"test_{ds}.csv", index=False)
        print(f"{ds}: train {len(train):,}  test {len(test):,}")


def load_split(ds):
    """อ่าน train/test ; ถ้ายังไม่มีไฟล์จะรัน preprocess ให้ก่อน"""
    files = [CSV / f"train_{ds}.csv", CSV / f"test_{ds}.csv"]
    if not all(f.exists() for f in files):
        main()
    return [pd.read_csv(f) for f in files]


if __name__ == "__main__":
    main()
