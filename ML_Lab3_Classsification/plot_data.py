"""Step 2: EDA graphs -> result_plot/02_*.png"""
import matplotlib.pyplot as plt
from load_data import load
from config import *


def main():
    data = load()
    for ds, key in [("mitbih", "mitbih_train"), ("ptbdb", "ptbdb")]:
        df, names = data[key], CLASSES[ds]

        df["Label"].value_counts().sort_index().rename(dict(enumerate(names))).plot.bar(rot=0)
        plt.ylabel("Beats"); plt.title(ds); plt.tight_layout()
        plt.savefig(PLOT / f"02_class_count_{ds}.png", dpi=150); plt.close()

        plt.figure(figsize=(8, 4))
        for i, name in enumerate(names):
            plt.plot(df.loc[df["Label"] == i, FEATURES].mean().values, label=name)
        plt.xlabel("Sample"); plt.ylabel("Mean value"); plt.title(ds); plt.legend(); plt.tight_layout()
        plt.savefig(PLOT / f"02_mean_beat_{ds}.png", dpi=150); plt.close()
    print("saved EDA graphs")


if __name__ == "__main__":
    main()
