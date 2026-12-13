"""Step 2: smoothing filter + feature extraction -> results/ecg_features.csv"""
import numpy as np, pandas as pd
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import skew, kurtosis
from config import *

def features(x):
    f = {}
    f["mean"], f["std"] = x.mean(), x.std()
    f["skew"], f["kurt"] = skew(x), kurtosis(x)
    f["max_pos"] = x.argmax() / len(x)
    f["energy"] = (x**2).sum() / len(x)
    f["zero_frac"] = (x < 0.02).mean()          # padded tail of the beat
    f["last_nonzero"] = (np.nonzero(x > 0.02)[0].max() if (x > 0.02).any() else 0) / len(x)  # beat length
    pk, pr = find_peaks(x, prominence=0.1)
    f["n_peaks"] = len(pk)
    f["peak_prom_max"] = pr["prominences"].max() if len(pk) else 0
    f["slope_max"] = np.abs(np.diff(x)).max()
    f["slope_mean"] = np.abs(np.diff(x)).mean()
    sp = np.abs(np.fft.rfft(x - x.mean()))**2; sp /= sp.sum() + 1e-12
    bands = np.array_split(sp[1:], 6)
    for i, b in enumerate(bands): f[f"fft_b{i}"] = b.sum()
    for i, seg in enumerate(np.array_split(x, 8)):   # coarse shape (8 segments)
        f[f"seg{i}"] = seg.mean()
    return f

def main():
    df = pd.read_csv(RES/"ecg_raw.csv")
    X = df.iloc[:, :187].values
    Xf = savgol_filter(X, 7, 3, axis=1)              # remove high-frequency noise
    feats = pd.DataFrame([features(r) for r in Xf])
    out = pd.concat([feats, df[["label", "dataset"]]], axis=1)
    out.to_csv(RES/"ecg_features.csv", index=False)
    pd.DataFrame(Xf).assign(label=df.label, dataset=df.dataset).to_csv(RES/"ecg_filtered.csv", index=False)
    print("features:", feats.shape)

if __name__ == "__main__":
    main()
