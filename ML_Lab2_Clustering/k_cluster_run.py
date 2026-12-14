"""Runs the whole project:  python k_cluster_run.py [mitbih|ptbdb]   (ไม่ระบุ = รันทั้งสองชุด)"""
import sys, load_data, preprocess, k_mean, evaluation, tune_kmean, plot_result

DATASETS = ["mitbih", "ptbdb"]          # mitbih -> k = 5, ptbdb -> k = 2

if __name__ == "__main__":
    ds = [sys.argv[1]] if len(sys.argv) > 1 else DATASETS
    steps = [("1 load", load_data.main), ("2 preprocess", preprocess.main)]
    for d in ds:
        steps += [(f"3 k-means [{d}]", lambda d=d: k_mean.main(d)),
                  (f"5 tuning [{d}]", lambda d=d: tune_kmean.main(d))]
    steps += [("4 evaluation", lambda: evaluation.main(ds)), ("6 plots", lambda: plot_result.main(ds))]
    # evaluation/plots ต้องรอ tuning เสร็จเพื่อให้กราฟ tuning ครบ
    for name, fn in steps:
        print(f"\n===== Step {name} ====="); fn()
