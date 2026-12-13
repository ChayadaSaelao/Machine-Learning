"""Runs the whole project:  python k_cluster_run.py [mitbih|ptbdb]"""
import sys, load_data, preprocess, k_mean, evaluation, tune_kmean, plot_result

if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "mitbih"
    for name, fn in [("1 load", load_data.main), ("2 preprocess", preprocess.main),
                     ("3 k-means", lambda: k_mean.main(ds)), ("4 evaluation", evaluation.main),
                     ("5 tuning", lambda: tune_kmean.main(ds)), ("6 plots", plot_result.main)]:
        print(f"\n===== Step {name} ====="); fn()
