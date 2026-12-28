## Run the whole project: python KNN_main.py
from _code.prepare_data import load_mitbih, load_ptbdb
from _code.train_knn import run_experiment
from _code.plot_results import save_all_plots


def main():
    ## Each experiment is (name, data loader, class names)
    experiments = [
        ("mitbih_5_classes", load_mitbih, ["N", "S", "V", "F", "Q"]),
        ("ptbdb_2_classes", load_ptbdb, ["Normal", "Abnormal"]),
    ]

    results = []
    for name, load_data, class_names in experiments:
        print(f"\n=== {name} ===")
        data = load_data()
        results.append(run_experiment(name, data, class_names))

    save_all_plots(results)
    print("\nDone. See _evaluation, _plot_result and _result")


if __name__ == "__main__":
    main()
