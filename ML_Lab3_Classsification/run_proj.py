"""Runs the whole project."""
import load_data, plot_data, preprocess, decision_tree, fine_tune, dt_test

for step in (load_data, plot_data, preprocess, decision_tree, fine_tune, dt_test):
    print(f"\n===== {step.__name__} =====")
    step.main()
