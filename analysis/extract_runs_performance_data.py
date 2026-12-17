# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import glob
import numpy as np
import pandas as pd
from pathlib import Path

from utils.tb_extractor import extract_and_align_runs
from utils.metrics_calculator import calculate_iqm_and_ci, calculate_time_averaged_return

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

REPO_ROOT = Path(__file__).resolve().parent.parent

METRIC_TAG = 'charts/deterministic_eval_return'
MAX_STEPS = 1_000_000
EVAL_FREQ = 10_000

def extract_run_performance_data():
  """
  Extract all deterministic evaluation performance data from all runs.
  """
  target_steps = np.arange(0, MAX_STEPS + EVAL_FREQ, EVAL_FREQ)

  base_run_dir = REPO_ROOT / "runs"
  base_out_dir = REPO_ROOT / "output"

  if not os.path.exists(base_run_dir):
    print(f"Error: Base run directory '{base_run_dir}' not found.")
    return

  for experiment in sorted(os.listdir(base_run_dir)):
  # for experiment in (x for x in sorted(os.listdir(base_run_dir)) if x.startswith("ablation")):
  # for experiment in ['ablation_stochastic', 'ablation_stochastic_fixedradius']:
    exp_dir = os.path.join(base_run_dir, experiment)
    if not os.path.isdir(exp_dir):
      continue

    print(f"\nProcessing Experiment: {experiment}")
    exp_out_dir = os.path.join(base_out_dir, experiment)
    master_summary_list = []

    for env_id in sorted(os.listdir(exp_dir)):
      env_dir = os.path.join(exp_dir, env_id)
      if not os.path.isdir(env_dir):
        continue

      env_out_dir = os.path.join(exp_out_dir, env_id)
      os.makedirs(env_out_dir, exist_ok=True)

      for algo_id in sorted(os.listdir(env_dir)):
        algo_dir = os.path.join(env_dir, algo_id)
        if not os.path.isdir(algo_dir):
          continue

        search_path = os.path.join(algo_dir, "*", "*tfevents*")
        event_files = glob.glob(search_path)

        if not event_files:
          print(f"  [Skip] No event files found for {env_id} -> {algo_id}")
          continue

        print(f"  Extracting {env_id} -> {algo_id} ({len(event_files)} seeds)...")

        try:
          data_matrix, wall_times = extract_and_align_runs(event_files, target_steps, METRIC_TAG)
          iqm, lower, upper = calculate_iqm_and_ci(data_matrix)

          # IQM Time Series data
          time_series_records = []
          for step_idx, step_val in enumerate(target_steps):
            time_series_records.append({
              "Algorithm": algo_id,
              "Step": step_val,
              "IQM": iqm[step_idx],
              "Lower_CI": lower[step_idx],
              "Upper_CI": upper[step_idx]
            })

          ts_df = pd.DataFrame(time_series_records).round(2)
          ts_csv_path = os.path.join(env_out_dir, f"{algo_id}_iqm_time_series.csv")
          ts_df.to_csv(ts_csv_path, index=False)

          # Summary data
          time_avg_returns = calculate_time_averaged_return(data_matrix)
          auc_iqm, _, _ = calculate_iqm_and_ci(time_avg_returns, num_bootstraps=500)

          record = {
            "Environment": env_id,
            "Algorithm": algo_id,
            "Final_IQM": iqm[-1],
            "Final_LCI": lower[-1],
            "Final_UCI": upper[-1],
            "AUC_IQM": auc_iqm[0],
            "Time_Mins": np.mean(wall_times) if len(wall_times) > 0 else np.nan
          }

          # Save individual algorithm summary
          summary_csv_path = os.path.join(env_out_dir, f"{algo_id}_summary.csv")
          pd.DataFrame([record]).round(2).to_csv(summary_csv_path, index=False)

          # Append to experiment-level master summary
          master_summary_list.append(record)

        except Exception as e:
          print(f"  [Error] Failed to process {env_id} -> {algo_id}: {e}")

    # aggregate summary for the entire experiment phase
    if master_summary_list:
      master_df = pd.DataFrame(master_summary_list).round(2)
      master_df.to_csv(os.path.join(exp_out_dir, "experiment_summary.csv"), index=False)

  print(f"\n✅ Global Extraction Complete! data written to: {base_out_dir}")


if __name__ == "__main__":
  extract_run_performance_data()
