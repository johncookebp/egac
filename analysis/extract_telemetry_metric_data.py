# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import glob
import numpy as np
import pandas as pd
from pathlib import Path

from utils.tb_extractor import extract_diagnostics
from utils.metrics_calculator import calculate_diagnostics_iqm_and_ci

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

REPO_ROOT = Path(__file__).resolve().parent.parent

MAX_STEPS = 1_000_000
BIN_SIZE = 5_000


def normalise_radius_metric(diagnostics_df, metric_name):
  ENV_DIMS = {"Ant-v4": 8, "HalfCheetah-v4": 6, "Hopper-v4": 3, "Humanoid-v4": 17, "Walker2d-v4": 6}

  normalised_rows = diagnostics_df[diagnostics_df["metric"] == metric_name].copy()

  if normalised_rows.empty:
    return normalised_rows

  scale_factors = np.sqrt(normalised_rows["Environment"].map(ENV_DIMS))
  normalised_rows["value"] = normalised_rows["value"] / scale_factors
  normalised_rows["metric"] = f"{metric_name}_norm"

  return normalised_rows

def extract_telemetric_metric_data():
  """
  Extract all metric data from all EGAC benchmark runs.
  """
  base_run_dir = REPO_ROOT / "runs/benchmark_main/"
  base_out_dir = REPO_ROOT / "output/benchmark_main/"

  if not os.path.exists(base_run_dir):
    print(f"Error: Base run directory '{base_run_dir}' not found.")
    return

  for env_id in sorted(os.listdir(base_run_dir)):
    env_dir = os.path.join(base_run_dir, env_id)
    if not os.path.isdir(env_dir):
      continue

    print(f"\nProcessing Environment: {env_id}")
    env_out_dir = os.path.join(base_out_dir, env_id)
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

      diagnostics_df = extract_diagnostics(event_files, algo_id, bin_size=BIN_SIZE, max_steps=MAX_STEPS)
      diagnostics_df["Environment"] = env_id

      # Normalise the radius metrics based on number of dimensions
      normalised_dfs = []
      for name in ["diagnostics/r_mean", "diagnostics/r_min", "diagnostics/r_max"]:
        normalised_dfs.append(normalise_radius_metric(diagnostics_df, name))

      diagnostics_df = pd.concat([diagnostics_df] + normalised_dfs, ignore_index=True)

      # Compute IQM and 95% Bootstrap CIs across all seeds and metrics in one line
      stats_df = calculate_diagnostics_iqm_and_ci(diagnostics_df)
      stats_csv_path = os.path.join(env_out_dir, f"{algo_id}_diagnostics_iqm_time_series.csv")
      stats_df.to_csv(stats_csv_path, index=False)

  print(f"\n✅ Telemetry Metric Extraction Complete! data written to: {base_out_dir}")

if __name__ == "__main__":
  extract_telemetric_metric_data()
