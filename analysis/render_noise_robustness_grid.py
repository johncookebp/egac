# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import pandas as pd
import numpy as np
from utils.plotter import plot_noise_robustness_from_df, plot_noise_robustness_from_dfs_grid, plot_normalised_noise_robustness_from_dfs_grid
from pathlib import Path

from utils.metrics_calculator import calculate_iqm_and_ci

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

REPO_ROOT = Path(__file__).resolve().parent.parent

ENVIRONMENTS = [
  'Ant-v4',
  'HalfCheetah-v4',
  'Hopper-v4',
  'Humanoid-v4',
  'Walker2d-v4'
]
ALGORITHMS = ['EGAC', 'TD3']


def generate_noise_robustness_plot():
  print("\nRendering Phase 4 Robustness to Noise...")
  base_out_dir = REPO_ROOT / "output/noise_robustness"

  envs_snr_dfs = {}
  for i, env_id in enumerate(ENVIRONMENTS):
    env_out_dir = os.path.join(base_out_dir, env_id)
    csv_path = os.path.join(env_out_dir, f"{env_id}_noise_robustness_results.csv")

    if not os.path.exists(csv_path):
      print(f"Warning: Data not found for {env_id} at {csv_path}")
      continue

    df = pd.read_csv(csv_path)

    env_snr_dfs = []

    # Convert SNR to numeric, replacing mathematical infinity
    df['snr_numeric'] = df['snr'].replace(np.inf, 200).astype(float)

    for algo_name in ALGORITHMS:
      algo_data = df[df['algo_name'] == algo_name]

      # Pivot to create a matrix of shape (num_seeds, num_snr_levels)
      # Use the 'mean' column which is the mean return for that specific seed
      pivot_df = algo_data.pivot(index='model_idx', columns='snr_numeric', values='mean')

      snr_cols = sorted(pivot_df.columns, reverse=True)
      data_matrix = pivot_df[snr_cols].values

      iqm, lower, upper = calculate_iqm_and_ci(data_matrix)

      snr_series_records = []
      for snr_idx, snr_val in enumerate(snr_cols):
        snr_series_records.append({
          "Environment": env_id,
          "Algorithm": algo_name,
          "SNR": snr_val,
          "IQM": iqm[snr_idx],
          "Lower_CI": lower[snr_idx],
          "Upper_CI": upper[snr_idx]
        })

      alg_snr_df = pd.DataFrame(snr_series_records).round(2)
      env_snr_dfs.append(alg_snr_df)

    if len(env_snr_dfs) == 0:
      print(f"Skipping {env_id}: No valid data files found.")
      continue

    print(f"Rendering plots for {env_id}...")
    snr_df = pd.concat(env_snr_dfs, ignore_index=True)
    plot_noise_robustness_from_df(ALGORITHMS, snr_df, env_id, env_out_dir)

    envs_snr_dfs[env_id] = snr_df

  print(f"Rendering combined plots for all environments...")
  plot_noise_robustness_from_dfs_grid(ENVIRONMENTS, ALGORITHMS, envs_snr_dfs, base_out_dir)

  print("Rendering normalised degradation plots for all environments...")
  plot_normalised_noise_robustness_from_dfs_grid(ENVIRONMENTS, ALGORITHMS, envs_snr_dfs, base_out_dir)

  print("\nRendering Phase 4 Robustness to Noise Complete")


if __name__ == "__main__":
  generate_noise_robustness_plot()
