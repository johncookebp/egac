# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import pandas as pd
from utils.plotter import plot_learning_curves_from_df, plot_delay_learning_curves_from_dfs_grid
from utils.latex_generator import save_combined_delay_table
from pathlib import Path

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

REPO_ROOT = Path(__file__).resolve().parent.parent

ENVIRONMENTS = [
  'Ant-v4',
  'HalfCheetah-v4',
  'Hopper-v4',
  'Humanoid-v4',
  'Walker2d-v4'
]
ALGORITHMS = ['EGAC', 'TD3', 'GAC']
DELAYS = [10, 20]


def render_delayed_rewards():
  print("\nRendering Phase 3 Delayed Reward...")
  delay_envs_ts_dfs = {}
  for delay in DELAYS:
    print(f"\nRendering {delay}-Step Delay Plots..")
    base_out_dir = REPO_ROOT / f"output/delayed_reward_{delay}"

    delay_envs_ts_dfs[delay] = {}
    for env_id in ENVIRONMENTS:
      env_out_dir = os.path.join(base_out_dir, env_id)

      env_ts_dfs = []

      for algo in ALGORITHMS:
        algo_file_prefix = algo.lower()
        ts_csv_path = os.path.join(env_out_dir, f"{algo_file_prefix}_iqm_time_series.csv")

        if os.path.exists(ts_csv_path):
          df = pd.read_csv(ts_csv_path)
          df['Algorithm'] = algo
          env_ts_dfs.append(df)
        else:
          print(f"  [Skip] Data not found for {env_id} -> {algo}")

      if not env_ts_dfs:
        print(f"Skipping {env_id}: No valid data files found.")
        continue

      print(f"Rendering plots for {env_id}...")
      ts_df = pd.concat(env_ts_dfs, ignore_index=True)
      delay_envs_ts_dfs[delay][env_id] = ts_df
      plot_learning_curves_from_df(ALGORITHMS, ts_df, env_id, env_out_dir, title_suffix=f"({delay}-Step Delay)")

  # Plot combined grid learning curves.
  print(f"\nRendering combined plots for all environments...")
  combined_output_dir = REPO_ROOT / f"output/delayed_reward_combined"
  plot_delay_learning_curves_from_dfs_grid(ENVIRONMENTS, ALGORITHMS, DELAYS, delay_envs_ts_dfs, combined_output_dir)

  # Render Master LaTeX Table
  print("\nRendering Delayed Reward LaTeX Table...")
  csv_10_path = REPO_ROOT / "output/delayed_reward_10/experiment_summary.csv"
  csv_20_path = REPO_ROOT / "output/delayed_reward_20/experiment_summary.csv"
  df_10 = pd.read_csv(csv_10_path)
  df_20 = pd.read_csv(csv_20_path)

  save_combined_delay_table(df_10, df_20, combined_output_dir)
  print("\nRendering Phase 3 Delayed Reward Complete")


if __name__ == "__main__":
  render_delayed_rewards()
