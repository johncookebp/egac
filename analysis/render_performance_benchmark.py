# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import pandas as pd
from utils.plotter import plot_learning_curves_from_df, plot_learning_curves_from_dfs_grid
from utils.latex_generator import save_performance_benchmark_table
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

ALGORITHMS = ['EGAC', 'SAC', 'GAC', 'TD3']


def render_performance_benchmark():
  print("\nRendering Phase 1 Performance Benchmark...")

  base_out_dir = REPO_ROOT / "output/benchmark_main"

  envs_ts_dfs = {}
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

    if len(env_ts_dfs) == 0:
      print(f"Skipping {env_id}: No valid data files found.")
      continue

    print(f"Rendering plots for {env_id}...")
    ts_df = pd.concat(env_ts_dfs, ignore_index=True)
    plot_learning_curves_from_df(ALGORITHMS, ts_df, env_id, env_out_dir)

    envs_ts_dfs[env_id] = ts_df

  # Plot combined grid learning curves.
  print(f"\nRendering combined plots for all environments...")
  plot_learning_curves_from_dfs_grid(ENVIRONMENTS, ALGORITHMS, envs_ts_dfs, base_out_dir)

  # Render Master LaTeX Table
  print("\nRendering Performance Benchmark LaTeX Table...")
  master_csv_path = os.path.join(base_out_dir, "experiment_summary.csv")
  master_df = pd.read_csv(master_csv_path)

  algo_map = {algo.lower(): algo for algo in ALGORITHMS}
  master_df['Algorithm'] = master_df['Algorithm'].map(algo_map).fillna(master_df['Algorithm'])

  master_df = master_df.sort_values(by=['Environment', 'Algorithm'])

  save_performance_benchmark_table(master_df, base_out_dir)
  print("\nRendering Phase 1 Performance Benchmark Complete")


if __name__ == "__main__":
  render_performance_benchmark()
