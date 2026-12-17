# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import pandas as pd
from utils.latex_generator import save_ablation_variance_table
from utils.plotter import plot_interval_estimates
from pathlib import Path

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

REPO_ROOT = Path(__file__).resolve().parent.parent

def render_ablation_nocem():
  print("\nRendering Phase 2 Ablation (No CEM)...")

  # Core EGAC data
  benchmark_csv_path = REPO_ROOT / "output/benchmark_main/experiment_summary.csv"
  if not os.path.exists(benchmark_csv_path):
    print(f"Error: Could not find main benchmark data at {benchmark_csv_path}")
    return

  benchmark_df = pd.read_csv(benchmark_csv_path)

  egac_df = benchmark_df[benchmark_df['Algorithm'] == 'EGAC'].copy()
  egac_df['Algorithm'] = 'EGAC (CEM)'

  # Ablated EGAC No CEM data
  ablation_csv_path = REPO_ROOT / "output/ablation_nocem/experiment_summary.csv"
  if not os.path.exists(ablation_csv_path):
    print(f"Error: Could not find ablation data at {ablation_csv_path}")
    return

  nocem_df = pd.read_csv(ablation_csv_path)
  nocem_df['Algorithm'] = 'EGAC (No CEM)'

  combined_df = pd.concat([egac_df, nocem_df], ignore_index=True)
  combined_df = combined_df.sort_values(by=['Environment', 'Algorithm'])

  output_dir = REPO_ROOT / "output/ablation_nocem"
  os.makedirs(output_dir, exist_ok=True)

  # Render LaTeX Table
  save_ablation_variance_table(combined_df, output_dir, table_label="tab:ablation_nocem")

  # Render Forest Plot
  plot_interval_estimates(combined_df, output_dir, filename="ablation_nocem_variance_forest_plot")

  print("\nRendering Phase 2 Ablation (No CEM) Complete\n")


if __name__ == "__main__":
  render_ablation_nocem()
