# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import pandas as pd
from utils.plotter import (
  plot_normalised_degradation_profile,
  plot_ablation_component_appendix_grid,
  plot_learning_curves_from_df
)
from utils.latex_generator import save_component_ablation_table
from pathlib import Path

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

REPO_ROOT = Path(__file__).resolve().parent.parent

ENVIRONMENTS = ['Ant-v4', 'Humanoid-v4', 'Walker2d-v4']

ABLATION_CONFIGS = [
  {
    "key": "stdcritic",
    "label": "Standard Critic",
    "exp_dir": REPO_ROOT / "output/ablation_stdcritic",
    "algo_name": "Standard Critic"
  },
  {
    "key": "notargetsmoothing",
    "label": "No Target Smoothing",
    "exp_dir": REPO_ROOT / "output/ablation_notargetsmoothing",
    "algo_name": "No Target Smoothing"
  },
  {
    "key": "noradiuspenalty",
    "label": "No Magnitude Penalty",
    "exp_dir": REPO_ROOT / "output/ablation_noradiuspenalty",
    "algo_name": "No Magnitude Penalty"
  },
  {
    "key": "cemkappaupdate",
    "label": "CEM Kappa Update (MLE)",
    "exp_dir": REPO_ROOT / "output/ablation_cemkappaupdate",
    "algo_name": "CEM Kappa Update"
  },
  {
    "key": "noawd",
    "label": "No AWD",
    "exp_dir": REPO_ROOT / "output/ablation_noawd",
    "algo_name": "No AWD"
  }
]

def render_ablation_components():
  print("\n================ Rendering Component Ablations ================")

  base_out_dir = REPO_ROOT / "output/ablation_components"
  os.makedirs(base_out_dir, exist_ok=True)

  # Load Baseline EGAC summaries from benchmark_main
  egac_baselines = {}
  egac_ts_dict = {}
  for env_id in ENVIRONMENTS:
    bench_dir = os.path.join(REPO_ROOT / "output/benchmark_main", env_id)
    # Try loading egac summary
    sum_df = pd.read_csv(os.path.join(bench_dir, "egac_summary.csv"))
    if sum_df is not None:
      egac_row = sum_df[sum_df['Algorithm'].str.upper() == 'EGAC']
      if not egac_row.empty:
        egac_baselines[env_id] = egac_row.iloc[-1].to_dict()

    # Try loading egac time-series
    ts_csv_path = os.path.join(bench_dir, "egac_iqm_time_series.csv")
    if not os.path.exists(ts_csv_path):
      print(f"No summary data for {env_id} skipping...")
      continue

    ts_df = pd.read_csv(ts_csv_path)
    ts_df['Algorithm'] = 'EGAC'
    egac_ts_dict[env_id] = ts_df

  degradation_records = []
  master_table_records = []
  envs_ts_dict = {}

  # Ensure baseline is the first entry per environment in the table
  for env_id in ENVIRONMENTS:
    if env_id in egac_baselines:
      b_row = dict(egac_baselines[env_id])
      b_row['Environment'] = env_id
      b_row['Algorithm'] = 'EGAC (Full Baseline)'
      master_table_records.append(b_row)

  # Iterate through each ablation and environment
  for cfg in ABLATION_CONFIGS:
    abl_key = cfg['key']
    abl_label = cfg['label']

    for env_id in ENVIRONMENTS:
      env_dir = os.path.join(cfg['exp_dir'], env_id)

      # Load summary
      sum_csv_path = os.path.join(env_dir, "egac_summary.csv")
      if not os.path.exists(sum_csv_path):
        print(f"No summary data for {env_id} skipping...")
        continue

      sum_df = pd.read_csv(sum_csv_path)
      abl_iqm = None
      if sum_df is not None and not sum_df.empty:
        row = sum_df.iloc[-1].to_dict()
        row['Environment'] = env_id
        row['Algorithm'] = abl_label
        master_table_records.append(row)
        abl_iqm = row['Final_IQM']

      # Calculate delta % against baseline
      if env_id in egac_baselines and abl_iqm is not None:
        egac_iqm = egac_baselines[env_id]['Final_IQM']
        delta_pct = ((abl_iqm - egac_iqm) / egac_iqm) * 100.0
        degradation_records.append({
          'Environment': env_id,
          'Ablation_Key': abl_key,
          'Ablation_Label': abl_label,
          'EGAC_IQM': egac_iqm,
          'Ablation_IQM': abl_iqm,
          'Delta_Pct': delta_pct
        })

      # Load time series and concatenate with baseline for appendix grid
      ts_csv_path = os.path.join(env_dir, "egac_iqm_time_series.csv")
      if not os.path.exists(ts_csv_path):
        print(f"No summary data for {env_id} skipping...")
        continue
      ts_df = pd.read_csv(ts_csv_path)
      if ts_df is not None and env_id in egac_ts_dict:
        ts_df['Algorithm'] = abl_label
        paired_ts = pd.concat([egac_ts_dict[env_id], ts_df], ignore_index=True)
        envs_ts_dict[(abl_key, env_id)] = paired_ts

  # Render Summary Chart
  deg_df = pd.DataFrame(degradation_records)
  if not deg_df.empty:
    deg_df.to_csv(os.path.join(base_out_dir, "component_degradation_metrics.csv"), index=False)
    print("\nRendering Horizontal Diverging Bar Chart...")
    plot_normalised_degradation_profile(deg_df, base_out_dir)

  # Render 5x3 Grid of Curves
  if envs_ts_dict:
    print("Rendering Grid of Learning Curves (5x3)...")
    plot_ablation_component_appendix_grid(ABLATION_CONFIGS, envs_ts_dict, base_out_dir)

  # Render LaTeX Master Table
  table_df = pd.DataFrame(master_table_records)
  if not table_df.empty:
    table_df.to_csv(os.path.join(base_out_dir, "component_ablation_summary.csv"), index=False)
    print("Rendering Component Ablation LaTeX Table...")
    save_component_ablation_table(table_df, base_out_dir)

  print(f"\n✅ Component Ablation rendering complete! Assets written to: {base_out_dir}")


if __name__ == "__main__":
  render_ablation_components()
