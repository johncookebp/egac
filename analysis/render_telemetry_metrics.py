# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import pandas as pd
from utils.plotter import (plot_diagnostic_metric_from_df_by_environment,
                           plot_diagnostic_metric_from_df_by_environment_grid,
                           plot_diagnostic_metric_from_df_by_algorithm,
                           plot_diagnostic_grid)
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
FOCUS_ENVIRONMENTS = [
  'Ant-v4',
  'HalfCheetah-v4',
  'Humanoid-v4',
  'Walker2d-v4'
]

ALGORITHMS = ['EGAC', 'SAC', 'GAC', 'TD3']

def render_egac_telemetry_metrics():
  print("\nRendering Telemetry Metrics...")

  base_csv_dir = REPO_ROOT / "output/benchmark_main"
  base_output_dir = REPO_ROOT / "output/benchmark_main/diagnostics"

  egac_envs_stats_df = []
  for env_id in ENVIRONMENTS:
    env_csv_dir = os.path.join(base_csv_dir, env_id)

    metric_csv_path = os.path.join(env_csv_dir, f"egac_diagnostics_iqm_time_series.csv")

    if os.path.exists(metric_csv_path):
      df = pd.read_csv(metric_csv_path)
      egac_envs_stats_df.append(df)
    else:
      print(f"  [Skip] Data not found for {env_id}")

  if len(egac_envs_stats_df) == 0:
    print(f"Skipping: No valid data files found.")
    return

  egac_stats_df = pd.concat(egac_envs_stats_df, ignore_index=True)

  egac_diagnostic_chart_configs = [
    {
      'metric': 'diagnostics/cem_advantage',
      'output_filename': 'diag_cem_advantage',
      'title': 'Raw CEM Advantage ($A_{cem}$)',
      'ylabel': r'Advantage $\Delta Q = q_{cem} - q_\phi$'
    },
    {
      'metric': 'diagnostics/awd_weight_mean',
      'output_filename': 'diag_awd_weight_mean',
      'title': r'Distillation Weight ($w_{AWD}$)',
      'ylabel': r'Mean Weight $\in [0, 1]$'
    },
    {
      'metric': 'diagnostics/cosine_similarity',
      'output_filename': 'diag_cosine_similarity',
      'title': 'Directional Cosine Similarity',
      'ylabel': r'$\cos(\hat{\mu}, \hat{a}_{target})$'
    },
    {
      'metric': 'diagnostics/vmf_xi_bar',
      'output_filename': 'diag_vmf_xi_bar',
      'title': r'Mean Resultant Length ($\bar{\xi}$)',
      'ylabel': r'Clustering Metric $\bar{\xi} \in [0, 1]$'
    },
    {
      'metric': 'diagnostics/r_mean_norm',
      'output_filename': 'diag_r_mean_norm',
      'title': r'Normalised Magnitude Capacity',
      'ylabel': r'Capacity Utilisation ($\bar{r} / \sqrt{d}$)'
    },
    {
      'metric': 'diagnostics/action_saturation',
      'output_filename': 'diag_action_saturation',
      'title': 'Actuator Boundary Saturation',
      'ylabel': 'Fraction of Saturated Actions'
    }
  ]

  for config in egac_diagnostic_chart_configs:
    plot_diagnostic_metric_from_df_by_environment(
        environments=ENVIRONMENTS,
        diagnostics_df=egac_stats_df,
        metric_name=config["metric"],
        metric_title=config["title"],
        output_path=base_output_dir,
        filename=config["output_filename"]+"_all",
        ylabel=config["ylabel"]
    )
    plot_diagnostic_metric_from_df_by_environment(
        environments=FOCUS_ENVIRONMENTS,
        diagnostics_df=egac_stats_df,
        metric_name=config["metric"],
        metric_title=config["title"],
        output_path=base_output_dir,
        filename=config["output_filename"]+"_focus",
        ylabel=config["ylabel"]
    )

  plot_diagnostic_metric_from_df_by_environment_grid(
    environments=ENVIRONMENTS,
    diagnostics_df=egac_stats_df,
    metric_details=egac_diagnostic_chart_configs,
    output_path=base_output_dir,
    filename='diagnostics_grid_all'
  )

  plot_diagnostic_metric_from_df_by_environment_grid(
    environments=FOCUS_ENVIRONMENTS,
    diagnostics_df=egac_stats_df,
    metric_details=egac_diagnostic_chart_configs,
    output_path=base_output_dir,
    filename='diagnostics_grid_focus'
  )


def render_alg_by_env_telemetry_metrics():
  print("\nRendering Telemetry Metrics...")

  base_csv_dir = REPO_ROOT / "output/benchmark_main"
  base_output_dir = REPO_ROOT / "output/benchmark_main/diagnostics"

  for env_id in ENVIRONMENTS:
    env_csv_dir = os.path.join(base_csv_dir, env_id)

    algs_stats_df = []

    for alg_id in ALGORITHMS:
      metric_csv_path = os.path.join(env_csv_dir, f"{alg_id.lower()}_diagnostics_iqm_time_series.csv")

      if os.path.exists(metric_csv_path):
        df = pd.read_csv(metric_csv_path)
        algs_stats_df.append(df)
      else:
        print(f"  [Skip] Data not found for {env_id} -> {alg_id} : {metric_csv_path}")

    if len(algs_stats_df) == 0:
      print(f"Skipping {env_id}: No valid data files found.")
      continue

    env_stats_df = pd.concat(algs_stats_df, ignore_index=True)

    env_diagnostic_chart_configs = [
      {
        'metric': 'losses/qf1_values',
        'output_filename': f'{env_id}_qf1_values',
        'title': 'Critic Value Estimates (qf1_values IQM)',
        'ylabel': 'Predicted Q-Value'
      },
      {
        'metric': 'losses/qf1_loss',
        'output_filename': f'{env_id}_qf1_loss',
        'title': 'Critic Bellman Error (qf1_loss IQM)',
        'ylabel': 'Bellman MSE Loss'
      },
    ]

    for config in env_diagnostic_chart_configs:
      plot_diagnostic_metric_from_df_by_algorithm(
          algorithms=ALGORITHMS,
          diagnostics_df=env_stats_df,
          metric_name=config["metric"],
          metric_title=config["title"],
          output_path=base_output_dir,
          filename=config["output_filename"]+"_all",
          ylabel=config["ylabel"]
      )

def render_diagnostic_telemetry_metrics():
  print("\nRendering Telemetry Metrics...")

  base_csv_dir = REPO_ROOT / "output/benchmark_main"
  base_output_dir = REPO_ROOT / "output/benchmark_main/diagnostics"

  all_stats_df = []

  for env_id in ENVIRONMENTS:
    env_csv_dir = os.path.join(base_csv_dir, env_id)

    algs_stats_df = []

    for alg_id in ALGORITHMS:
      metric_csv_path = os.path.join(env_csv_dir, f"{alg_id.lower()}_diagnostics_iqm_time_series.csv")

      if os.path.exists(metric_csv_path):
        df = pd.read_csv(metric_csv_path)
        algs_stats_df.append(df)
      else:
        print(f"  [Skip] Data not found for {env_id} -> {alg_id} : {metric_csv_path}")

    if len(algs_stats_df) == 0:
      print(f"Skipping {env_id}: No valid data files found.")
      continue

    env_stats_df = pd.concat(algs_stats_df, ignore_index=True)
    all_stats_df.append(env_stats_df)

  stats_df = pd.concat(all_stats_df, ignore_index=True)

  egac_diagnostics_panels = [
      {
          "title": "Raw CEM Advantage ($A_{cem}$)",
          "metric": "diagnostics/cem_advantage",
          "ylabel": r"Advantage $\Delta Q = q_{cem} - q_\phi$",
          "ylim": [0.0, 2.5]
      },
      {
          "title": "AWD Distillation Weight ($w_{AWD}$)",
          "metric": "diagnostics/awd_weight_mean",
          "ylabel": r"Mean Weight $\in [0, 1]$",
          "ylim": [0.0, 0.90]
      },
      {
          "title": "Normalised Magnitude Capacity",
          "metric": "diagnostics/r_mean_norm",
          "ylabel": r"Capacity Utilization ($\bar{r} / \sqrt{d}$)",
          "ylim": [0.0, 0.95]
      },
      {
          "title": "Actuator Boundary Saturation",
          "metric": "diagnostics/action_saturation",
          "ylabel": "Fraction of Saturated Actions",
          "ylim": [0.0, 0.18]
      }
  ]

  plot_diagnostic_grid(
    diagnostics_df=stats_df[stats_df["alg"].str.lower() == "egac"],
    series_by="environment",
    series_items=FOCUS_ENVIRONMENTS,
    panel_details=egac_diagnostics_panels,
    output_path=base_output_dir,
    filename="egac_internal_telemetry_grid_focus",
    ncols=2
  )

  env_diagnostic_panels = [
      # Row 1: Predicted Q-Values
      {
          "title": "Ant-v4: Predicted Q-Value ($Q_1$)",
          "env": "Ant-v4",
          "metric": "losses/qf1_values",
          "ylabel": "Predicted Q-Value"
      },
      {
          "title": "HalfCheetah-v4: Predicted Q-Value ($Q_1$)",
          "env": "HalfCheetah-v4",
          "metric": "losses/qf1_values",
          "ylabel": "Predicted Q-Value"
      },
      {
          "title": "Humanoid-v4: Predicted Q-Value ($Q_1$)",
          "env": "Humanoid-v4",
          "metric": "losses/qf1_values",
          "ylabel": "Predicted Q-Value"
      },
      # Row 2: Actuator Boundary Saturation
      {
          "title": "Ant-v4: Boundary Saturation Rate",
          "env": "Ant-v4",
          "metric": "diagnostics/action_saturation",
          "ylabel": "Saturation Rate (%)",
          "scale_factor": 100.0,
#          "ylim": [0.0, 10.0]
      },
      {
          "title": "HalfCheetah-v4: Boundary Saturation Rate",
          "env": "HalfCheetah-v4",
          "metric": "diagnostics/action_saturation",
          "ylabel": "Saturation Rate (%)",
          "scale_factor": 100.0,
#          "ylim": [0.0, 45.0]
      },
      {
          "title": "Humanoid-v4: Boundary Saturation Rate",
          "env": "Humanoid-v4",
          "metric": "diagnostics/action_saturation",
          "ylabel": "Saturation Rate (%)",
          "scale_factor": 100.0,
#          "ylim": [0.0, 55.0]
      }
  ]

  plot_diagnostic_grid(
      diagnostics_df=stats_df,
      series_by="algorithm",
      series_items=ALGORITHMS,
      panel_details=env_diagnostic_panels,
      output_path=base_output_dir,
      filename="all_algs_internal_telemetry_grid_focus"
  )


if __name__ == "__main__":
  # render_egac_telemetry_metrics()
  # render_alg_by_env_telemetry_metrics()
  render_diagnostic_telemetry_metrics()
