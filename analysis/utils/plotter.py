# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

COLORS = {
    # Core Algorithms
    "EGAC": "#e41a1c",
    "SAC": "green",
    "GAC": "#ff7f00",
    "TD3": "#377eb8",

    # Ablation Variants
    "Det AMS": "#e41a1c",
    "Det Fixed": "#ff7f00",
    "Stoch AMS": "#377eb8",
    "Stoch Fixed": "#4daf4a",

    # Environments
    "Ant-v4": "#377eb8",
    "HalfCheetah-v4": "#984ea3",
    "Hopper-v4": "#a65628",
    "Humanoid-v4": "#4daf4a",
    "Walker2d-v4": "#ff7f00",
}

def plot_learning_curves_from_df(algorithms, ts_df, env_id, output_path, title_suffix=""):
  """
  Renders IQM learning curves for a single environment for a set of algorithms.
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "legend.fontsize": 12,
    "figure.figsize": (8, 6),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, ax = plt.subplots()

  for algo_name in algorithms:
    algo_data = ts_df[ts_df['Algorithm'] == algo_name].sort_values('Step')

    plot_steps = algo_data['Step'].values / 1_000_000
    iqm = algo_data['IQM'].values
    lower = algo_data['Lower_CI'].values
    upper = algo_data['Upper_CI'].values

    color = COLORS.get(algo_name, "#999999")
    ax.plot(plot_steps, iqm, label=algo_name, color=color, linewidth=2.5)
    ax.fill_between(plot_steps, lower, upper, color=color, alpha=0.15, edgecolor="none")

  title = f"Performance on {env_id} {title_suffix} (IQM)".strip()
  ax.set_title(title)
  ax.set_xlabel("Environment Steps (Millions)")
  ax.set_ylabel("Evaluation Return")
  ax.set_xlim([0, 1.0])
  ax.grid(True, linestyle='--', alpha=0.6)
  ax.legend(loc="lower right", framealpha=0.9, edgecolor="black")

  pdf_path = os.path.join(output_path, f"{env_id}_learning_curves_iqm.pdf")
  png_path = os.path.join(output_path, f"{env_id}_learning_curves_iqm.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")
  plt.close()

  print(f"  Saved figure: {pdf_path}")


def plot_learning_curves_from_dfs_grid(environments, algorithms, envs_ts_dfs, output_path):
  """
  Renders IQM learning curves for all environments for a set of algorithms in a 3x2 grid of plots.
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 14,
    "figure.figsize": (12, 6),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, axes = plt.subplots(nrows=2, ncols=3)
  axes = axes.flatten()

  lines_for_legend = []
  labels_for_legend = []

  for i, env_id in enumerate(environments):
    ax = axes[i]
    ts_df = envs_ts_dfs[env_id]

    for algo_name in algorithms:
      algo_data = ts_df[ts_df['Algorithm'] == algo_name].sort_values('Step')

      plot_steps = algo_data['Step'].values / 1_000_000
      iqm = algo_data['IQM'].values
      lower = algo_data['Lower_CI'].values
      upper = algo_data['Upper_CI'].values

      color = COLORS.get(algo_name, "#999999")
      line, = ax.plot(plot_steps, iqm, label=algo_name, color=color, linewidth=2.0)
      ax.fill_between(plot_steps, lower, upper, color=color, alpha=0.15, edgecolor="none")

      # Collect handles for the global legend only once (from the first environment)
      if i == 0:
        lines_for_legend.append(line)
        labels_for_legend.append(algo_name)

    ax.set_title(f"{env_id}")
    ax.set_xlabel("Steps (Millions)")

    # Apply y-axis label to the first column only (indices 0 and 3)
    if i % 3 == 0:
      ax.set_ylabel("IQM Return")

    ax.set_xlim([0, 1.0])
    ax.grid(True, linestyle='--', alpha=0.6)

  # Configure the 6th empty subplot for the global legend
  legend_ax = axes[5]
  legend_ax.axis('off')  # Hide the standard axis lines and ticks

  # Place a large, centered legend in the empty space
  legend_ax.legend(
    lines_for_legend,
    labels_for_legend,
    loc='center',
    framealpha=0.9,
    edgecolor="black",
    fontsize=16,
    title="Algorithms",
    title_fontsize=18
  )

  plt.subplots_adjust(wspace=0.3, hspace=0.4)

  os.makedirs(output_path, exist_ok=True)
  pdf_path = os.path.join(output_path, "combined_learning_curves_iqm.pdf")
  png_path = os.path.join(output_path, "combined_learning_curves_iqm.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")
  plt.close()

  print(f"  Saved Combined figure: {pdf_path}")


def plot_delay_learning_curves_from_dfs_grid(environments, algorithms, delays, delay_envs_ts_dfs, output_dir):
  """
  Renders IQM learning curves for all environments for a set of algorithms for 10 and 20 step reward delays in a
  2x5 grid of plots.
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 14,
    "figure.figsize": (10, 13),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, axes = plt.subplots(nrows=5, ncols=2, sharey='row')

  lines_for_legend = []
  labels_for_legend = []

  for col_idx, delay in enumerate(delays):
    for row_idx, env_id in enumerate(environments):
      ax = axes[row_idx, col_idx]
      ts_df = delay_envs_ts_dfs[delay][env_id]

      for algo_name in algorithms:
        algo_data = ts_df[ts_df['Algorithm'] == algo_name].sort_values('Step')

        plot_steps = algo_data['Step'].values / 1_000_000
        iqm = algo_data['IQM'].values
        lower = algo_data['Lower_CI'].values
        upper = algo_data['Upper_CI'].values

        color = COLORS.get(algo_name, "#999999")
        line, = ax.plot(plot_steps, iqm, label=algo_name, color=color, linewidth=2.0)
        ax.fill_between(plot_steps, lower, upper, color=color, alpha=0.15, edgecolor="none")

        if row_idx == 0 and col_idx == 0:
          lines_for_legend.insert(0, line)
          labels_for_legend.insert(0, algo_name)

      ax.set_xlim([0, 1.0])
      ax.grid(True, linestyle='--', alpha=0.6)

      if row_idx == 0:
        delay_str = "10-Step Delay" if col_idx == 0 else "20-Step Delay"
        ax.set_title(f"{delay_str}\n{env_id}", pad=10)
      else:
        ax.set_title(f"{env_id}", pad=10)

      # Y-axis label only on the leftmost column
      if col_idx == 0:
        ax.set_ylabel("IQM Return")

      # X-axis label only on the bottom row
      if row_idx == 4:
        ax.set_xlabel("Steps (Millions)")
      else:
        ax.set_xticklabels([])

  plt.subplots_adjust(bottom=0.08, wspace=0.15, hspace=0.25)

  fig.legend(
    lines_for_legend,
    labels_for_legend,
    loc='lower center',
    ncol=3,
    framealpha=0.9,
    edgecolor="black",
    fontsize=14,
    bbox_to_anchor=(0.5, 0.0)
  )

  os.makedirs(output_dir, exist_ok=True)
  pdf_path = os.path.join(output_dir, "delayed_reward_combined.pdf")
  png_path = os.path.join(output_dir, "delayed_reward_combined.png")

  plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
  plt.savefig(png_path, format="png", bbox_inches="tight")
  plt.close()

  print(f"  Saved combined figure: {pdf_path}")


def plot_interval_estimates(summary_df, output_path, filename="ablation_nocem_forest_plot"):
  """
  Render IQM and Confidence Interval range for core EGAC algorithm vs ablated no-CEM EGAC for the environments in a
  forest plot.
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 12,
    "figure.figsize": (10, 4),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, ax = plt.subplots()

  environments = summary_df['Environment'].unique()[::-1]  # Reverse for top-to-bottom plotting
  y_ticks = np.arange(len(environments))

  # Offset to plot algorithms side-by-side vertically
  offsets = {"EGAC (CEM)": 0.15, "EGAC (No CEM)": -0.15}

  local_colors = {"EGAC (CEM)": "#e41a1c", "EGAC (No CEM)": "#377eb8"}

  for env_idx, env in enumerate(environments):
    env_data = summary_df[summary_df['Environment'] == env]

    for _, row in env_data.iterrows():
      algo = row['Algorithm']
      y_pos = env_idx + offsets.get(algo, 0)
      color = local_colors.get(algo, "black")

      # Plot horizontal CI line
      ax.hlines(y_pos, row['Final_LCI'], row['Final_UCI'], color=color, linewidth=4, alpha=0.7)
      # Plot the IQM point
      ax.plot(row['Final_IQM'], y_pos, 'o', color=color, markersize=8, markeredgecolor='black')

  ax.set_yticks(y_ticks)
  ax.set_yticklabels(environments)
  ax.set_xlabel("IQM Return at 1M Steps [95% CI]")
  #ax.set_title("Impact of Zero-Order Search on Training Variance")
  ax.grid(True, axis='x', linestyle='--', alpha=0.6)

  # Custom legend
  import matplotlib.lines as mlines
  legend_handles = [
    mlines.Line2D([], [], color=local_colors["EGAC (CEM)"], marker='o', markersize=8, label='EGAC (CEM)'),
    mlines.Line2D([], [], color=local_colors["EGAC (No CEM)"], marker='o', markersize=8, label='EGAC (No CEM)')
  ]
  ax.legend(handles=legend_handles, loc="best", framealpha=0.9, edgecolor="black")

  pdf_path = os.path.join(output_path, f"{filename}.pdf")
  png_path = os.path.join(output_path, f"{filename}.png")
  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")
  plt.close()

  print(f"  Saved forest plot: {pdf_path}")


def plot_noise_robustness_from_df(algorithms, snr_df, env_id, env_out_dir):
  """
  Renders IQM and confidence interval as noise increases for a single environment for a set of algorithms.
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 14,
    "figure.figsize": (16, 9),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, ax = plt.subplots()

  for algo_name in algorithms:
    algo_data = snr_df[snr_df['Algorithm'] == algo_name].sort_values('SNR')

    plot_snrs = algo_data['SNR']
    iqm = algo_data['IQM'].values
    lower = algo_data['Lower_CI'].values
    upper = algo_data['Upper_CI'].values

    color = COLORS.get(algo_name, "#999999")
    ax.plot(plot_snrs, iqm, label=algo_name, color=color, linewidth=2.0, marker='o')
    ax.fill_between(plot_snrs, lower, upper, color=color, alpha=0.15, edgecolor="none")

  title = f"Robustness to Noise {env_id} (IQM)".strip()
  ax.set_title(title)
  ax.set_xlabel("Signal-to-Noise Ratio (SNR)")
  ax.set_ylabel("IQM Return")

  ax.legend(loc="upper right", framealpha=0.9, edgecolor="black")

  # Format the X-axis for log scale and reverse it
  ax.set_xscale('log')
  ax.invert_xaxis()

  # Add explicit limits so 200 and 0.33 aren't cut off by the plot borders
  ax.set_xlim(300, 0.2)

  # Custom X-ticks to show infinity
  tick_locs = [200, 100, 20, 5, 1, 0.33]
  tick_labels = ['$\infty$', '100', '20', '5', '1', '0.33']
  ax.set_xticks(tick_locs)
  ax.set_xticklabels(tick_labels)

  ax.grid(True, linestyle='--', alpha=0.6)

  pdf_path = os.path.join(env_out_dir, f"{env_id}_noise_robustness.pdf")
  png_path = os.path.join(env_out_dir, f"{env_id}_noise_robustness.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")
  plt.close()

  print(f"  Saved figure: {pdf_path}")


def plot_noise_robustness_from_dfs_grid(environments, algorithms, envs_snr_dfs, output_path):
  """
  Renders IQM and confidence interval as noise increases for all environments for a set of algorithms in a 3x2 grid.
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 14,
    "figure.figsize": (16, 9),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, axes = plt.subplots(nrows=2, ncols=3)
  axes = axes.flatten()

  lines_for_legend = []
  labels_for_legend = []

  for i, env_id in enumerate(environments):
    ax = axes[i]
    snr_df = envs_snr_dfs[env_id]

    for algo_name in algorithms:
      algo_data = snr_df[snr_df['Algorithm'] == algo_name].sort_values('SNR')

      plot_snrs = algo_data['SNR']
      iqm = algo_data['IQM'].values
      lower = algo_data['Lower_CI'].values
      upper = algo_data['Upper_CI'].values

      color = COLORS.get(algo_name, "#999999")
      line, = ax.plot(plot_snrs, iqm, label=algo_name, color=color, linewidth=2.0, marker='o')
      ax.fill_between(plot_snrs, lower, upper, color=color, alpha=0.15, edgecolor="none")

      if i == 0:
        lines_for_legend.append(line)
        labels_for_legend.append(algo_name)

    ax.set_title(f"{env_id}")

    # Format the X-axis for log scale and reverse it
    ax.set_xscale('log')
    ax.invert_xaxis()

    # Add explicit limits so 200 and 0.33 aren't cut off by the plot borders
    ax.set_xlim(300, 0.2)

    # Custom X-ticks to show infinity
    tick_locs = [200, 100, 20, 5, 1, 0.33]
    tick_labels = ['$\infty$', '100', '20', '5', '1', '0.33']
    ax.set_xticks(tick_locs)
    ax.set_xticklabels(tick_labels)

    ax.grid(True, linestyle='--', alpha=0.6)

    # Apply axis labels only to the outer edges to reduce clutter
    if i >= 2:
      ax.set_xlabel("Signal-to-Noise Ratio (SNR)")
    if i % 3 == 0:
      ax.set_ylabel("IQM Return")

  # Configure the 6th empty subplot for the global legend
  legend_ax = axes[5]
  legend_ax.axis('off')

  legend_ax.legend(
    lines_for_legend,
    labels_for_legend,
    loc='center',
    framealpha=0.9,
    edgecolor="black",
    fontsize=16,
    title="Algorithms",
    title_fontsize=18
  )

  plt.subplots_adjust(wspace=0.25, hspace=0.35)

  os.makedirs(output_path, exist_ok=True)
  pdf_path = os.path.join(output_path, "combined_noise_robustness.pdf")
  png_path = os.path.join(output_path, "combined_noise_robustness.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")

  plt.close()

  print(f"  Saved combined figure: {pdf_path}")


def plot_normalised_noise_robustness_from_dfs_grid(environments, algorithms, envs_snr_dfs, output_path,
                                                   filename="combined_normalised_noise_robustness"):
  """
  Renders Normalised IQM (% of clean baseline) and confidence interval as noise increases
  for all environments for a set of algorithms in a 3x2 grid.
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 14,
    "figure.figsize": (16, 7),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, axes = plt.subplots(nrows=2, ncols=3)
  axes = axes.flatten()

  lines_for_legend = []
  labels_for_legend = []

  for i, env_id in enumerate(environments):
    ax = axes[i]
    snr_df = envs_snr_dfs[env_id]

    for algo_name in algorithms:
      algo_data = snr_df[snr_df['Algorithm'] == algo_name].sort_values('SNR', ascending=False)

      # Extract the baseline IQM (which is at SNR 200.0, our infinity proxy)
      baseline_iqm = algo_data.loc[algo_data['SNR'] == algo_data['SNR'].max(), 'IQM'].values[0]

      plot_snrs = algo_data['SNR']

      # Safely normalise the IQM and the confidence bounds
      if baseline_iqm != 0:
        norm_iqm = (algo_data['IQM'].values / baseline_iqm) * 100.0
        norm_lower = (algo_data['Lower_CI'].values / baseline_iqm) * 100.0
        norm_upper = (algo_data['Upper_CI'].values / baseline_iqm) * 100.0
      else:
        norm_iqm = algo_data['IQM'].values * 0.0
        norm_lower = algo_data['Lower_CI'].values * 0.0
        norm_upper = algo_data['Upper_CI'].values * 0.0

      color = COLORS.get(algo_name, "#999999")
      line, = ax.plot(plot_snrs, norm_iqm, label=algo_name, color=color, linewidth=2.0, marker='o')
      ax.fill_between(plot_snrs, norm_lower, norm_upper, color=color, alpha=0.15, edgecolor="none")

      if i == 0:
        lines_for_legend.append(line)
        labels_for_legend.append(algo_name)

    ax.set_title(f"{env_id}")

    # Format the X-axis for log scale and reverse it
    ax.set_xscale('log')
    ax.invert_xaxis()

    # Add explicit limits so 200 and 0.33 aren't cut off by the plot borders
    ax.set_xlim(300, 0.2)

    # Custom X-ticks to show infinity
    tick_locs = [200, 100, 20, 5, 1, 0.33]
    tick_labels = ['$\\infty$', '100', '20', '5', '1', '0.33']
    ax.set_xticks(tick_locs)
    ax.set_xticklabels(tick_labels)

    ax.grid(True, linestyle='--', alpha=0.6)

    # Add horizontal lines at 100% and 0% to anchor the visual
    ax.axhline(100, color='gray', linestyle=':', alpha=0.7)
    ax.axhline(0, color='black', linewidth=0.8)

    # Apply axis labels only to the outer edges to reduce clutter
    if i >= 2:
      ax.set_xlabel("Signal-to-Noise Ratio (SNR)")
    if i % 3 == 0:
      ax.set_ylabel("Normalised Return")

  # Configure the 6th empty subplot for the global legend
  legend_ax = axes[5]
  legend_ax.axis('off')

  legend_ax.legend(
    lines_for_legend,
    labels_for_legend,
    loc='center',
    framealpha=0.9,
    edgecolor="black",
    fontsize=16,
    title="Algorithms",
    title_fontsize=18
  )

  plt.subplots_adjust(wspace=0.25, hspace=0.35)

  os.makedirs(output_path, exist_ok=True)
  pdf_path = os.path.join(output_path, f"{filename}.pdf")
  png_path = os.path.join(output_path, f"{filename}.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")

  plt.close()

  print(f"  Saved normalized combined figure: {pdf_path}")


def plot_grouped_bar_iqm(environments, variants, summary_df, output_path, filename="egac_variants_grouped_bar"):
  """
  Renders a grouped bar chart of Final IQM with 95% CI error bars
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.figsize": (10, 4),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, ax = plt.subplots()

  n_envs = len(environments)
  n_vars = len(variants)
  indices = np.arange(n_envs)
  bar_width = 0.18
  group_offset = (n_vars - 1) * bar_width / 2.0

  for v_idx, var_name in enumerate(variants):
    x_positions = indices - group_offset + (v_idx * bar_width)
    iqm_vals = []
    yerr_lower = []
    yerr_upper = []

    for env_id in environments:
      row = summary_df[(summary_df['Environment'] == env_id) & (summary_df['Variant'] == var_name)]
      if not row.empty:
        iqm = row['Final_IQM'].values[0]
        lci = row['Final_LCI'].values[0]
        uci = row['Final_UCI'].values[0]
        iqm_vals.append(iqm)
        yerr_lower.append(max(0.0, iqm - lci))
        yerr_upper.append(max(0.0, uci - iqm))
      else:
        iqm_vals.append(0.0)
        yerr_lower.append(0.0)
        yerr_upper.append(0.0)

    yerr = np.array([yerr_lower, yerr_upper])
    color = COLORS.get(var_name, "#999999")

    ax.bar(
      x_positions, iqm_vals, width=bar_width,
      yerr=yerr, capsize=3, label=var_name,
      color=color, edgecolor="black", linewidth=0.8, alpha=0.9
    )

  ax.set_xticks(indices)
  ax.set_xticklabels(environments)
  ax.set_ylabel("Final IQM Score at 1M Steps [95% CI]")
  #ax.set_title("EGAC Algorithmic Comparison")
  ax.grid(True, axis='y', linestyle='--', alpha=0.5)
  ax.legend(loc="upper right", framealpha=0.9, edgecolor="black")

  os.makedirs(output_path, exist_ok=True)
  pdf_path = os.path.join(output_path, f"{filename}.pdf")
  png_path = os.path.join(output_path, f"{filename}.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")
  plt.close()

  print(f"  Saved summary grouped bar chart: {pdf_path}")


def plot_egac_variants_appendix_grid(environments, variants, envs_ts_dfs, output_path, filename="egac_variants_grid"):
  """
  Renders a 2x3 grid of 1M-step learning curves comparing the 4 policy/scaling variants.
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 12,
    "figure.figsize": (14, 9),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, axes = plt.subplots(nrows=2, ncols=3)
  axes = axes.flatten()

  lines_for_legend = []
  labels_for_legend = []

  for i, env_id in enumerate(environments):
    ax = axes[i]
    ts_df = envs_ts_dfs.get(env_id, pd.DataFrame())

    if ts_df.empty:
      ax.set_title(f"{env_id} (Missing)")
      continue

    for var_name in variants:
      var_data = ts_df[ts_df['Variant'] == var_name].sort_values('Step')
      if var_data.empty:
        continue

      plot_steps = var_data['Step'].values / 1_000_000
      iqm = var_data['IQM'].values
      lower = var_data['Lower_CI'].values
      upper = var_data['Upper_CI'].values

      color = COLORS.get(var_name, "#999999")
      line, = ax.plot(plot_steps, iqm, label=var_name, color=color, linewidth=2.0)
      ax.fill_between(plot_steps, lower, upper, color=color, alpha=0.15, edgecolor="none")

      if i == 0:
        lines_for_legend.append(line)
        labels_for_legend.append(var_name)

    ax.set_title(env_id)
    ax.set_xlabel("Steps (Millions)")
    if i % 3 == 0:
      ax.set_ylabel("IQM Return")

    ax.set_xlim([0, 1.0])
    ax.grid(True, linestyle='--', alpha=0.6)

  # Use 6th subplot for the shared legend
  legend_ax = axes[5]
  legend_ax.axis('off')
  legend_ax.legend(
    lines_for_legend,
    labels_for_legend,
    loc='center',
    framealpha=0.9,
    edgecolor="black",
    fontsize=13,
    title="Variants",
    title_fontsize=14
  )

  plt.subplots_adjust(wspace=0.25, hspace=0.35)

  os.makedirs(output_path, exist_ok=True)
  pdf_path = os.path.join(output_path, f"{filename}.pdf")
  png_path = os.path.join(output_path, f"{filename}.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")
  plt.close()

  print(f"  Saved appendix grid learning curves: {pdf_path}")


def plot_normalised_degradation_profile(summary_df, output_path, filename="component_degradation_profile"):
  """
  Renders a Horizontal Diverging Bar Chart showing the relative % change in Final IQM
  relative to the full EGAC baseline.
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.figsize": (10, 4),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  ablation_labels = [
    'Standard Critic',
    'No Target Smoothing',
    'No Magnitude Penalty',
    'CEM Kappa Update (MLE)',
    'No AWD'
  ]

  env_order = ['Ant-v4', 'Humanoid-v4', 'Walker2d-v4']

  fig, ax = plt.subplots()

  y_indices = np.arange(len(ablation_labels))
  bar_height = 0.24
  offsets = {'Ant-v4': bar_height, 'Humanoid-v4': 0.0, 'Walker2d-v4': -bar_height }

  for env_id in env_order:
    sub = summary_df[summary_df['Environment'] == env_id].set_index('Ablation_Label')
    deltas = [sub.loc[lbl, 'Delta_Pct'] if lbl in sub.index else 0.0 for lbl in ablation_labels]
    y_pos = y_indices + offsets[env_id]

    ax.barh(
      y_pos, deltas, height=bar_height,
      color=COLORS[env_id], label=env_id,
      edgecolor='black', linewidth=0.7, alpha=0.9
    )

  ax.axvline(0, color='black', linewidth=1.2, linestyle='--')
  ax.set_yticks(y_indices)
  ax.set_yticklabels(ablation_labels)
  ax.set_xlabel(r"Relative Change in Final IQM ($\% \Delta$ from Full EGAC Baseline)")
  # ax.set_title("Architectural Component Knockout Degradation Profile")
  ax.grid(True, axis='x', linestyle=':', alpha=0.6)
  ax.legend(loc='lower right', framealpha=0.9, edgecolor='black')

  os.makedirs(output_path, exist_ok=True)
  pdf_path = os.path.join(output_path, f"{filename}.pdf")
  png_path = os.path.join(output_path, f"{filename}.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")
  plt.close()

  print(f"  Saved degradation profile chart: {pdf_path}")


def plot_ablation_component_appendix_grid(ablation_configs, envs_ts_dict, output_path, filename="component_ablations_appendix_grid"):
  """
  Renders a 5x3 grid of 1M-step learning curves (5 ablations x 3 envs)
  comparing Full EGAC vs Knockout for Appendix.
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 10,
    "figure.figsize": (13, 15),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  environments = ['Ant-v4', 'Humanoid-v4', 'Walker2d-v4']
  n_rows = len(ablation_configs)
  n_cols = len(environments)

  fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, sharex=True)

  for r_idx, cfg in enumerate(ablation_configs):
    abl_label = cfg['label']
    abl_key = cfg['key']

    for c_idx, env_id in enumerate(environments):
      ax = axes[r_idx, c_idx]
      ts_df = envs_ts_dict.get((abl_key, env_id), pd.DataFrame())

      if not ts_df.empty:
        # 1. Full EGAC
        egac_data = ts_df[ts_df['Algorithm'] == 'EGAC'].sort_values('Step')
        if not egac_data.empty:
          steps = egac_data['Step'].values / 1_000_000
          ax.plot(steps, egac_data['IQM'], label="EGAC", color="#e41a1c", linewidth=1.8)
          ax.fill_between(steps, egac_data['Lower_CI'], egac_data['Upper_CI'], color="#e41a1c", alpha=0.15)

        # 2. Ablated variant
        abl_data = ts_df[ts_df['Algorithm'] != 'EGAC'].sort_values('Step')
        if not abl_data.empty:
          steps = abl_data['Step'].values / 1_000_000
          ax.plot(steps, abl_data['IQM'], label=abl_label, color="#377eb8", linewidth=1.8, linestyle="--")
          ax.fill_between(steps, abl_data['Lower_CI'], abl_data['Upper_CI'], color="#377eb8", alpha=0.15)

      ax.set_xlim([0, 1.0])
      ax.grid(True, linestyle='--', alpha=0.5)

      # Titles and labels
      if r_idx == 0:
        ax.set_title(f"{env_id}\n({abl_label})", pad=8)
      else:
        ax.set_title(f"{abl_label}", pad=6)

      if c_idx == 0:
        ax.set_ylabel("IQM Return")
      if r_idx == n_rows - 1:
        ax.set_xlabel("Steps (Millions)")

      if r_idx == 0 and c_idx == 0:
        ax.legend(loc="lower right", framealpha=0.85, edgecolor="black")

  plt.subplots_adjust(wspace=0.2, hspace=0.35)

  os.makedirs(output_path, exist_ok=True)
  pdf_path = os.path.join(output_path, f"{filename}.pdf")
  png_path = os.path.join(output_path, f"{filename}.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")
  plt.close()

  print(f"  Saved component ablations appendix grid: {pdf_path}")

def plot_diagnostic_metric_from_df_by_environment(
    environments,
    diagnostics_df,
    metric_name,
    metric_title,
    output_path,
    filename,
    ylabel=None,
    legend_loc="best"
):
  """
  Renders IQM curves and 95% CI bands across a set of environments for a single diagnostic metric.
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "legend.fontsize": 12,
    "figure.figsize": (8, 6),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, ax = plt.subplots()

  env_col = "Environment" if "Environment" in diagnostics_df.columns else "env"
  step_col = "step_bin" if "step_bin" in diagnostics_df.columns else "Step"

  metric_df = diagnostics_df[diagnostics_df["metric"] == metric_name]

  for env_id in environments:
    env_data = metric_df[metric_df[env_col] == env_id].sort_values(step_col)
    if env_data.empty:
      continue

    plot_steps = env_data[step_col].values / 1_000_000
    iqm = env_data["IQM"].values
    lower = env_data["Lower_CI"].values
    upper = env_data["Upper_CI"].values

    color = COLORS.get(env_id, "#999999")
    ax.plot(plot_steps, iqm, label=env_id, color=color, linewidth=2.5)
    ax.fill_between(plot_steps, lower, upper, color=color, alpha=0.15, edgecolor="none")

  ax.set_title(metric_title.strip())
  ax.set_xlabel("Steps (Millions)")
  ax.set_ylabel(ylabel if ylabel is not None else metric_title.strip())
  ax.set_xlim([0, 1.0])
  ax.grid(True, linestyle='--', alpha=0.6)
  ax.legend(loc=legend_loc, framealpha=0.9, edgecolor="black")

  os.makedirs(output_path, exist_ok=True)
  pdf_path = os.path.join(output_path, f"{filename}.pdf")
  png_path = os.path.join(output_path, f"{filename}.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")
  plt.close()

  print(f"  Saved diagnostic figure: {pdf_path}")


def plot_diagnostic_metric_from_df_by_environment_grid(
    environments,
    diagnostics_df,
    metric_details,
    output_path,
    filename
):
  """
  Renders IQM curves and 95% CI bands across a set of environments for a collection diagnostic metric in a 3x2 grid
  of plots.
  """
  assert(len(metric_details) == 6)

  env_col = "Environment" if "Environment" in diagnostics_df.columns else "env"
  step_col = "step_bin" if "step_bin" in diagnostics_df.columns else "Step"

  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 14,
    "figure.figsize": (12, 8),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, axes = plt.subplots(nrows=2, ncols=3)
  axes = axes.flatten()

  lines_for_legend = []
  labels_for_legend = []

  labels = ["A", "B", "C", "D", "E", "F"]

  for i, metric in enumerate(metric_details):
    ax = axes[i]
    metric_df = diagnostics_df[diagnostics_df["metric"] == metric["metric"]]

    for env_id in environments:
      env_data = metric_df[metric_df[env_col] == env_id].sort_values(step_col)
      if env_data.empty:
        continue

      plot_steps = env_data[step_col].values / 1_000_000
      iqm = env_data["IQM"].values
      lower = env_data["Lower_CI"].values
      upper = env_data["Upper_CI"].values

      color = COLORS.get(env_id, "#999999")
      line, = ax.plot(plot_steps, iqm, label=env_id, color=color, linewidth=2.5)
      ax.fill_between(plot_steps, lower, upper, color=color, alpha=0.15, edgecolor="none")

      if i == 0:
        lines_for_legend.append(line)
        labels_for_legend.append(env_id)
      if i > 2:
        ax.set_xlabel("Steps (Millions)")

    ax.set_title(f"{labels[i]}) {metric['title'].strip()}")
    ax.set_ylabel(metric["ylabel"] if metric["ylabel"] is not None else metric["title"].strip())
    ax.set_xlim([0, 1.0])
    ax.grid(True, linestyle='--', alpha=0.6)

  plt.subplots_adjust(bottom=0.14, wspace=0.3, hspace=0.25)

  fig.legend(
    lines_for_legend,
    labels_for_legend,
    loc='lower center',
    ncol=len(environments),
    framealpha=0.9,
    edgecolor="black",
    fontsize=14,
    bbox_to_anchor=(0.5, 0.0)
  )

  os.makedirs(output_path, exist_ok=True)
  pdf_path = os.path.join(output_path, f"{filename}.pdf")
  png_path = os.path.join(output_path, f"{filename}.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")
  plt.close()

  print(f"  Saved diagnostic figure: {pdf_path}")

def plot_diagnostic_metric_from_df_by_algorithm(
    algorithms,
    diagnostics_df,
    metric_name,
    metric_title,
    output_path,
    filename,
    ylabel=None,
    legend_loc="best",
    ylim=None,
    auto_scale_to_iqm=True,
    iqm_pad_top=0.20,
    iqm_pad_bottom=0.05
):
  """
  Renders IQM curves and 95% CI bands across algorithms for a single diagnostic metric.
  Truncates CI spikes outside the IQM trajectory range to prevent axis compression.
  """
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "legend.fontsize": 12,
    "figure.figsize": (8, 6),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, ax = plt.subplots()

  alg_col = "Algorithm" if "Algorithm" in diagnostics_df.columns else "alg"
  step_col = "step_bin" if "step_bin" in diagnostics_df.columns else "Step"

  metric_df = diagnostics_df[diagnostics_df["metric"] == metric_name]

  all_plotted_iqms = []

  for alg_id in algorithms:
    # Match case-insensitively to support both "EGAC" and "egac"
    env_data = metric_df[
      metric_df[alg_col].astype(str).str.lower() == alg_id.lower()
    ].sort_values(step_col)

    if env_data.empty:
      continue

    plot_steps = env_data[step_col].values / 1_000_000
    iqm = env_data["IQM"].values
    lower = env_data["Lower_CI"].values
    upper = env_data["Upper_CI"].values

    all_plotted_iqms.append(iqm)

    color = COLORS.get(alg_id, "#999999")
    ax.plot(plot_steps, iqm, label=alg_id, color=color, linewidth=2.5)
    # The filled region will be clipped to ax.set_ylim()
    ax.fill_between(plot_steps, lower, upper, color=color, alpha=0.15, edgecolor="none")

  ax.set_title(metric_title.strip())
  ax.set_xlabel("Steps (Millions)")
  ax.set_ylabel(ylabel if ylabel is not None else metric_title.strip())
  ax.set_xlim([0, 1.0])
  ax.grid(True, linestyle='--', alpha=0.6)

  # Adjust the y-axis scaling
  if ylim is not None:
    ax.set_ylim(ylim)
  elif auto_scale_to_iqm and len(all_plotted_iqms) > 0:
    combined_iqm = np.concatenate(all_plotted_iqms)
    min_iqm = np.min(combined_iqm)
    max_iqm = np.max(combined_iqm)
    iqm_span = max_iqm - min_iqm if max_iqm != min_iqm else max(abs(max_iqm), 1.0)

    # Upper bound includes headroom for the legend
    y_upper = max_iqm + (iqm_pad_top * iqm_span)

    # Lower bound respects zero-floor for positive metrics (losses, Q-values)
    if min_iqm >= 0:
      y_lower = max(0.0, min_iqm - (iqm_pad_bottom * iqm_span))
    else:
      y_lower = min_iqm - (iqm_pad_bottom * iqm_span)

    ax.set_ylim([y_lower, y_upper])

  ax.legend(loc=legend_loc, framealpha=0.9, edgecolor="black")

  os.makedirs(output_path, exist_ok=True)
  pdf_path = os.path.join(output_path, f"{filename}.pdf")
  png_path = os.path.join(output_path, f"{filename}.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")
  plt.close()

  print(f"  Saved diagnostic figure: {pdf_path}")


def plot_diagnostic_grid(
    diagnostics_df,
    series_by,
    series_items,
    panel_details,
    output_path,
    filename,
    nrows=2,
    ncols=3,
    auto_scale_to_iqm=True,
    iqm_pad_top=0.20,
    iqm_pad_bottom=0.05
):
  """
  Renders a multi-panel grid (default 2x3) of diagnostic metrics from a tidy DataFrame.
  Can be configured to plot series lines by 'environment' or by 'algorithm'.
  """
  n_panels = nrows * ncols
  assert len(panel_details) == n_panels, f"Expected {n_panels} panel definitions, got {len(panel_details)}"

  env_col = "Environment" if "Environment" in diagnostics_df.columns else "env"
  alg_col = "Algorithm" if "Algorithm" in diagnostics_df.columns else "alg"
  step_col = "step_bin" if "step_bin" in diagnostics_df.columns else "Step"

  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 14,
    "figure.figsize": (16, 7),
    "figure.dpi": 300,
    "savefig.bbox": "tight"
  })

  fig, axes = plt.subplots(nrows=nrows, ncols=ncols)
  axes = axes.flatten()

  lines_for_legend = []
  labels_for_legend = []
  labels = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]

  for i, panel in enumerate(panel_details):
    ax = axes[i]
    panel_df = diagnostics_df.copy()

    # Filter by panel specifications
    if "metric" in panel and panel["metric"] is not None:
      panel_df = panel_df[panel_df["metric"] == panel["metric"]]
    if "env" in panel and panel["env"] is not None:
      panel_df = panel_df[panel_df[env_col].astype(str).str.lower() == panel["env"].lower()]
    if "alg" in panel and panel["alg"] is not None:
      panel_df = panel_df[panel_df[alg_col].astype(str).str.lower() == panel["alg"].lower()]

    scale = panel.get("scale_factor", 1.0)
    all_panel_iqms = []

    for item in series_items:
      if series_by.lower().startswith("env"):
        sub = panel_df[panel_df[env_col].astype(str).str.lower() == item.lower()]
      else:
        sub = panel_df[panel_df[alg_col].astype(str).str.lower() == item.lower()]

      sub = sub.sort_values(step_col)
      if sub.empty:
        continue

      plot_steps = sub[step_col].values / 1_000_000
      iqm = sub["IQM"].values * scale
      lower = sub["Lower_CI"].values * scale
      upper = sub["Upper_CI"].values * scale

      all_panel_iqms.append(iqm)

      color = COLORS.get(item, "#999999")
      line, = ax.plot(plot_steps, iqm, label=item, color=color, linewidth=2.2)
      ax.fill_between(plot_steps, lower, upper, color=color, alpha=0.15, edgecolor="none")

      # Collect unique items for the shared figure legend from the first panel
      if i == 0:
        lines_for_legend.append(line)
        labels_for_legend.append(item)

    # Configure axes, title, and limits
    prefix = f"{labels[i]}) " if i < len(labels) else ""
    ax.set_title(f"{prefix}{panel['title'].strip()}")
    ax.set_ylabel(panel.get("ylabel", panel["title"].strip()))
    ax.set_xlim([0, 1.0])
    ax.grid(True, linestyle="--", alpha=0.6)

    if i >= (nrows - 1) * ncols:
      ax.set_xlabel("Steps (Millions)")

    # Manage y-limits: explicit override vs. auto-scaling to central IQM
    if panel.get("ylim") is not None:
      ax.set_ylim(panel["ylim"])
    elif auto_scale_to_iqm and len(all_panel_iqms) > 0:
      combined_iqm = np.concatenate(all_panel_iqms)
      min_iqm = np.min(combined_iqm)
      max_iqm = np.max(combined_iqm)
      iqm_span = max_iqm - min_iqm if max_iqm != min_iqm else max(abs(max_iqm), 1.0)

      y_upper = max_iqm + (iqm_pad_top * iqm_span)
      y_lower = max(0.0, min_iqm - (iqm_pad_bottom * iqm_span)) if min_iqm >= 0 else min_iqm - (iqm_pad_bottom * iqm_span)
      ax.set_ylim([y_lower, y_upper])

  plt.subplots_adjust(bottom=0.14, wspace=0.25, hspace=0.28)

  # Central shared bottom legend
  fig.legend(
    lines_for_legend,
    labels_for_legend,
    loc="lower center",
    ncol=len(series_items),
    framealpha=0.9,
    edgecolor="black",
    fontsize=14,
    bbox_to_anchor=(0.5, 0.0)
  )

  os.makedirs(output_path, exist_ok=True)
  pdf_path = os.path.join(output_path, f"{filename}.pdf")
  png_path = os.path.join(output_path, f"{filename}.png")

  plt.savefig(pdf_path, format="pdf")
  plt.savefig(png_path, format="png")
  plt.close()

  print(f"  Saved diagnostic grid figure: {pdf_path}")
