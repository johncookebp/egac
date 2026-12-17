# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import pandas as pd

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

def save_performance_benchmark_table(all_envs_summary_df, output_dir, table_label="tab:main_benchmark_results",
                                     table_caption="Main Benchmark Performance"):
  """Output the Performance Benchmark LaTeX table."""
  os.makedirs(output_dir, exist_ok=True)
  input_summary_csv_path = os.path.join(output_dir, "experiment_summary.csv")
  output_tex_path = os.path.join(output_dir, "main_benchmark_results_table.tex")

  all_envs_summary_df.to_csv(input_summary_csv_path, index=False)

  latex_code = []
  latex_code.append("\\begin{table}[htb]")
  latex_code.append(f"\\caption{{{table_caption}}}")
  latex_code.append("\\bigskip")
  latex_code.append("\\begin{center}")
  latex_code.append(f"\\label{{{table_label}}}")
  latex_code.append("\\begin{tabular}{|l|l|c|c|c|}")
  latex_code.append("\\hline")
  latex_code.append(
    "\\textbf{Environment} & \\textbf{Algorithm} & \\textbf{Final IQM [95\\% CI]} & \\textbf{Sample Eff.} & \\textbf{Time} \\\\")
  latex_code.append("\\hline\n\\hline")

  current_env = ""
  grouped = all_envs_summary_df.groupby('Environment', sort=False)

  for env_name, env_df in grouped:
    max_iqm = env_df['Final_IQM'].max()
    max_auc = env_df['AUC_IQM'].max()

    first_row = True
    for _, row in env_df.iterrows():
      env_str = env_name if first_row else ""
      if first_row and current_env != "":
        latex_code.append("\\hline")
      current_env = env_name
      first_row = False

      algo = row['Algorithm'].upper()
      iqm_str = f"{row['Final_IQM']:.0f}"
      ci_str = f"[{row['Final_LCI']:.0f}, {row['Final_UCI']:.0f}]"
      final_cell = f"\\textbf{{{iqm_str} {ci_str}}}" if row['Final_IQM'] == max_iqm else f"{iqm_str} {ci_str}"

      auc_str = f"{row['AUC_IQM']:.0f}"
      auc_cell = f"\\textbf{{{auc_str}}}" if row['AUC_IQM'] == max_auc else auc_str

      time_str = f"{row['Time_Mins']:.1f}m" if 'Time_Mins' in row and pd.notna(row['Time_Mins']) else "N/A"
      latex_code.append(f"{env_str:<15} & {algo:<8} & {final_cell:<32} & {auc_cell:<16} & {time_str:>6} \\\\")

  latex_code.append("\\hline\n\\end{tabular}\n\\end{center}\n\\end{table}\n")

  with open(output_tex_path, "w") as f:
    f.write("\n".join(latex_code))

  print(f"  Performance Benchmark LaTeX Table saved to: {output_tex_path}")


def save_ablation_variance_table(all_envs_summary_df, output_dir, table_label="tab:ablation_variance"):
  """Output the ablation variance table."""
  os.makedirs(output_dir, exist_ok=True)
  output_tex_path = os.path.join(output_dir, "ablation_nocem_summary_table.tex")

  # Calculate the CI Width (Spread)
  all_envs_summary_df['CI_Spread'] = all_envs_summary_df['Final_UCI'] - all_envs_summary_df['Final_LCI']

  latex_code = []
  latex_code.append("\\begin{table}[htb]")
  latex_code.append(
    "\\caption{Robustness to Stochastic Variance}")
  latex_code.append("\\bigskip")
  latex_code.append("\\begin{center}")
  latex_code.append(f"\\label{{{table_label}}}")
  latex_code.append("\\begin{tabular}{|l|l|c|c|c|}")
  latex_code.append("\\hline")
  latex_code.append(
    "\\textbf{Environment} & \\textbf{Algorithm} & \\textbf{Final IQM [95\\% CI]} & \\textbf{CI Spread} & \\textbf{Sample Eff.} \\\\")
  latex_code.append("\\hline")
  latex_code.append("\\hline")

  current_env = ""
  grouped = all_envs_summary_df.groupby('Environment', sort=False)

  for env_name, env_df in grouped:
    first_row = True
    min_spread = env_df['CI_Spread'].min()
    max_iqm = env_df['Final_IQM'].max()
    max_auc = env_df['AUC_IQM'].max()

    for _, row in env_df.iterrows():
      env_str = env_name if first_row else ""
      if first_row and current_env != "":
        latex_code.append("\\hline")
      current_env = env_name
      first_row = False

      algo = row['Algorithm']

      iqm_str = f"{row['Final_IQM']:.0f}"
      ci_str = f"[{row['Final_LCI']:.0f}, {row['Final_UCI']:.0f}]"
      final_cell = f"\\textbf{{{iqm_str} {ci_str}}}" if row['Final_IQM'] == max_iqm else f"{iqm_str} {ci_str}"

      spread_str = f"{row['CI_Spread']:.0f}"
      spread_cell = f"\\textbf{{{spread_str}}}" if row['CI_Spread'] == min_spread else spread_str

      auc_str = f"{row['AUC_IQM']:.0f}"
      auc_cell = f"\\textbf{{{auc_str}}}" if row['AUC_IQM'] == max_auc else auc_str

      latex_code.append(f"{env_str:<15} & {algo:<14} & {final_cell:<32} & {spread_cell:<15} & {auc_cell:<15} \\\\")

  latex_code.append("\\hline")
  latex_code.append("\\end{tabular}")
  latex_code.append("\\end{center}")
  latex_code.append("\\end{table}\n")

  with open(output_tex_path, "w") as f:
    f.write("\n".join(latex_code))

  print(f"  Ablation No-CEM LaTeX Table saved to: {output_tex_path}")


def save_combined_delay_table(df_10, df_20, output_dir):
  """Output the combined delay table."""
  os.makedirs(output_dir, exist_ok=True)
  output_tex_path = os.path.join(output_dir, "delayed_reward_summary_table.tex")

  # Merge the 10-step and 20-step dataframes
  df_merged = pd.merge(df_10, df_20, on=['Environment', 'Algorithm'], suffixes=('_10', '_20'), how='outer')

  latex_code = []
  latex_code.append("\\begin{table}[htb]")
  latex_code.append(
    "\\caption{Delayed Reward Performance}")
  latex_code.append("\\bigskip")
  latex_code.append("\\begin{center}")
  latex_code.append("\\label{tab:delayed_reward_results}")
  latex_code.append("\\begin{tabular}{|l|l|c|c|}")
  latex_code.append("\\hline")
  latex_code.append("\textbf{Environment} & \textbf{Algorithm} &")
  latex_code.append("\begin{tabular}{@{}c@{}}\textbf{10-Step Delay}\\\textbf{IQM [95\\% CI]}\\end{tabular} &")
  latex_code.append("\begin{tabular}{@{}c@{}}\textbf{20-Step Delay}\\\textbf{IQM [95\\% CI]}\\end{tabular} \\\\")
  latex_code.append("\\hline")
  latex_code.append("\\hline")

  current_env = ""
  grouped = df_merged.groupby('Environment', sort=False)

  for env_name, env_df in grouped:
    max_iqm_10 = env_df['Final_IQM_10'].max()
    max_iqm_20 = env_df['Final_IQM_20'].max()

    first_row = True
    for _, row in env_df.iterrows():
      env_str = env_name if first_row else ""
      if first_row and current_env != "":
        latex_code.append("\\hline")  # Divider line between environment blocks
      current_env = env_name
      first_row = False

      algo = row['Algorithm'].upper()

      # Format 10-step cell
      if pd.notna(row['Final_IQM_10']):
        iqm_10_str = f"{row['Final_IQM_10']:.0f}"
        ci_10_str = f"[{row['Final_LCI_10']:.0f}, {row['Final_UCI_10']:.0f}]"
        if row['Final_IQM_10'] == max_iqm_10:
          cell_10 = f"\\textbf{{{iqm_10_str} {ci_10_str}}}"
        else:
          cell_10 = f"{iqm_10_str} {ci_10_str}"
      else:
        cell_10 = "N/A"

      # Format 20-step cell
      if pd.notna(row['Final_IQM_20']):
        iqm_20_str = f"{row['Final_IQM_20']:.0f}"
        ci_20_str = f"[{row['Final_LCI_20']:.0f}, {row['Final_UCI_20']:.0f}]"
        if row['Final_IQM_20'] == max_iqm_20:
          cell_20 = f"\\textbf{{{iqm_20_str} {ci_20_str}}}"
        else:
          cell_20 = f"{iqm_20_str} {ci_20_str}"
      else:
        cell_20 = "N/A"

      latex_code.append(f"{env_str:<15} & {algo:<8} & {cell_10:<34} & {cell_20:<34} \\\\")

  latex_code.append("\\hline")
  latex_code.append("\\end{tabular}")
  latex_code.append("\\end{center}")
  latex_code.append("\\end{table}\n")

  with open(output_tex_path, "w") as f:
    f.write("\n".join(latex_code))

  print(f"  Delayed Reward LaTeX Table saved to: {output_tex_path}")

def save_egac_variants_table(summary_df, output_dir, table_label="tab:architeture_variants"):
  """
  Outputs LaTeX table for the 2x2 Factorial Ablation (Policy Intent x Action Scaling).
  """
  os.makedirs(output_dir, exist_ok=True)
  output_tex_path = os.path.join(output_dir, "policy_scaling_ablation_table.tex")

  latex_code = []
  latex_code.append("\\begin{table}[htb]")
  latex_code.append("\\caption{EGAC Architecture Variant Comparison}")
  latex_code.append("\\bigskip")
  latex_code.append("\\begin{center}")
  latex_code.append(f"\\label{{{table_label}}}")
  latex_code.append("\\begin{tabular}{|l|l|c|c|c|}")
  latex_code.append("\\hline")
  latex_code.append("\\textbf{Environment} & \\textbf{Configuration} & \\textbf{Final IQM [95\\% CI]} & \\textbf{Sample Eff.} & \\textbf{Time} \\\\")
  latex_code.append("\\hline\\hline")

  current_env = ""
  grouped = summary_df.groupby('Environment', sort=False)

  for env_name, env_df in grouped:
    max_iqm = env_df['Final_IQM'].max()
    max_auc = env_df['AUC_IQM'].max()

    first_row = True
    for _, row in env_df.iterrows():
      env_str = env_name if first_row else ""
      if first_row and current_env != "":
        latex_code.append("\\hline")
      current_env = env_name
      first_row = False

      var_name = row['Variant']
      iqm_str = f"{row['Final_IQM']:.0f}"
      ci_str = f"[{row['Final_LCI']:.0f}, {row['Final_UCI']:.0f}]"
      final_cell = f"\\textbf{{{iqm_str} {ci_str}}}" if row['Final_IQM'] == max_iqm else f"{iqm_str} {ci_str}"

      auc_str = f"{row['AUC_IQM']:.0f}"
      auc_cell = f"\\textbf{{{auc_str}}}" if row['AUC_IQM'] == max_auc else auc_str

      time_str = f"{row['Time_Mins']:.1f}m" if 'Time_Mins' in row and pd.notna(row['Time_Mins']) else "N/A"
      latex_code.append(f"{env_str:<15} & {var_name:<26} & {final_cell:<34} & {auc_cell:<16} & {time_str:>6} \\\\")


  latex_code.append("\\hline\n\\end{tabular}\n\\end{center}\n\\end{table}\n")

  with open(output_tex_path, "w") as f:
    f.write("\n".join(latex_code))

  print(f"  Policy Scaling LaTeX Table saved to: {output_tex_path}")

def save_component_ablation_table(summary_df, output_dir, table_label="tab:component_ablation_results"):
  """
  Outputs LaTeX table for the 5 Leave-One-Out Component Ablations across Ant, Walker2d, and Humanoid.
  """
  os.makedirs(output_dir, exist_ok=True)
  output_tex_path = os.path.join(output_dir, "component_ablation_table.tex")

  summary_df['CI_Spread'] = summary_df['Final_UCI'] - summary_df['Final_LCI']

  latex_code = []
  latex_code.append("\\begin{table}[htb]")
  latex_code.append("\\caption{Architectural Component Ablation Performance}")
  latex_code.append("\\bigskip")
  latex_code.append("\\begin{center}")
  latex_code.append(f"\\label{{{table_label}}}")
  latex_code.append("\\begin{tabular}{|l|l|c|c|c|}")
  latex_code.append("\\hline")
  latex_code.append("\\textbf{Environment} & \\textbf{Configuration} & \\textbf{Final IQM [95\\% CI]} & \\textbf{CI Spread} & \\textbf{Sample Eff.} \\\\")
  latex_code.append("\\hline\\hline")

  current_env = ""
  grouped = summary_df.groupby('Environment', sort=False)

  for env_name, env_df in grouped:
    first_row = True

    for _, row in env_df.iterrows():
      env_str = env_name if first_row else ""
      if first_row and current_env != "":
        latex_code.append("\\hline")
      current_env = env_name
      first_row = False

      algo_name = row['Algorithm']
      iqm_str = f"{row['Final_IQM']:.0f}"
      ci_str = f"[{row['Final_LCI']:.0f}, {row['Final_UCI']:.0f}]"
      final_cell = f"{iqm_str} {ci_str}"

      spread_cell = f"{row['CI_Spread']:.0f}"
      auc_cell = f"{row['AUC_IQM']:.0f}"

      latex_code.append(f"{env_str:<15} & {algo_name:<24} & {final_cell:<34} & {spread_cell:<15} & {auc_cell:<15} \\\\")

  latex_code.append("\\hline\n\\end{tabular}\n\\end{center}\n\\end{table}\n")

  with open(output_tex_path, "w") as f:
    f.write("\n".join(latex_code))

  print(f"  Component Ablation LaTeX Table saved to: {output_tex_path}")

def save_computable_lipschitz_table(summary_df, output_dir, table_label="tab:computable_lipschitz_results",
                                     table_caption="Empirical Lipschitz Bounds"):
  """Outputs streamlined 6-column LaTeX table for Computable Lipschitz Bounds."""
  os.makedirs(output_dir, exist_ok=True)
  output_tex_path = os.path.join(output_dir, "computable_lipschitz_summary_table.tex")

  latex_code = []
  latex_code.append("\\begin{table}[htb]")
  latex_code.append(f"\\caption{{{table_caption}}}")
  latex_code.append("\\bigskip")
  latex_code.append("\\begin{center}")
  latex_code.append(f"\\label{{{table_label}}}")
  latex_code.append("\\begin{tabular}{|l|l|c|c|c|c|}")
  latex_code.append("\\hline")
  latex_code.append(
    "\\textbf{Environment} & \\textbf{Algorithm} & \\textbf{Mean $\\delta_{\\min}$} & "
    "\\textbf{$L_\\mu$} & \\textbf{$L_r$} & \\textbf{$\\log_{10}(L_{\\text{comp}})$} \\\\"
  )
  latex_code.append("\\hline\\hline")

  current_env = ""
  grouped = summary_df.groupby('env_id', sort=False)

  for env_name, env_df in grouped:
    first_row = True

    for _, row in env_df.iterrows():
      env_str = env_name if first_row else ""
      if first_row and current_env != "":
        latex_code.append("\\hline")
      current_env = env_name
      first_row = False

      algo = row['algo_name'].upper()

      delta_str = f"{row['delta_min_mean']:.3f}" if pd.notna(row['delta_min_mean']) else "---"
      l_mu_str = f"{row['L_mu_mean']:,.0f}"
      l_r_str = f"{row['L_r_mean']:,.0f}" if row['L_r_mean'] > 0 else "---"
      log_comp_str = f"{row['log10_L_comp_mean']:.2f} $\\pm$ {row['log10_L_comp_std']:.2f}"

      latex_code.append(
        f"{env_str:<15} & {algo:<8} & {delta_str:<10} & {l_mu_str:<10} & "
        f"{l_r_str:<11} & {log_comp_str:<18} \\\\"
      )

  latex_code.append("\\hline\n\\end{tabular}\n\\end{center}\n\\end{table}\n")

  with open(output_tex_path, "w") as f:
    f.write("\n".join(latex_code))

  print(f"  Computable Lipschitz LaTeX Table saved to: {output_tex_path}")
