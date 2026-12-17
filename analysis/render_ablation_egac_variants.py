# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import glob
import pandas as pd
from utils.plotter import (
  plot_learning_curves_from_df,
  plot_grouped_bar_iqm,
  plot_egac_variants_appendix_grid
)
from utils.latex_generator import save_egac_variants_table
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

# Defines the 2x2 factorial variants and their corresponding experiment directory paths
VARIANTS_CONFIG = [
  {
    "name": "Det AMS",
    "exp_dir": REPO_ROOT / "output/benchmark_main",
    "algo_file": "egac"
  },
  {
    "name": "Det Fixed",
    "exp_dir": REPO_ROOT / "output/ablation_fixedradius",
    "algo_file": "egac"
  },
  {
    "name": "Stoch AMS",
    "exp_dir": REPO_ROOT / "output/ablation_stochastic",
    "algo_file": "egac"
  },
  {
    "name": "Stoch Fixed",
    "exp_dir": REPO_ROOT / "output/ablation_stochastic_fixedradius",
    "algo_file": "egac"
  }
]


def load_file_robust(env_dir, algo_prefix, suffix):
  """
  Tries loading '{algo_prefix}_{suffix}.csv'. If not found, attempts to fall back
  to any matching '*_{suffix}.csv' in that directory.
  """
  exact_path = os.path.join(env_dir, f"{algo_prefix}_{suffix}.csv")
  if os.path.exists(exact_path):
    return pd.read_csv(exact_path)

  # Fallback search if directory/algo was named e.g. 'egac_deterministic'
  matches = glob.glob(os.path.join(env_dir, f"*_{suffix}.csv"))
  if matches:
    return pd.read_csv(matches[0])

  return None


def render_ablation_egac_variants():
  print("\n================ Rendering EGAC Variants ================")

  base_out_dir = REPO_ROOT / "output/ablation_egac_variants"
  os.makedirs(base_out_dir, exist_ok=True)

  variant_names = [v["name"] for v in VARIANTS_CONFIG]
  summary_records = []
  envs_ts_dfs = {}

  for env_id in ENVIRONMENTS:
    env_ts_list = []

    for cfg in VARIANTS_CONFIG:
      var_name = cfg["name"]
      env_dir = os.path.join(cfg["exp_dir"], env_id)

      # 1. Load summary
      sum_df = load_file_robust(env_dir, cfg["algo_file"], "summary")
      if sum_df is not None and not sum_df.empty:
        row = sum_df.iloc[-1].to_dict()
        row["Environment"] = env_id
        row["Variant"] = var_name
        summary_records.append(row)
      else:
        print(f"  [Warning] Missing summary for {env_id} -> {var_name}")

      # 2. Load time-series
      ts_df = load_file_robust(env_dir, cfg["algo_file"], "iqm_time_series")
      if ts_df is not None and not ts_df.empty:
        ts_df["Variant"] = var_name
        ts_df["Algorithm"] = var_name
        env_ts_list.append(ts_df)
      else:
        print(f"  [Warning] Missing time-series for {env_id} -> {var_name}")

    if env_ts_list:
      combined_env_ts = pd.concat(env_ts_list, ignore_index=True)
      envs_ts_dfs[env_id] = combined_env_ts

      # Save per-environment detailed learning curve (Appendix)
      env_out_dir = os.path.join(base_out_dir, env_id)
      os.makedirs(env_out_dir, exist_ok=True)
      plot_learning_curves_from_df(variant_names, combined_env_ts, env_id, env_out_dir, title_suffix="Scaling Ablation")

  master_summary_df = pd.DataFrame(summary_records)
  if not master_summary_df.empty:
    master_summary_df.to_csv(os.path.join(base_out_dir, "egac_variants_summary.csv"), index=False)

    plot_grouped_bar_iqm(ENVIRONMENTS, variant_names, master_summary_df, base_out_dir)

    plot_egac_variants_appendix_grid(ENVIRONMENTS, variant_names, envs_ts_dfs, base_out_dir)

    save_egac_variants_table(master_summary_df, base_out_dir)

    print(f"\n✅ EGAC Variants rendering complete! Assets written to: {base_out_dir}")
  else:
    print("\nError: No summary records could be loaded.")


if __name__ == "__main__":
  render_ablation_egac_variants()
