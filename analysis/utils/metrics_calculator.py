# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd
from rliable import metrics

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

def calculate_time_averaged_return(data_matrix):
  """
  Calculates the time-averaged evaluation return for each seed.
  data_matrix shape: (num_seeds, num_steps)
  Returns: Array of shape (num_seeds,)
  """
  return np.mean(data_matrix, axis=1)


def calculate_iqm_and_ci(data_matrix, num_bootstraps=2000):
  """
  Calculates IQM, Lower CI, and Upper CI across a step matrix or 1D array.
  data_matrix shape: (num_seeds, num_steps)
  """
  if data_matrix.ndim == 1:
    data_matrix = data_matrix.reshape(-1, 1)

  num_seeds, num_steps = data_matrix.shape
  iqm_curve = np.zeros(num_steps)

  # Point Estimate (IQM)
  for i in range(num_steps):
    step_scores = data_matrix[:, i].reshape(1, num_seeds)
    iqm_curve[i] = metrics.aggregate_iqm(step_scores)

  # Bootstrapping for Confidence Intervals
  boot_indices = np.random.choice(num_seeds, size=(num_bootstraps, num_seeds), replace=True)
  boot_iqms = np.zeros((num_bootstraps, num_steps))

  for b in range(num_bootstraps):
    sampled_data = data_matrix[boot_indices[b], :]
    for i in range(num_steps):
      step_scores = sampled_data[:, i].reshape(1, num_seeds)
      boot_iqms[b, i] = metrics.aggregate_iqm(step_scores)

  # Extract 95% CI bounds
  lower_ci = np.percentile(boot_iqms, 2.5, axis=0)
  upper_ci = np.percentile(boot_iqms, 97.5, axis=0)

  return iqm_curve, lower_ci, upper_ci


def calculate_diagnostics_iqm_and_ci(
  df: pd.DataFrame,
  group_cols: list = None,
  bin_col: str = "step_bin",
  val_col: str = "value",
  seed_col: str = "seed",
  num_bootstraps: int = 2000
) -> pd.DataFrame:
  """
  Computes IQM and 95% bootstrap confidence intervals for all metrics in a
  diagnostic DataFrame.
  """
  if df.empty:
    return pd.DataFrame()

  if group_cols is None:
    candidate_cols = ["Environment", "env", "alg", "metric"]
    group_cols = [c for c in candidate_cols if c in df.columns]

  if not group_cols:
    raise ValueError("DataFrame must contain at least one grouping column (e.g., 'metric').")

  records = []

  # Group by metric (and environment/algorithm if present)
  for group_keys, group_df in df.groupby(group_cols):
    if not isinstance(group_keys, tuple):
      group_keys = (group_keys,)

    # Pivot: rows are seeds, columns are step bins
    pivot = group_df.pivot(index=seed_col, columns=bin_col, values=val_col)

    # Strictly sort columns to ensure chronological order
    step_bins = sorted(pivot.columns)
    data_matrix = pivot[step_bins].values

    # Compute IQM and bootstrap bounds using the core statistical engine
    iqm_curve, lower_ci, upper_ci = calculate_iqm_and_ci(data_matrix, num_bootstraps=num_bootstraps)

    group_dict = dict(zip(group_cols, group_keys))

    for idx, step_val in enumerate(step_bins):
      rec = {
        **group_dict,
        bin_col: step_val,
        "IQM": iqm_curve[idx],
        "Lower_CI": lower_ci[idx],
        "Upper_CI": upper_ci[idx]
      }
      records.append(rec)

  result_df = pd.DataFrame(records)
  cols_order = group_cols + [bin_col, "IQM", "Lower_CI", "Upper_CI"]
  return result_df[cols_order]
