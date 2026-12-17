# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import re
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing import event_accumulator
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util import tensor_util

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

SIZE_GUIDANCE = {
  event_accumulator.SCALARS: 0,
  event_accumulator.TENSORS: 0,
  event_accumulator.HISTOGRAMS: 1,
  event_accumulator.COMPRESSED_HISTOGRAMS: 1,
  event_accumulator.IMAGES: 1,
  event_accumulator.AUDIO: 1,
}

def extract_and_align_runs(file_paths, target_steps, metric_tag):
  """
  Extracts evaluation returns and interpolates them to a common step grid along with wall-clock time.
  """
  aligned_runs = []
  wall_times = []

  for fpath in file_paths:
    ea = EventAccumulator(fpath)
    ea.Reload()

    if metric_tag not in ea.Tags().get('scalars', []):
      continue

    events = ea.Scalars(metric_tag)
    steps = np.array([e.step for e in events])
    vals = np.array([e.value for e in events])

    # Calculate wall-clock time in minutes
    if len(events) > 1:
      total_time_mins = (events[-1].wall_time - events[0].wall_time) / 60.0
      wall_times.append(total_time_mins)

    # Interpolate onto the exact target grid
    aligned_vals = np.interp(target_steps, steps, vals)
    aligned_runs.append(aligned_vals)

  return np.array(aligned_runs), np.array(wall_times)


def extract_seed(ea: EventAccumulator, fpath: str = None):
  """
  Extracts the integer seed from the hyperparameters text summary tensor.
  Falls back to regex search on the file path if the tensor tag is missing.
  """
  tag_name = "hyperparameters/text_summary"
  available_tensors = ea.Tags().get('tensors', [])

  if tag_name in available_tensors:
    tensors = ea.Tensors(tag_name)
    if tensors:
      tensor_event = tensors[0]
      raw_arr = tensor_util.make_ndarray(tensor_event.tensor_proto)

      # Handle both bytes and str ndarrays safely
      raw_item = raw_arr[0] if raw_arr.ndim > 0 else raw_arr.item()
      raw_markdown = raw_item.decode('utf-8') if isinstance(raw_item, bytes) else str(raw_item)

      lines = raw_markdown.strip().split('\n')
      # Skip markdown headers (|param|value| and |-|-|)
      for line in lines[2:]:
        parts = [p.strip() for p in line.split('|')]
        if len(parts) >= 3 and parts[1] == "seed":
          try:
            return int(parts[2])
          except ValueError:
            pass

  # Fallback: extract seed from directory path pattern
  if fpath:
    seed_match = re.search(r'seed[_\-](\d+)', fpath, re.IGNORECASE)
    if seed_match:
      return int(seed_match.group(1))

  return None


def extract_diagnostics(
  file_paths,
  alg="egac",
  metrics: list = None,
  bin_size: int = 5000,
  max_steps: int = 1_000_000
) -> pd.DataFrame:
  """
  Extracts and downsamples scalar metrics from a set of TensorBoard .tfevents files.
  """
  seed_records = []

  for fpath in file_paths:
    if not os.path.exists(fpath):
      continue

    ea = EventAccumulator(fpath, size_guidance=SIZE_GUIDANCE)
    ea.Reload()

    seed = extract_seed(ea, fpath=fpath)
    available_scalars = set(ea.Tags().get('scalars', []))

    if metrics is None:
      target_tags = [t for t in available_scalars if t.startswith(('diagnostics/', 'losses/'))]
    else:
      target_tags = [t for t in metrics if t in available_scalars]

    # Critical: continue instead of return pd.DataFrame()
    if not target_tags:
      continue

    binned_records = []

    for tag in target_tags:
      events = ea.Scalars(tag)
      if not events:
        continue

      steps = np.array([e.step for e in events], dtype=np.int64)
      values = np.array([e.value for e in events], dtype=np.float64)

      # Truncate to evaluation boundary
      mask = (steps > 0) & (steps <= max_steps)
      if not np.any(mask):
        continue

      steps = steps[mask]
      values = values[mask]

      # Right-closed uniform binning: (steps - 1) // bin_size + 1
      step_bins = ((steps - 1) // bin_size + 1) * bin_size
      step_bins = np.clip(step_bins, bin_size, max_steps)

      metric_df = pd.DataFrame({'step_bin': step_bins, 'value': values})
      binned = metric_df.groupby('step_bin', as_index=False)['value'].mean()
      binned['metric'] = tag
      binned_records.append(binned)

    if not binned_records:
      continue

    seed_df = pd.concat(binned_records, ignore_index=True)
    seed_df['seed'] = seed if seed is not None else -1
    seed_records.append(seed_df)

  if not seed_records:
    return pd.DataFrame(columns=['alg', 'seed', 'metric', 'step_bin', 'value'])

  output_df = pd.concat(seed_records, ignore_index=True)
  output_df['alg'] = alg

  cols_order = [c for c in ['alg', 'seed', 'metric', 'step_bin', 'value'] if c in output_df.columns]
  return output_df[cols_order]
