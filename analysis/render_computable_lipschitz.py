# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import pandas as pd
from utils.latex_generator import save_computable_lipschitz_table
from pathlib import Path

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

REPO_ROOT = Path(__file__).resolve().parent.parent

def render_computable_lipschitz():
  print("\nRendering Phase 4 Computable Lipschitz Table...")

  base_out_dir = REPO_ROOT / "output/lipschitz_analysis"
  summary_csv_path = os.path.join(base_out_dir, "lipschitz_summary.csv")

  # Load summary CSV and flatten the two-level header
  summary_df = pd.read_csv(summary_csv_path, header=[0, 1])
  summary_df.columns = [
    c[0] if "Unnamed" in c[1] else f"{c[0]}_{c[1]}" for c in summary_df.columns
  ]

  save_computable_lipschitz_table(summary_df, base_out_dir)
  print("Rendering Phase 4 Computable Lipschitz Complete\n")


if __name__ == "__main__":
  render_computable_lipschitz()
