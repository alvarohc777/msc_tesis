"""Stage 3 (validation): make one confusion matrix for each relay.

Read ``parquet_data/automation/R{n}_df.parquet`` (one row per window) and count
TP, FP, TN and FN for each event. Save the result to
``parquet_data/automation/CM/R{n}_CM_df.parquet`` and ``R{n}_CM.npy``.

Usage (from any folder):
    python automation/04_confusion_matrices.py
"""

import concurrent.futures
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# Repository root (the parent of automation/). It lets the script import utils/.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import utils.data_exploration as de  # noqa: E402

RESULTS_DIR = ROOT / "parquet_data" / "automation"


def process_df(relay_number):
    relay_number += 1
    df = pd.read_parquet(RESULTS_DIR / f"R{relay_number}_df.parquet")
    conf_matrix = de.df_to_CM(df)
    conf_matrix.to_parquet(RESULTS_DIR / "CM" / f"R{relay_number}_CM_df.parquet")
    np.save(
        RESULTS_DIR / "CM" / f"R{relay_number}_CM.npy",
        conf_matrix,
    )


if __name__ == "__main__":
    cores = os.cpu_count() - 1
    with concurrent.futures.ProcessPoolExecutor(max_workers=cores) as executor:
        list(
            tqdm(
                executor.map(process_df, range(18)),
                total=18,
                desc="Processing Files",
            )
        )
