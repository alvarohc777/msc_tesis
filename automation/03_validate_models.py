"""Stage 3 (validation): run the 18 trained models on the validation events.

Load the list of validation events (``datasets/dataset_validation.pkl``, the same
events for all relays), predict each window with the model of each relay, and save
one row per window to ``parquet_data/automation/R{n}_df.parquet``.
Then run ``automation/04_confusion_matrices.py`` to get the confusion matrices.

Usage (from any folder):
    python automation/03_validate_models.py [--dataset-dir FOLDER]
"""

import argparse
import concurrent.futures
import os
import pickle
import sys
from itertools import repeat
from pathlib import Path

import torch
from tqdm import tqdm

# Repository root (the parent of automation/). It lets the script import utils/.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import utils.data_exploration as de  # noqa: E402
import utils.training_functions as tf  # noqa: E402
from utils.relay_list import signals  # noqa: E402

MODELS_DIR = ROOT / "models" / "automation"
RESULTS_DIR = ROOT / "parquet_data" / "automation"

# LSTM parameters
hidden_dim = 20
n_signals = 3
N = 64

# Classification type (binary)
tagset_size = 1

device = "cuda" if torch.cuda.is_available() else "cpu"

model = tf.FaultDetector(n_signals, hidden_dim, tagset_size).to(device)
with open(ROOT / "datasets" / "dataset_validation.pkl", "rb") as f:
    dataset_params = pickle.load(f)


def relay_validation(
    i: int,
    dataset_dir=None,
    dataset_params=dataset_params,
    model=model,
    signals=signals,
):
    print(f"Running relay R{i+1}")
    relay_number = i + 1
    if dataset_dir:
        dataset_params = dict(dataset_params, dataset_dir=dataset_dir)
    model.load_state_dict(torch.load(str(MODELS_DIR / f"R{relay_number}_currents.pth")))
    signal_names = signals[(relay_number - 1) * 3 : (relay_number - 1) * 3 + 3]
    dataset_validation = tf.ExistingDataset(dataset_params, signal_names)
    dataset_df, _ = de.dataframe_creation(dataset_validation, model)
    dataset_df.to_parquet(RESULTS_DIR / f"R{relay_number}_df.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Folder with the clean events. Default: the folder saved in the .pkl file.",
    )
    args = parser.parse_args()

    cores = os.cpu_count() - 1
    with concurrent.futures.ProcessPoolExecutor(max_workers=cores) as executor:
        list(
            tqdm(
                executor.map(relay_validation, range(18), repeat(args.dataset_dir)),
                total=18,
                desc="Processing Files",
            )
        )
