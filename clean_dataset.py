"""Stage 1 (database generation): clean the simulated events.

Read each simulated event (CSV exported from EMTP-ATP) in DATASET_DIR, keep the
relay currents and the time, downsample by 8, remove the first 2 cycles, and
write the clean event next to the original file (``clean_file`` from the
``utils-tesis`` package).

Usage:
    python clean_dataset.py --dataset-dir D:/PaperLSTM/database/DB1_nueva_full/DB1
"""

import argparse

from utils_tesis.dataset_creator import clean_file
from utils.relay_list import signals
from tqdm import tqdm
import concurrent.futures
import os

signals.append("time")


def repeated_clean(file):
    clean_file(
        file,
        downsampling=8,
        # keep_types=["time", "I"],
        keep_columns=signals,
        rmv_cycles_start=2,
        # rmv_cycles_end=2,
        frequency=60,
    )


def safe_repeated_clean(file_path):
    try:
        repeated_clean(file_path)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")


# Requires tqdm, pyarrow and the latest version of utils-tesis.
if __name__ == "__main__":
    cores = os.cpu_count() - 1

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset-dir",
        default=os.environ.get(
            "MSC_TESIS_RAW_DATASET_DIR", "D:/PaperLSTM/database/DB1_nueva_full/DB1"
        ),
        help="Folder with the simulated events (default: $MSC_TESIS_RAW_DATASET_DIR).",
    )
    dataset_dir = parser.parse_args().dataset_dir
    file_set = set()
    for dir_, _, files in os.walk(dataset_dir):
        for file_name in files:
            rel_dir = os.path.relpath(dir_, dataset_dir)
            rel_file = os.path.join(rel_dir, file_name)
            file_set.add(f"{dataset_dir}/{rel_file}")
    csv_list = list(file_set)

    with concurrent.futures.ProcessPoolExecutor(max_workers=cores) as executor:
        # Use tqdm to wrap the map for the progress bar
        list(
            tqdm(
                executor.map(safe_repeated_clean, csv_list),
                total=len(csv_list),
                desc="Processing Files",
            )
        )
