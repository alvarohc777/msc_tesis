"""Stage 1 (database generation), demo: simulate a new dataset for the 10 relays with SEM.

The dataset of the article is not available. This script makes a new dataset
with SEM (https://github.com/alvarohc777/SEM) and EMTP-ATP, with the same design:

- Model: ``IEEE34_top_1_relays.atp`` from SEM (the modified IEEE 34-node feeder
  of the article, with the relays at the positions of article Figure 5).
- Fault events (folders ``F_T_l``, ``F_T_m``, ``F_T_h``): 11 fault types at the 38
  three-phase buses, with fault resistances from 0 to 50 ohm in steps of 10 ohm.
  Each load level gets 2 of the 6 resistances. The fault starts after 1 cycle.
- No-fault events (folders ``L_T_l``, ``L_T_m``, ``L_T_h``): load changes of up to
  5 %, the same number as the fault events.
- Load levels: low (30-60 %), medium (60-90 %) and high (90-120 %).

For each event, the script cleans the CSV file of SEM with ``clean_file``, as
``01_clean_dataset.py`` does (downsample by 8 and remove the first 2 cycles). It
keeps only the time and the currents of the 10 relays of the article (R1 to R6
and R10 to R13 in this repository), and gives the currents the names in
``utils/relay_list.py`` (the model of SEM has other node names). Thus the
notebook and the scripts find them. The result is one .parquet file for each
event in ``OUTPUT_DIR/<folder>/``, with 126 samples.

With ``--sample N``, the script keeps only N random events (half fault, half
no-fault). The folder ``datasets/demo`` of this repository is the result of:

    python automation/00_generate_demo_dataset.py --sem-dir ../SEM --output-dir datasets/demo --sample 500

Requirements:
- A clone of SEM with ATP_SOLVER support (SEM pull request 9) and the model
  ``IEEE34_top_1_relays.atp`` (SEM pull request 10). This script ran with the
  code of SEM commit 1787007 and the model file of SEM commit c7f61e2.
- ATP (``tpbig.exe``) and the ``STARTUP`` file in the same folder. Set ATP_SOLVER
  to the path of ``tpbig.exe``. On Linux, SEM runs ATP with Wine.
- The packages of SEM (``batch_files/requirements.txt``) and of this repository.

Usage (from any folder):
    python automation/00_generate_demo_dataset.py --sem-dir ../SEM --output-dir <folder>
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Base model in "SEM/Sistemas de prueba": the latest feeder model of SEM with the
# relays of the article (IEEE34_top_1.atp + relays R1 to R13).
BASE_FILE = "IEEE34_top_1_relays.atp"

# The 10 relays of the article (repository numbers: article R7 to R10 are R10 to
# R13) and the bus node of each relay probe in the SEM model.
RELAY_BUS_NODES = {
    1: "X0023", 2: "X0001", 3: "X0001", 4: "X0022", 5: "X0022",
    6: "X0002", 10: "X0004", 11: "X0004", 12: "X0858", 13: "X0858",
}
MODEL_CURRENTS = [
    f"I: {bus}{phase}-R{relay}{phase}"
    for relay, bus in RELAY_BUS_NODES.items()
    for phase in "ABC"
]

# The 38 three-phase buses of the feeder (the same buses as the article dataset).
BUSES = [
    108, 112, 116, 124, 134, 136, 154, 158, 208, 216, 224, 234, 236,
    254, 258, 312, 324, 334, 336, 354, 358, 802, 806, 814, 828, 830,
    832, 840, 842, 844, 846, 848, 850, 852, 860, 862, 866, 867,
]

# Load level: folder suffix, load range (%) and the 2 fault resistances (ohm).
# SEM writes the resistance in a field of 6 columns, so 0 ohm is 0.001 ohm.
LOAD_LEVELS = {
    "l": {"loads": (30, 60), "resistances": (0.001, 30.001)},
    "m": {"loads": (60, 90), "resistances": (10.001, 40.001)},
    "h": {"loads": (90, 120), "resistances": (20.001, 50.001)},
}
FAULT_TYPES = 11
SIMULATION_TIME = 0.0666667  # 4 cycles at 60 Hz
FAULT_START = 0.0166665  # 1 cycle at 60 Hz


def run_sem_batch(batch: dict) -> None:
    """Run SEM one time (in a child process, from the SEM folder).

    SEM and this repository both have a package named ``utils``. Thus SEM runs
    in its own process, and this function does not import this repository.
    """
    os.chdir(batch["sem_dir"])
    sys.path.insert(0, batch["sem_dir"])

    import numpy as np

    from utils import CONFIG, atp_exec, inputs

    base_inputs = inputs.inputs

    def batch_inputs() -> dict:
        params = base_inputs()
        path = Path.cwd() / CONFIG.BASE_FILES_DIR / BASE_FILE
        CONFIG.BASE_FILE_NAME = BASE_FILE
        CONFIG.BASE_FILE_PATH = path
        params.update(
            base_file_name=BASE_FILE,
            base_file_path=path,
            event=batch["event"],
            simulation_time=SIMULATION_TIME,
            ti=FAULT_START,
            tf=1,
            buses=BUSES,
            faults_checkbox={f"fault{i:02}": True for i in range(1, FAULT_TYPES + 1)},
            microgrid_state=True,
            min_load=batch["loads"][0],
            max_load=batch["loads"][1],
            max_load_step=5,
            events_amount=batch["events"],
        )
        if batch["event"] == "fault":
            low, high = batch["resistances"]
            params.update(Ri=low, Rf=high, R_step=round(high - low, 3))
        return params

    base_execution = atp_exec.atp_files_execution

    def batch_execution(solver=None):
        return base_execution(solver, workers=batch["workers"])

    inputs.inputs = batch_inputs
    atp_exec.atp_files_execution = batch_execution
    # SEM uses numpy for the loads and the random module for the source phase angle.
    np.random.seed(batch["seed"])
    random.seed(batch["seed"])

    import main

    main.main()


def simulate(sem_dir: Path, batch: dict) -> Path:
    """Run one SEM batch and return the folder with its CSV files."""
    batch = dict(batch, sem_dir=str(sem_dir))
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--sem-batch", json.dumps(batch)],
        check=True,
    )
    return sem_dir / "3. Archivos CSV"


def clean_batch(csv_dir: Path, folder: str, output_dir: Path, workers: int) -> int:
    """Clean the CSV files of one batch and write them to output_dir/folder."""
    import concurrent.futures

    import pandas as pd
    from tqdm import tqdm
    from utils_tesis.dataset_creator import clean_file

    # Repository root (the parent of automation/). It lets the script import utils/.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils.relay_list import signals

    # Names of the same currents in utils/relay_list.py (3 phases for each relay).
    article_names = [
        signals[(relay - 1) * 3 + index]
        for relay in RELAY_BUS_NODES
        for index in range(3)
    ]

    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = Path(tmp) / "raw" / folder
        raw_dir.parent.mkdir()
        shutil.move(str(csv_dir), str(raw_dir))
        csv_files = sorted(str(path) for path in raw_dir.glob("*.csv"))
        clean = Path(tmp) / "raw_clean" / folder
        keep = [*MODEL_CURRENTS, "time"]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            jobs = [
                executor.submit(
                    clean_file, path, downsampling=8, keep_columns=keep,
                    rmv_cycles_start=2, frequency=60,
                )
                for path in csv_files
            ]
            for job in tqdm(jobs, desc=f"Clean {folder}"):
                job.result()

        target = output_dir / folder
        target.mkdir(parents=True, exist_ok=True)
        for path in sorted(clean.glob("*.parquet")):
            df = pd.read_parquet(path)
            df = df.rename(columns=dict(zip(MODEL_CURRENTS, article_names)))
            df[[*article_names, "time"]].to_parquet(target / path.name)
        return len(csv_files)


def sample_events(output_dir: Path, sample: int, seed: int) -> None:
    """Keep `sample` random events: half fault (F_T_*), half no-fault (L_T_*)."""
    rng = random.Random(seed)
    for prefix in ("F_T_", "L_T_"):
        files = sorted(output_dir.glob(f"{prefix}*/*.parquet"))
        keep = set(rng.sample(files, min(sample // 2, len(files))))
        for path in files:
            if path not in keep:
                path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sem-batch", help=argparse.SUPPRESS)
    parser.add_argument("--sem-dir", type=Path, help="Folder of the SEM clone.")
    parser.add_argument("--output-dir", type=Path, help="Folder for the clean events.")
    parser.add_argument(
        "--sample", type=int, default=0,
        help="Keep only this number of random events (0: keep all).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed of the random values.")
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
        help="Events that run at the same time.",
    )
    args = parser.parse_args()

    if args.sem_batch:
        run_sem_batch(json.loads(args.sem_batch))
        return
    if not args.sem_dir or not args.output_dir:
        parser.error("--sem-dir and --output-dir are necessary.")
    if not os.environ.get("ATP_SOLVER") and os.name != "nt":
        parser.error("Set ATP_SOLVER to the path of tpbig.exe.")

    sem_dir = args.sem_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"{output_dir} is not empty.")

    fault_events = FAULT_TYPES * len(BUSES) * 2
    for number, (level, design) in enumerate(LOAD_LEVELS.items()):
        batches = {
            f"F_T_{level}": {"event": "fault", "resistances": design["resistances"]},
            f"L_T_{level}": {"event": "load_change", "events": fault_events},
        }
        for offset, (folder, batch) in enumerate(batches.items()):
            batch.setdefault("events", 0)
            batch.update(
                loads=design["loads"], seed=args.seed + 2 * number + offset,
                workers=args.workers,
            )
            print(f"\n{folder}: simulate with SEM")
            csv_dir = simulate(sem_dir, batch)
            count = clean_batch(csv_dir, folder, output_dir, args.workers)
            print(f"{folder}: {count} events")

    if args.sample:
        sample_events(output_dir, args.sample, args.seed)
    total = len(list(output_dir.glob("*/*.parquet")))
    print(f"\nDone: {total} events in {output_dir}")


if __name__ == "__main__":
    main()
