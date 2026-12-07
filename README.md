# LSTM fault detector for smart city distribution networks

This repository has the code, trained models and results of the article:

> A. Herrada, C. Orozco-Henao, J. D. Pulgarín Rivera, J. Mora-Flórez and J. Marín-Quintero,
> "Fault Detection System for Smart City Distribution Networks: A Long Short-Term Memory-Based Approach",
> *Energies*, vol. 18, no. 13, 3453, 2025. [doi:10.3390/en18133453](https://doi.org/10.3390/en18133453)

The detector uses only the local instantaneous phase currents of one relay (IED). It needs no voltages, no synchronization and no communication.
One LSTM model for each relay reads windows of one cycle (64 samples at 3840 Hz) and gives the probability of a fault.
The test system is a modified IEEE 34-node feeder (24.9 kV) with a microgrid and 5 DERs, simulated in EMTP-ATP.

## Contents

- [Results](#results)
- [How the code follows the article](#how-the-code-follows-the-article)
- [Repository structure](#repository-structure)
- [Install](#install)
- [Reproduce the results](#reproduce-the-results)
- [Dataset](#dataset)
- [Demo dataset](#demo-dataset)
- [Model](#model)
- [Parameters](#parameters)
- [Known limitations](#known-limitations)
- [Versions](#versions)
- [Related repositories](#related-repositories)
- [Cite](#cite)
- [Acknowledgements](#acknowledgements)

## Results

The article reports 10 relays. The code trains and validates 18 relays (R1 to R18). The article uses 10 of them, with new numbers.
Figure 5 of the article shows where the 10 relays (IEDs) are in the modified IEEE 34-node feeder. The figure uses the article numbers.

<p align="center">
  <img src="images/article/fig05_ieee34_network.png" alt="Modified IEEE 34-node test feeder with the 10 relays of the article, the microgrid and the DERs" width="700">
  <br><em>Article, Figure 5: modified IEEE 34-node test feeder with smart network capabilities.</em>
</p>

The validation uses 3000 simulated events (1452 fault events and 1548 no-fault events). The evaluation is at the event level.

| Relay in the article | Relay in this repository | TP | FN | FP | TN | Accuracy | Dependability (TPR) | Safety (TNR) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 | R1 | 1452 | 0 | 0 | 1548 | 100.0 % | 100.0 % | 100.0 % |
| R2 | R2 | 1442 | 10 | 0 | 1548 | 99.7 % | 99.3 % | 100.0 % |
| R3 | R3 | 1445 | 7 | 0 | 1548 | 99.8 % | 99.5 % | 100.0 % |
| R4 | R4 | 1444 | 8 | 0 | 1548 | 99.7 % | 99.4 % | 100.0 % |
| R5 | R5 | 1448 | 4 | 0 | 1548 | 99.9 % | 99.7 % | 100.0 % |
| R6 | R6 | 1447 | 5 | 0 | 1548 | 99.8 % | 99.7 % | 100.0 % |
| R7 | R10 | 1419 | 33 | 0 | 1548 | 98.9 % | 97.7 % | 100.0 % |
| R8 | R11 | 1425 | 27 | 0 | 1548 | 99.1 % | 98.1 % | 100.0 % |
| R9 | R12 | 1400 | 52 | 0 | 1548 | 98.3 % | 96.4 % | 100.0 % |
| R10 | R13 | 1394 | 58 | 0 | 1548 | 98.1 % | 96.0 % | 100.0 % |

The values come from `parquet_data/automation/R{n}_df.parquet` and `utils.data_exploration.test_result`. They are equal to Tables 6 to 10 of the article.

Relays R7, R8, R9 and R14 to R18 of this repository are not in the article. Their models are in `models/automation/`, but their results are not good:

- R7, R8 and R9 give a false trip in all 1548 no-fault events (safety 0 %).
- R15 to R18 have a dependability of 27 % to 59 %.

### Figures of the results

The article shows the indicators (accuracy, dependability and safety) and the detection speed of each relay in Figures 6 to 15. The relay labels are the article numbers. Use the table above to find the relay in this repository.

`utils.data_exploration.trip_percentage` calculates the detection speed curves (detection probability against time).

<details>
<summary>Performance indicators, relays R1 to R10 (article, Figures 6 to 10)</summary>

![Performance indicators for relays R1 and R2](images/article/fig06_indicators_r1_r2.png)
![Performance indicators for relays R3 and R4](images/article/fig07_indicators_r3_r4.png)
![Performance indicators for relays R5 and R6](images/article/fig08_indicators_r5_r6.png)
![Performance indicators for relays R7 and R8](images/article/fig09_indicators_r7_r8.png)
![Performance indicators for relays R9 and R10](images/article/fig10_indicators_r9_r10.png)

</details>

<details>
<summary>Detection probability against detection time, relays R1 to R10 (article, Figures 11 to 15)</summary>

![Detection probability vs. detection speed for relays R1 and R2](images/article/fig11_detection_speed_r1_r2.png)
![Detection probability vs. detection speed for relays R3 and R4](images/article/fig12_detection_speed_r3_r4.png)
![Detection probability vs. detection speed for relays R5 and R6](images/article/fig13_detection_speed_r5_r6.png)
![Detection probability vs. detection speed for relays R7 and R8](images/article/fig14_detection_speed_r7_r8.png)
![Detection probability vs. detection speed for relays R9 and R10](images/article/fig15_detection_speed_r9_r10.png)

</details>

## How the code follows the article

The article has three stages: database generation, LSTM model training and validation.

<p align="center">
  <img src="images/article/fig03_methodology.png" alt="The three stages of the LSTM-based fault detector methodology" width="650">
  <br><em>Article, Figure 3: LSTM-based fault detector methodology.</em>
</p>

The scripts do each stage for all 18 relays:

```mermaid
---
title: Four scripts in automation/ take the simulated events to one confusion matrix for each relay
---
flowchart LR
    A["EMTP-ATP events<br/>CSV"] -->|01_clean_dataset.py| B["Clean events<br/>one .parquet each"]
    B -->|02_train_models.py| C["18 models<br/>models/automation/*.pth"]
    B -->|"events in dataset_validation.pkl"| D
    C -->|03_validate_models.py| D["Prediction per window<br/>R{n}_df.parquet"]
    D -->|04_confusion_matrices.py| E["Confusion matrix per event<br/>CM/R{n}_CM_df.parquet"]
```

| Article stage | What it does | Code |
| --- | --- | --- |
| 1. Database generation | Simulate events, keep the relay currents, cut windows, add labels | EMTP-ATP + [`utils-tesis`](https://github.com/alvarohc777/Tesis), `automation/01_clean_dataset.py`, `utils/training_functions.py` (`Form1Dataset`) |
| 2. LSTM model training | LSTM + linear layer + sigmoid, BCE loss, Adam, 1 epoch | `automation/02_train_models.py`, `utils/training_functions.py` (`FaultDetector`, `train`) |
| 3. Validation | Confusion matrix per event, accuracy, dependability, safety, detection time | `automation/03_validate_models.py`, `automation/04_confusion_matrices.py`, `utils/data_exploration.py` |

To learn the process step by step for one relay, open `01_training_walkthrough.ipynb`. It runs with the demo dataset (see [Demo dataset](#demo-dataset)).

## Repository structure

```text
msc_tesis/
├── 01_training_walkthrough.ipynb      # Full process for one relay (R1), with explanations
├── automation/                        # The pipeline of the article, in order
│   ├── 00_generate_demo_dataset.py    # Stage 1 (demo): simulate new events with SEM
│   ├── 01_clean_dataset.py            # Stage 1: clean the simulated events
│   ├── 02_train_models.py             # Stage 2: train the 18 models
│   ├── 03_validate_models.py          # Stage 3: predict each validation window
│   └── 04_confusion_matrices.py       # Stage 3: confusion matrix for each relay
├── utils/                             # Code shared by the scripts and the notebook
│   ├── training_functions.py          # FaultDetector, Form1Dataset, ExistingDataset, train()
│   ├── data_exploration.py            # Predictions, confusion matrices, metrics, trip_percentage()
│   └── relay_list.py                  # Names of the 3 phase currents of each relay
├── datasets/dataset_validation.pkl    # List of the 3000 validation events (same for all relays)
├── datasets/demo/                     # Demo dataset: 500 new events, 10 relays of the article
├── models/automation/R{n}_currents.pth             # Trained weights, relays R1 to R18
├── parquet_data/automation/R{n}_df.parquet         # Prediction for each validation window
├── parquet_data/automation/CM/                     # Confusion matrices per relay
├── images/article/                    # Figures 1 to 15 of the article (CC BY 4.0)
├── batch_scripts/                     # Windows scripts to make the virtual environment
├── requirements.txt                   # Direct dependencies
└── requirements-lock.txt              # Full environment used for the article
```

## Install

Use Python 3.9. The article used PyTorch 1.13.1, which supports Python 3.9.

On Windows, run `batch_scripts\env_install_3.9.bat`. It creates the virtual environment `env\` in the repository root.

On Linux or WSL:

1. Create the virtual environment: `python3.9 -m venv .venv`
2. Activate it: `source .venv/bin/activate`
3. Install the dependencies: `python -m pip install -r requirements.txt`

`requirements.txt` has only the direct dependencies. To get the exact environment of the article, install `requirements-lock.txt` instead. It also has packages that the code does not use (for example TensorFlow).

## Reproduce the results

The scripts find the repository root from their own location. You can run them from any folder. The examples below start in the repository root.

> The dataset of the article is not in this repository. See [Dataset](#dataset). To try the notebook, use the [demo dataset](#demo-dataset).

1. Clean the simulated events: `python automation/01_clean_dataset.py --dataset-dir <folder with the simulated events>`
2. Train the 18 models: `python automation/02_train_models.py --dataset-dir <folder with the clean events>`
3. Predict each validation window: `python automation/03_validate_models.py --dataset-dir <folder with the clean events>`
4. Make the confusion matrices: `python automation/04_confusion_matrices.py`
5. Get the event-level metrics of one relay (example for R1, from the repository root):

```python
import numpy as np
import pandas as pd
import utils.data_exploration as de

df = pd.read_parquet("parquet_data/automation/R1_df.parquet")
tp, fp, tn, fn = de.test_result(df)
de.print_metrics(de.conf_matrix_metrics(np.array([tp, fp, tn, fn, tp + fn])))
```

To get the detection probability against the detection time (article, Figures 11 to 15), use `de.trip_percentage(df)`.

Step 2 overwrites the weights in `models/automation/`. Step 3 overwrites the files in `parquet_data/automation/`. The training uses random windows, so a new run does not give exactly the same weights.

You can also set the folders with environment variables: `MSC_TESIS_RAW_DATASET_DIR` (step 1) and `MSC_TESIS_DATASET_DIR` (step 2 and the notebook).

## Dataset

The simulated events of the article are not in this repository. Each event is a simulation of the modified IEEE 34-node feeder in EMTP-ATP. Python controls ATP and exports the voltages and currents to CSV.

`automation/01_clean_dataset.py` keeps the time and the 54 relay currents (18 relays × 3 phases), downsamples to 3840 Hz and removes the first 2 cycles. It writes the clean events to the folder `<dataset folder>_clean`, with the same subfolders. The result is one `.parquet` file for each event, with 126 samples (63 windows of 64 samples).

The folder name gives the label:

| Folder | Label | Events in the validation set |
| --- | --- | ---: |
| `F_T_h`, `F_T_m`, `F_T_l` | 1 (fault) | 512, 462, 478 |
| `L_T_h`, `L_T_m`, `L_T_l` | 0 (no fault: load changes of up to ±5 %, article Table 5) | 548, 501, 499 |

The suffixes `_h`, `_m` and `_l` are the load levels high, mid and low (article, Table 2).
A fault file name has the fault number, the bus, the fault resistance and the load level, for example `Fault03_B842_RF40.00001_L055.96.parquet`.

## Demo dataset

`datasets/demo/` has 500 new simulated events (250 fault, 250 no-fault) with the currents of the 10 relays of the article. The notebook uses it by default, so you can run the notebook without the dataset of the article.
`automation/00_generate_demo_dataset.py` made it with [SEM](https://github.com/alvarohc777/SEM) (the Python tool that runs EMTP-ATP for each event) and the design of the article (Table 5).

```mermaid
---
title: SEM simulates new events and the demo dataset feeds the notebook
---
flowchart LR
    A["SEM + EMTP-ATP<br/>IEEE34_top_1_relays.atp"] -->|"CSV per event"| B["00_generate_demo_dataset.py<br/>clean, keep 10 relays"]
    B -->|"500 .parquet files"| C["datasets/demo/"]
    C -->|"default dataset"| D["01_training_walkthrough.ipynb"]
```

| Item | Value |
| --- | --- |
| Model | `IEEE34_top_1_relays.atp` from SEM: the modified IEEE 34-node feeder, with the relays at the positions of article Figure 5 |
| Fault events | 11 fault types at the 38 three-phase buses, fault resistance 0 to 50 Ω in steps of 10 Ω, fault starts after 1 cycle |
| No-fault events | Load changes of up to 5 %, at random times |
| Load levels | Low (30–60 %), mid (60–90 %), high (90–120 %). Each level has 2 of the 6 fault resistances. |
| Signals | The time and the 3 phase currents of the 10 relays of the article (R1 to R6 and R10 to R13 in this repository), 126 samples at 3840 Hz (the same cleaning as `01_clean_dataset.py`) |
| Full simulation | 5016 events (2508 fault, 2508 no-fault). The repository keeps a random sample of 500. |

Differences from the dataset of the article:

- The SEM model has other node names. The script gives the currents the names in `utils/relay_list.py` (`I: X0039A-R1A`, ...), so the code finds them.
- Relays R7 to R9 and R14 to R18 of this repository are not in the demo dataset.
- New random events. The results of the notebook are not the results of the article.
- The SEM model is from December 2023. Its DERs and load-change events can be different from the model of the article dataset. The check below shows the effect.

Check of the article models: the 10 models of the article (`models/automation/R{n}_currents.pth`) ran on the full simulation (5016 events) without new training. The evaluation is at the event level, as in the article.

| Relay in the article | Relay in this repository | Dependability (TPR) | Safety (TNR) | False trips at low / mid / high load |
| --- | --- | ---: | ---: | ---: |
| R1 | R1 | 100.0 % | 99.1 % | 0 / 5 / 17 |
| R2 | R2 | 99.6 % | 94.1 % | 48 / 31 / 68 |
| R3 | R3 | 99.8 % | 90.4 % | 107 / 61 / 72 |
| R4 | R4 | 100.0 % | 28.5 % | 834 / 624 / 335 |
| R5 | R5 | 99.8 % | 74.0 % | 317 / 146 / 190 |
| R6 | R6 | 99.8 % | 63.6 % | 587 / 150 / 175 |
| R7 | R10 | 96.4 % | 93.8 % | 0 / 3 / 153 |
| R8 | R11 | 95.5 % | 78.7 % | 0 / 28 / 505 |
| R9 | R12 | 94.4 % | 91.5 % | 0 / 12 / 200 |
| R10 | R13 | 94.3 % | 90.4 % | 0 / 25 / 216 |

Each load level has 836 no-fault events. The dependability (94.3 % to 100 %) is close to the article (96.0 % to 100 %). The safety is lower than in the article (100 % for all relays), mostly for R4, R5, R6 and R8. Thus, the new events are good to learn and test the code, but they do not reproduce the results of the article. To train a relay on the demo dataset, use the notebook.

To make the dataset again, you need ATP (`tpbig.exe`, with a license) and a clone of SEM with the variable `ATP_SOLVER` (SEM pull request 9) and the model `IEEE34_top_1_relays.atp` (SEM pull request 10). On Linux, SEM runs ATP with Wine (see the SEM README).

```bash
export ATP_SOLVER="$HOME/atp/tpbig.exe"   # folder with tpbig.exe and STARTUP
python automation/00_generate_demo_dataset.py --sem-dir ../SEM --output-dir datasets/demo --sample 500
```

The full simulation takes about 20 minutes on 4 cores. The output folder must be empty or new.

## Model

Each relay has its own model. The model reads one window of `N = 64` samples of the three phase currents. The LSTM cells process the samples in sequence. Only the output of the last cell goes to the linear layer and the sigmoid, which give the probability of a fault.

<p align="center">
  <img src="images/article/fig02_lstm_series.png" alt="One window of the relay current goes through N LSTM cells in series" width="650">
  <br><em>Article, Figure 2: architecture of multiple LSTMs connected in series for fault detection.</em>
</p>

The training uses the binary cross entropy loss and the Adam optimizer (article, Figure 4). The code is `FaultDetector` and `train()` in `utils/training_functions.py`.

<p align="center">
  <img src="images/article/fig04_training_flowchart.png" alt="Training loop: LSTM, linear layer, sigmoid, loss function and optimizer" width="320">
  <br><em>Article, Figure 4: training setup of the LSTM-based fault detector.</em>
</p>

## Parameters

| Parameter | Value | Where |
| --- | --- | --- |
| Sampling frequency | 3840 Hz (64 samples per 60 Hz cycle) | `automation/01_clean_dataset.py` (`downsampling=8`) |
| Window length `N` | 64 samples (one cycle) | `automation/02_train_models.py` |
| Input signals | 3 phase currents of the relay | `utils/relay_list.py` |
| LSTM hidden size | 20 | `hidden_dim` |
| Output | 1 (sigmoid, fault probability) | `tagset_size` |
| Loss | Binary cross entropy | `nn.BCELoss` |
| Optimizer | Adam, learning rate 0.01 | `torch.optim.Adam` |
| Learning rate decay | × 0.96 every 5 minibatches | `ExponentialLR`, `train()` |
| Minibatch size | 64 (train), 16 (test) | `train_batch_size`, `test_batch_size` |
| Training windows | 5000 random windows | `windows_train` |
| Test windows | 500 random windows | `windows_test` |
| Epochs | 1 | `epochs` |
| Decision threshold | 0.5 (rounded probability) | `utils/data_exploration.py` |

## Known limitations

These points are in the code that produced the article. The later versions do not change them, so that the results stay the same.

- `automation/02_train_models.py` creates the model and the optimizer one time, before the loop over the relays. Thus, the training of relay n starts from the weights of relay n − 1.
- The article says 80 % of the data for training and 20 % for testing. The code uses 5000 windows for training and 500 for testing.
- `datasets/dataset_validation.pkl` has Windows paths (`D:\...` and `F_T_l\...`). On Linux, the validation needs these paths changed.

## Versions

This repository uses semantic versioning (`vMAJOR.MINOR.PATCH`).

| Version | Content |
| --- | --- |
| `v1.0.0` | Code, models and results used for the article (January 2025) |
| `v1.1.0` | Documentation and clean-up. The models and results do not change. |
| `v1.2.0` | Figures of the article in the README and the walkthrough notebook |
| `v2.0.0` | Scripts moved to `automation/` with new names. Unused code, notebooks and images removed. Acknowledgements. The models and results do not change. |
| `v2.1.0` | Demo dataset with the 10 relays of the article, made with SEM, and the script that makes it. The notebook runs with it by default. |

The proof of concept notebooks and the first version of the training notebook are in `v1.2.0` and earlier.

## Related repositories

- [SEM](https://github.com/alvarohc777/SEM): the Python tool that runs EMTP-ATP for each event. It makes the demo dataset.
- [Tesis](https://github.com/alvarohc777/Tesis): the `utils-tesis` package (signal loading and `dataset_creator.clean_file`). Install it from PyPI: `pip install utils-tesis`.
- [ATPDraw_installers](https://github.com/alvarohc777/ATPDraw_installers): installers for ATPDraw, used for the EMTP-ATP simulations.

## Cite

If you use this code, cite the article. GitHub shows the citation in "Cite this repository" (from `CITATION.cff`).

```bibtex
@article{herrada2025lstm,
  author  = {Herrada, A. and Orozco-Henao, C. and Pulgar{\'\i}n Rivera, J. D. and Mora-Fl{\'o}rez, J. and Mar{\'\i}n-Quintero, J.},
  title   = {Fault Detection System for Smart City Distribution Networks: A Long Short-Term Memory-Based Approach},
  journal = {Energies},
  volume  = {18},
  number  = {13},
  pages   = {3453},
  year    = {2025},
  doi     = {10.3390/en18133453}
}
```

## Acknowledgements

This repository is part of the MSc thesis in Electrical Engineering of Álvaro Herrada at Universidad del Norte, Barranquilla, Colombia.
Thanks to the thesis advisors, in the order of their work on the thesis:

- **César Orozco-Henao**, the first thesis advisor.
- **Juan Diego Pulgarín Rivera**, the thesis advisor after César Orozco-Henao left the university.
- **Mauricio Restrepo**, the last thesis advisor, after both left the university.

## License

The code is MIT. See `LICENSE`.

The figures in `images/article/` come from the article above. The article is open access under the [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license, © 2025 the authors, licensee MDPI. The figures are cropped from the PDF and unchanged, except `fig05_ieee34_network_r1.png`: it adds a red circle on relay R1 for the walkthrough notebook.
