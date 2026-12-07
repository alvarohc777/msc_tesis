"""Stage 2 (LSTM model training): train one fault detector for each of the 18 relays.

For each relay, take 5000 random windows for training and 500 for testing from
the clean dataset, train for one epoch, and save the weights to
``models/automation/R{n}_currents.pth``.

Note: the script creates the model and the optimizer one time, before the loop.
Thus, the training of relay n starts from the weights of relay n - 1.
This is the behavior that produced the results of the article.

Usage (from any folder):
    python automation/02_train_models.py --dataset-dir D:/PaperLSTM/database/DB1_nueva_full/DB1_clean
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

# Repository root (the parent of automation/). It lets the script import utils/.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import utils.training_functions as tf  # noqa: E402
from utils.relay_list import signals  # noqa: E402

MODELS_DIR = ROOT / "models" / "automation"

# LSTM parameters
hidden_dim = 20
n_signals = 3
N = 64

# _batch_size => m in figure 1.
train_batch_size = 64
dev_batch_size = 16
test_batch_size = 16

# Classification type (binary)
tagset_size = 1

device = "cuda" if torch.cuda.is_available() else "cpu"

model = tf.FaultDetector(n_signals, hidden_dim, tagset_size).to(device)
loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

# Learning rate decay
decayRate = 0.96
my_lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(
    optimizer=optimizer, gamma=decayRate
)


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "--dataset-dir",
    default=os.environ.get(
        "MSC_TESIS_DATASET_DIR", r"D:\PaperLSTM\database\DB1_nueva_full\DB1_clean"
    ),
    help="Folder with the clean events (default: $MSC_TESIS_DATASET_DIR).",
)
dataset_dir = parser.parse_args().dataset_dir

# Number of windows for training and testing
windows_train = 5000
windows_test = 500


for i in tqdm(range(18)):
    relay_number = i + 1
    signal_names = signals[(relay_number - 1) * 3 : (relay_number - 1) * 3 + 3]
    dataset = tf.Form1Dataset(
        dataset_dir,
        signal_names=signal_names,
    )
    windows_amount = len(dataset)
    train_percentage = round(windows_train / windows_amount, 4)
    test_percentage = round(windows_test / windows_amount, 4)
    train_dataset, test_dataset, _ = random_split(
        dataset,
        [train_percentage, test_percentage, 1 - train_percentage - test_percentage],
    )
    train_dataloader = DataLoader(
        train_dataset, batch_size=train_batch_size, shuffle=True
    )
    test_dataloader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=True)

    # Training
    epochs = 1
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}\n--------------------------------")
        train_loss = tf.train(
            train_dataloader,
            model,
            loss_fn,
            optimizer,
            my_lr_scheduler,
            return_loss=True,
        )
    try:
        mini_batch_list = [index for index, _ in enumerate(train_loss)]
        train_loss_ewm = pd.DataFrame(train_loss).ewm(com=0.95).mean()
        plt.plot(mini_batch_list, train_loss, mini_batch_list, train_loss_ewm)
    except NameError:
        print("Error! Run train loop")
    torch.save(model.state_dict(), str(MODELS_DIR / f"R{relay_number}_currents.pth"))
