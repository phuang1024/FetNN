"""DNN forward surrogate.
Run this file to train or test.
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import trange

from data_load import *
from model_dnn import FetDNNModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

INIT_LR = 3e-3
WEIGHT_DECAY = 1e-4

METRIC_NAMES = ("Rsp", "BV", "Rout", "vth")


@torch.no_grad()
def augment_data(x, y, noise=1e-3):
    # Random noise.
    x = x + torch.randn_like(x) * noise
    y = y + torch.randn_like(y) * noise
    return x, y


def train_epoch_adam(optim, batch_size):
    """Train with Adam optimizer.
    """
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    model.train()

    total_mse = 0
    for x, y in train_loader:
        x, y = augment_data(x, y)
        pred = model(x)

        loss = F.mse_loss(pred, y)
        total_mse += loss.item()

        loss.backward()
        optim.step()
        optim.zero_grad()

    total_mse /= len(train_loader)
    writer.add_scalar("train/mse", total_mse, global_step)
    writer.add_scalar("train/lr", optim.param_groups[0]["lr"], global_step)


def train_epoch_lbfgs(optim):
    """Train with L-BFGS optimizer.
    Uses a single batch (per standard practice).
    """
    def loss_callback():
        optim.zero_grad()
        pred = model(x)
        loss = F.huber_loss(pred, y)

        # Weight decay.
        l2_reg = sum(p.pow(2).sum() for p in model.parameters())
        loss += l2_reg * WEIGHT_DECAY

        loss.backward()
        return loss

    train_loader = DataLoader(train_data, batch_size=len(train_data))
    # No Dropout for LBFGS.
    model.eval()

    x, y = next(iter(train_loader))
    #x, y = augment_data(x, y)
    total_mse = optim.step(loss_callback)

    writer.add_scalar("train/mse", total_mse.item(), global_step)


@torch.no_grad()
def val_epoch():
    """Compute per-feature MSE and MRE on val set.
    """
    def mre_func(pred, y):
        return torch.mean(torch.abs(pred - y) / y)

    train_loader = DataLoader(val_data, batch_size=len(val_data))
    model.eval()

    x, y = next(iter(train_loader))
    pred = model(x)

    # Unnorm y and pred.
    y_unnorm = dataset.normed_to_raw(y, (-4, -3, -2, -1))
    pred_unnorm = dataset.normed_to_raw(pred, (-4, -3, -2, -1))

    # Per dim loss.
    for i in range(4):
        name = METRIC_NAMES[i]
        mse = F.mse_loss(pred[:, i], y[:, i])
        writer.add_scalar(f"val/mse_{name}", mse.item(), global_step)
        mre = mre_func(pred_unnorm[:, i], y_unnorm[:, i])
        writer.add_scalar(f"val/mre_{name}", mre, global_step)

    # Overall loss.
    loss = F.mse_loss(pred, y)
    total_mse = loss.item()

    total_mre = mre_func(pred_unnorm, y_unnorm)

    writer.add_scalar("val/mse", total_mse, global_step)
    writer.add_scalar("val/mre", total_mre, global_step)


def init_weights(model):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)


if __name__ == "__main__":
    # For CPU utilization.
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)

    parser = argparse.ArgumentParser()
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("--data", default="../data/new_data_5_filtered.csv")
    args = parser.parse_args()

    # Make datasets.
    dataset = FetDataset(args.data, DEVICE)
    train_data, val_data = split_train_val(dataset)

    # Make model.
    model = FetDNNModel().to(DEVICE)
    init_weights(model)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(model)
    print("Num params:", num_params)

    # Make optimizers.
    #lbfgs = torch.optim.LBFGS(model.parameters(), line_search_fn="strong_wolfe")
    adam = torch.optim.AdamW(model.parameters(), lr=INIT_LR, weight_decay=WEIGHT_DECAY)
    adam_sched = torch.optim.lr_scheduler.CosineAnnealingLR(adam, 2000, 3e-4)

    # Logging.
    writer = SummaryWriter(args.log_dir)
    global_step = 0

    def train_interval(epochs, batch_size, do_lr_decay, desc):
        global global_step
        for epoch in trange(epochs, desc=desc):
            train_epoch_adam(adam, batch_size)
            val_epoch()
            if do_lr_decay:
                adam_sched.step()
            global_step += 1

    train_interval(100, len(dataset), False, "Full batch")
    train_interval(1500, 64, True, "Standard Adam")
    train_interval(100, len(dataset), False, "Full batch")

    torch.save(model.state_dict(), args.log_dir / "model_latest.pt")
