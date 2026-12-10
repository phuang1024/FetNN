import argparse

import matplotlib.pyplot as plt
import torch

from data_load import FetDataset, X_DIM
from model_dnn import FetDNNModel


@torch.no_grad()
def plot_accuracy(x_col, y_col):
    """Plot accuracy of model on all dataset points,
    and display on 2D space of chosen features.
    """
    # Get MSE per sample.
    pred = model(dataset.normed_data[:, :X_DIM])
    y = dataset.normed_data[:, X_DIM:]
    # (B,)
    error = torch.pow(pred - y, 2).mean(dim=1)

    # Print ones that fail significantly.
    for i in range(len(error)):
        if error[i] > 10:
            print("Significant fail index", i)
            print("  MSE:", error[i])
            print("  Raw X:", dataset.raw_data[i, :X_DIM])
            print("  Raw Y:", dataset.raw_data[i, X_DIM:])
            print("  Normed X:", dataset.normed_data[i, :X_DIM])
            print("  Normed Y:", dataset.normed_data[i, X_DIM:])
            print("  Pred Y:", pred[i])

    # Plot error by sample on BV-Rsp.
    plt.figure()
    plt.scatter(dataset.raw_data[:, x_col], dataset.raw_data[:, y_col], c=error)
    plt.xlabel(dataset.labels[x_col])
    plt.ylabel(dataset.labels[y_col])

    plt.colorbar()
    plt.clim(0, 0.5)

    plt.xlabel("BV")
    plt.ylabel("Rsp")
    plt.title("Model prediction MSE per sample.")
    plt.tight_layout()
    plt.show()

    # Plot loss distribution per sample.
    plt.figure()
    plt.hist(error, bins=100, log=True)

    plt.xlabel("Loss")
    plt.ylabel("Freq")
    plt.title("MSE loss distribution.")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/new_data_5_filtered.csv")
    parser.add_argument("--model", default="runs/adam5_splitSeed/model_latest.pt")
    args = parser.parse_args()

    dataset = FetDataset(args.data, "cpu")

    model = FetDNNModel()
    model.load_state_dict(torch.load(args.model))
    model.eval()

    plot_accuracy(-3, -4)
