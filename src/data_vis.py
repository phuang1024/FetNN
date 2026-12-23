"""Visualize dataset.
"""

import matplotlib.pyplot as plt
import numpy as np

from data_load import *


def plot_foreach_feature(dataset: FetDataset, y_label):
    """Create subplot for each feature and set axes titles.
    """
    for i in range(dataset.raw_data.shape[1]):
        plt.subplot(4, 4, i + 1)
        plt.xlabel(dataset.labels[i])
        plt.ylabel(y_label)
        yield i


def plot_feature_dists(dataset: FetDataset):
    """Plot hist of each feature.
    """
    plt.figure(figsize=(13, 13))
    for i in plot_foreach_feature(dataset, "Count"):
        plt.hist(dataset.raw_data[:, i], bins=100)
    plt.suptitle("Raw data dists")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(13, 13))
    for i in plot_foreach_feature(dataset, "Count"):
        plt.hist(dataset.raw_data[:, i], bins=100)
        print(f"{dataset.labels[i]}: log={DO_LOG[i]}, mean={dataset.means[i]:.3f}, std={dataset.stds[i]:.3f}")
    plt.suptitle("Normed data dists")
    plt.tight_layout()
    plt.show()


def plot_feature_sequential(dataset: FetDataset):
    """Plot value of each feature by index in dataset.
    To see if dataset isn't uniform or shuffled.
    """
    plt.figure(figsize=(20, 20))

    for i in range(dataset.raw_data.shape[1]):
        plt.subplot(5, 3, i + 1)
        plt.plot(dataset.raw_data[:, i])
        plt.title(dataset.labels[i])

    plt.tight_layout()
    plt.show()


def plot_2d(dataset, target_col):
    """Scatter plot target_col feature against all other features.
    """
    plt.figure(figsize=(14, 14))

    for i in range(dataset.raw_data.shape[1]):
        plt.subplot(5, 3, i + 1)
        plt.scatter(dataset.raw_data[:, i], dataset.raw_data[:, target_col])
        plt.xlabel(dataset.labels[i])
        plt.ylabel(dataset.labels[target_col])

    plt.tight_layout()
    plt.show()


def plot_extremity(dataset):
    """On BV-Rsp 2D space, color each point by how extreme the recipe X is."""
    indices = torch.tensor([2])
    xs = dataset.raw_data[:, indices]
    mins = dataset.mins[indices]
    maxes = dataset.maxes[indices]

    extremity = torch.minimum(torch.abs(xs - mins), torch.abs(xs - maxes))
    extremity = torch.mean(extremity, dim=1)
    #extremity = xs

    plt.scatter(dataset.raw_data[:, -3], dataset.raw_data[:, -4], c=extremity)

    plt.xlabel("BV")
    plt.ylabel("Rsp")
    plt.colorbar()

    plt.tight_layout()
    plt.show()


def plot_diff_wells(dataset):
    """Plot BV-Rsp of devices, categorized by number of well implants.
    """
    one_wells = []
    three_wells = []

    for i in range(dataset.raw_data.shape[0]):
        well2 = dataset.raw_data[i, 3] > 1.1e10
        well3 = dataset.raw_data[i, 4] > 1.1e10
        point = [dataset.raw_data[i, -3], dataset.raw_data[i, -4]]
        if well2 and well3:
            three_wells.append(point)
        elif not well2 and not well3:
            one_wells.append(point)

    one_wells = np.array(one_wells)
    three_wells = np.array(three_wells)
    plt.scatter(three_wells[:, 0], three_wells[:, 1], label="Three wells")
    plt.scatter(one_wells[:, 0], one_wells[:, 1], label="One well")

    plt.xlabel("BV")
    plt.ylabel("Rsp")

    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_train_val_split(dataset):
    def scatter(inds, label):
        plt.scatter(dataset.raw_data[inds, -3], dataset.raw_data[inds, -4], label=label)

    train_data, val_data = split_train_val(dataset)

    plt.figure()
    scatter(train_data.indices, label="Train")
    scatter(val_data.indices, label="Val")

    plt.legend()
    plt.title("Dataset train and val split, fixed seed.")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/new_data_5_filtered.csv")
    args = parser.parse_args()

    # Print dataset stats.
    dataset = FetDataset(args.data, "cpu")
    print("Dataset length:", len(dataset))
    x, y = dataset[0]
    print("  x:", x.shape, x.dtype, x)
    print("  y:", y.shape, y.dtype, y)

    #plot_feature_dists(dataset)
    #plot_feature_sequential(dataset)
    plot_2d(dataset, -4)
    #plot_extremity(dataset)
    #plot_diff_wells(dataset)
    #plot_train_val_split(dataset)
