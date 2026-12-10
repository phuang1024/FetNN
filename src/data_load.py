"""Load and process dataset from CSV.
"""

import csv

import torch
from torch.utils.data import Dataset, random_split

X_DIM = 11
Y_DIM = 4
"""Number of X, Y features in dataset."""

# For new_data_5_filtered.csv
DO_LOG = (
    False, False,
    True, True, True,
    False, False, False,
    True, False, False,

    False, False, True, False,
)
"""Whether to log each feature."""

DO_NORM = (
    True, True,
    True, True, True,
    True, True, True,
    True, True, False,

    True, True, True, True,
)
"""Whether to apply norm. Don't for high_k"""


class FetDataset(Dataset):
    """Load and process tabular data from CSV file.
    The first X_DIM cols are X; the rest are Y.

    Data is processed in a few steps:
    - raw_data is numbers loaded directly from csv.
    - normed_data is after optionally logging, and normalizing to zero mean unit var.
    - nn_data is after adding additional cols to pass to NN; e.g. one-hot for certain categorical vars.

    This class stores copies of the data in all three states,
    and provides functions to go from one to the next.
    """

    raw_data: torch.Tensor
    """(N, D) raw data."""
    normed_data: torch.Tensor
    """(N, D) data after normalization and log."""
    nn_data: torch.Tensor
    """(N, Dnn) data after adding additional one-hot columns."""

    labels: list[str]
    """Name of each column in dataset."""

    means: torch.Tensor
    stds: torch.Tensor
    """(D,) mean and std after logging (if applicable)."""

    mins: torch.Tensor
    maxes: torch.Tensor
    """(D,) per dim mins and maxes of normed_data"""

    def __init__(self, path, device):
        """Init from CSV file.
        """
        self.device = device

        self.read_raw_data(path)
        self.make_normed_data()

    def read_raw_data(self, path):
        """Read raw data from csv.
        Sets self.raw_data and self.labels
        """
        self.raw_data = []
        with open(path) as fp:
            reader = csv.reader(fp)
            for i, line in enumerate(reader):
                # First line is labels.
                if i == 0:
                    self.labels = line
                else:
                    self.raw_data.append(list(map(float, line)))

        self.raw_data = torch.tensor(self.raw_data, dtype=torch.float32)

    def make_normed_data(self):
        """Set self.normed_data given self.raw_data
        """
        self.normed_data = self.raw_data.clone()
        self.means = torch.zeros([self.raw_data.shape[1]], dtype=torch.float32)
        self.stds = torch.zeros([self.raw_data.shape[1]], dtype=torch.float32)
        for i in range(self.raw_data.shape[1]):
            if not DO_NORM[i]:
                continue

            # Log this feature.
            if DO_LOG[i]:
                self.normed_data[:, i] = torch.log1p(self.raw_data[:, i])

            # Z score normalization.
            mean = torch.mean(self.normed_data[:, i]).item()
            std = torch.std(self.normed_data[:, i]).item() + 1e-3
            self.normed_data[:, i] = (self.normed_data[:, i] - mean) / std

            self.means[i] = mean
            self.stds[i] = std

        # Get per-dim maxes and mins.
        self.mins, _ = torch.min(self.normed_data, dim=0)
        self.maxes, _ = torch.max(self.normed_data, dim=0)

    def raw_to_normed(self, data, cols=None):
        """
        data: (B, D)
        cols: Column indices that each entry of `data` dim 1 corresponds to.
            If None, is 0...D-1
        """
        if cols is None:
            cols = range(data.shape[1])

        data = data.clone()
        for i in range(data.shape[1]):
            if not DO_NORM[cols[i]]:
                continue

            if DO_LOG[cols[i]]:
                data[:, i] = torch.log1p(data[:, i])
            data[:, i] = (data[:, i] - self.means[cols[i]]) / self.stds[cols[i]]

        return data

    def normed_to_raw(self, data, cols=None):
        if cols is None:
            cols = range(data.shape[1])

        data = data.clone()
        for i in range(data.shape[1]):
            if not DO_NORM[cols[i]]:
                continue

            data[:, i] = data[:, i] * self.stds[cols[i]] + self.means[cols[i]]
            if DO_LOG[cols[i]]:
                data[:, i] = torch.expm1(data[:, i])

        return data

    def normed_to_nn(self, data):
        pass

    def nn_to_normed(self, data):
        pass

    def __len__(self):
        return self.normed_data.shape[0]

    def __getitem__(self, index):
        x = self.normed_data[index, :X_DIM]
        y = self.normed_data[index, X_DIM:]
        return x, y


def split_train_val(dataset):
    train_len = int(len(dataset) * 0.8)
    val_len = len(dataset) - train_len

    rand = torch.Generator().manual_seed(42)
    train_data, val_data = random_split(dataset, (train_len, val_len), generator=rand)
    return train_data, val_data
