"""Inverse design via first order optim (Adam)
and manually map constraints to barriers.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from data_load import *
from model_dnn import FetDNNModel


class InverseGD:
    """Inverse design implementation.

    Each criterion is a function (x, y, x_raw, y_raw) -> loss.
        x, y: Normalized recipe and electrical performance vectors, respectively.
        x_raw, y_raw: Unnormalized.
        loss: Will be minimized.

    Final loss is weighted sum of all criteria.
    """

    def __init__(self, dataset, model):
        self.dataset = dataset
        self.model = model

        self.criteria = []
        self.criteria_weights = []

    def add_criterion(self, criterion, weight):
        """
        weight: Either a number or a function (t,) -> weight.
            t is in [0, 1]. I.e. step / total_steps.
        """
        self.criteria.append(criterion)
        self.criteria_weights.append(weight)

    def total_loss(self, x, y, t):
        """Compute weighted sum of criteria.
        x, y: Normalized values.
        t: Progress from 0 to 1.
        """
        # Unnormalize x and y.
        values = torch.cat((x, y))
        raw_values = self.dataset.unnormalize(values.unsqueeze(0)).squeeze(0)
        raw_x = raw_values[:len(x)]
        raw_y = raw_values[len(x):]

        # Apply all criteria.
        loss = 0
        for criterion, weight in zip(self.criteria, self.criteria_weights):
            if callable(weight):
                weight = weight(t)
            loss += criterion(x, y, raw_x, raw_y) * weight
        return loss

    def run_inverse_design(self, steps, lr=1e-2, optim_alg="adam", start=None):
        """
        start: If None, is set to zero.
        """
        if start is None:
            x = torch.zeros([X_DIM], requires_grad=True)
        else:
            x = torch.tensor(start, requires_grad=True)

        if optim_alg == "adam":
            optim = torch.optim.Adam
        elif optim_alg == "sgd":
            optim = torch.optim.SGD
        else:
            raise ValueError(f"Unknown optimizer {optim_alg}")
        optim = optim([x], lr=lr)

        traj_x = torch.zeros([steps, X_DIM])
        traj_y = torch.zeros([steps, Y_DIM])
        losses = torch.zeros([steps])
        for i in range(steps):
            pred_y = self.model(x.unsqueeze(0)).squeeze(0)
            t = i / (steps - 1)
            loss = self.total_loss(x, pred_y, t)

            loss.backward()
            optim.step()
            optim.zero_grad()

            traj_x[i] = x
            traj_y[i] = pred_y
            losses[i] = loss

            if torch.isnan(loss):
                print(f"InverseGD: Loss is nan at iter {i}!")
                #return None

        return traj_x, traj_y, losses


def wall_x(dataset, skip_inds=None):
    """Create X barrier criterion based on dataset extrema.
    Two sided barrier per X dimension.
    Transitions from exp to -log once in bounds.
    skip_inds: Tuple of indices to skip.
    """
    if skip_inds is None:
        skip_inds = (10,)

    def func(x, y, raw_x, raw_y):
        loss = 0
        for i in range(len(x)):
            if i not in skip_inds:
                if x[i] <= dataset.mins[i] or x[i] >= dataset.maxes[i]:
                    loss += torch.exp(dataset.mins[i] - x[i]) * 10
                    loss += torch.exp(x[i] - dataset.maxes[i]) * 10
                    #print("wall_x: nan")
                else:
                    loss -= torch.log(x[i] - dataset.mins[i])
                    loss -= torch.log(dataset.maxes[i] - x[i])

        return loss

    return func


def y_minimize(ind):
    """Criterion to minimize one dimension of Y.
    """
    def func(x, y, raw_x, raw_y):
        return y[ind]
    return func

def y_maximize(ind):
    """Criterion to minimize one dimension of Y.
    """
    def func(x, y, raw_x, raw_y):
        return -y[ind]
    return func

def y_floor(ind, floor):
    """Criterion that Y[i] > floor.
    Transitions from exp to -log once in bounds.
    """
    def func(x, y, raw_x, raw_y):
        if y[ind] <= floor:
            return torch.exp(floor - y[ind]) * 10
            #print("y_floor: nan")
        else:
            return -torch.log(y[ind] - floor)

    return func

def y_target(ind, target):
    """Criterion that Y[i] = target via MSE loss.
    """
    def func(x, y, raw_x, raw_y):
        return torch.mean((y[ind] - target) ** 2)
    return func
