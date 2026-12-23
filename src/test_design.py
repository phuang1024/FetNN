"""Test inverse design via GD.
Plot results.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import FetDataset, read_csv, X_DIM
from inverse_gd import *
from model import FetDNNModel

BV_TARGET = 18
VTH_TARGET = 1.5


def test_design_weights(dataset, model, bv_floor, vth_target):
    """This test focuses on customizing loss fns and weights.
    Criteria: wall X, minimize Rsp, BV > x, Vth = x
    """
    # Test different Wall X weights.
    weights = (1e-2, 0)
    labels = ("With 2-sided X barrier", "No barrier")
    # weights = (1e-2,)
    # labels = ("Design trajectory",)

    results = []
    for weight in weights:
        designer = InverseGD(dataset, model)
        designer.add_criterion(wall_x(dataset), weight)
        # Minimize Rsp.
        designer.add_criterion(y_minimize(0), 1)
        # BV > x.
        designer.add_criterion(y_floor(1, bv_floor), 1e-2)
        # Vth = x.
        designer.add_criterion(y_target(3, vth_target), 1)

        results.append(designer.run_inverse_design(300))

    # Print recipe normalized btwn min/max.
    for i in range(len(results)):
        norm_x = results[i][0][-1]
        unnormed_x = dataset.unnormalize(norm_x.unsqueeze(0), range(X_DIM))

        norm_x = (norm_x - dataset.mins[:X_DIM]) / (dataset.maxes[:X_DIM] - dataset.mins[:X_DIM])
        norm_x = norm_x[:X_DIM]
        print(f"Label: {labels[i]}")
        print(f"    Min-max normed recipe: {norm_x}")
        print(f"    Unnormed: {unnormed_x}")

    plot_2d_trajs(dataset, results, labels)
    return results[0]


def test_inn_seed(dataset, model, bv_floor, vth_target, inn_recipes_path):
    """Same setup as above, but using INN starting point.
    """
    inn_recipes = read_csv(inn_recipes_path)[0]
    inn_recipes = dataset.normalize(inn_recipes)
    #inn_recipes = 2 * torch.randn_like(inn_recipes)[:4]

    results = []
    for seed in inn_recipes:
        designer = InverseGD(dataset, model)
        designer.add_criterion(wall_x(dataset), 2e-2)
        # Minimize Rsp.
        designer.add_criterion(y_minimize(0), 1)
        # BV > x.
        designer.add_criterion(y_floor(1, bv_floor), 1e-2)
        # Vth = x.
        designer.add_criterion(y_target(3, vth_target), 1)

        results.append(designer.run_inverse_design(
            steps=2000,
            start=seed,
        ))

    plot_2d_trajs(dataset, results, range(len(results)))
    return results[0]


def test_optim(dataset, model, bv_floor, vth_target):
    """Test Adam vs SGD
    """
    designer = InverseGD(dataset, model)
    designer.add_criterion(wall_x(dataset), 2e-2)
    designer.add_criterion(y_minimize(0), 1)
    designer.add_criterion(y_floor(1, bv_floor), 1e-2)
    designer.add_criterion(y_target(3, vth_target), 1)

    results = []
    results.append(designer.run_inverse_design(
        steps=2000,
    ))
    results.append(designer.run_inverse_design(
        steps=2000,
        lr=5e-2,
        optim_alg="sgd",
    ))

    plot_2d_trajs(dataset, results, ("Adam", "SGD"))
    return results[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/new_data_5_filtered.csv")
    parser.add_argument("--model", default="runs/data5_adam/model_latest.pt")
    args = parser.parse_args()

    dataset = FetDataset(args.data, "cpu")

    model = FetDNNModel()
    model.load_state_dict(torch.load(args.model))
    model.eval()

    # Extract target BV and Vth normalized values.
    bv_logit, vth_logit = dataset.normalize([[BV_TARGET, VTH_TARGET]], [-3, -1]).squeeze(0)
    print(f"BV={BV_TARGET}, logit={bv_logit}")
    print(f"Vth={VTH_TARGET}, logit={vth_logit}")

    # Design.
    #result = test_design_weights(dataset, model, bv_logit, vth_logit)
    #result = test_inn_seed(dataset, model, bv_logit, vth_logit, "inn_recipes/feasible2.csv")
    result = test_optim(dataset, model, bv_logit, vth_logit)

    # Save results.
    result = torch.cat((result[0][-1], result[1][-1]))
    result = dataset.unnormalize(result.unsqueeze(0), range(len(result)))
    print(result)
    write_recipes(result, "nodes.csv")


if __name__ == "__main__":
    plt.rc("axes", titlesize=16)
    plt.rc("axes", labelsize=14)
    plt.rc("legend", fontsize=15)

    main()
