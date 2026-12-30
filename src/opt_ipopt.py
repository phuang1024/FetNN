"""Use Ipopt IPM optimizer.
"""

import argparse

import cyipopt
import numpy as np
import torch

from data_load import FetDataset, X_DIM
from model_dnn import FetDNNModel
#from opt_gd import *
from opt_vis import *
#from test_design import plot_2d_trajs, write_recipes


class FetProblem(cyipopt.Problem):
    """Design objective gradient,
    according to cyipopt format.
    """
    def __init__(self, dataset, x_constrs, y_constrs):
        """
        Constraints are list of (int, float, float):
            (feature_index, min, max)
        """
        # X constrs.
        x_mins = dataset.mins[:X_DIM].clone()
        x_maxes = dataset.maxes[:X_DIM].clone()
        # Constrain nwell dose to 5e12 instead of 1e10.
        nwell_mins = dataset.raw_to_normed([[5e12] * 3], (2, 3, 4))
        x_mins[2:5] = nwell_mins

        # Superpose with given x constrs.
        for ind, min_val, max_val in x_constrs:
            x_mins[ind] = max(x_mins[ind], min_val)
            x_maxes[ind] = max(x_maxes[ind], min_val)

            x_mins[ind] = min(x_mins[ind], max_val)
            x_maxes[ind] = min(x_maxes[ind], max_val)

        # Y constrs.
        y_mins = torch.full([4], -1e9)
        y_maxes = torch.full([4], 1e9)
        for ind, min_val, max_val in y_constrs:
            y_mins[ind] = max(y_mins[ind], min_val)
            y_maxes[ind] = max(y_maxes[ind], min_val)

            y_mins[ind] = min(y_mins[ind], max_val)
            y_maxes[ind] = min(y_maxes[ind], max_val)

        super().__init__(
            n=X_DIM,
            m=4,
            lb=x_mins,
            ub=x_maxes,
            cl=y_mins,
            cu=y_maxes,
        )

        self.add_option("mu_strategy", "monotone")
        self.add_option("mu_init", 0.01)

        self.add_option("max_iter", 30)

        # Result caching.
        self.last_x = 0
        self.results = None

        self.traj = []

    def cached_compute(self, x_array):
        def grad_wrt_y(x_array, index):
            """Returns gradient of Y feature `index` wrt x.
            """
            x = torch.tensor(x_array, dtype=torch.float32, requires_grad=True)
            y = model(x.unsqueeze(0)).squeeze(0)
            loss = y[index]
            loss.backward()
            return loss, x.grad

        # Check if already computed.
        if self.results is not None and np.allclose(x_array, self.last_x):
            return self.results
        self.last_x = x_array.copy()

        # User given Y constrs.
        y_losses = []
        y_grads = []
        for ind in range(4):
            loss, grad = grad_wrt_y(x_array, ind)
            y_losses.append(loss.detach())
            y_grads.append(grad.detach())

        self.results = {
            # Loss is Rsp, which is y[0].
            "loss": y_losses[0],
            "loss_grad": y_grads[0],
            "constrs": np.array(y_losses),
            "constrs_grad": np.array(y_grads).flatten(),
        }
        return self.results

    def objective(self, x):
        return self.cached_compute(x)["loss"]

    def gradient(self, x):
        return self.cached_compute(x)["loss_grad"]

    def constraints(self, x):
        return self.cached_compute(x)["constrs"]

    def jacobian(self, x):
        return self.cached_compute(x)["constrs_grad"]

    def intermediate(self, *args, **kwargs):
        """Add current X to trajectory.
        """
        curr = self.get_current_iterate()
        self.traj.append(curr["x"])
        return True


def run_nlp(nlp):
    """Call run and post process results.
    """
    x0 = np.zeros([X_DIM], dtype=np.float32)
    x, info = nlp.solve(x0)

    with torch.no_grad():
        traj_x = torch.tensor(nlp.traj, dtype=torch.float32)
        traj_y = model(traj_x)
        # TODO.
        losses = torch.zeros([len(traj_x)])

    # Result for plotting function.
    result = (traj_x, traj_y, losses)

    # Unnormalize to generate recipe.
    x_final = traj_x[-1]
    recipe = dataset.normed_to_raw(x_final.unsqueeze(0), range(X_DIM)).squeeze(0)

    return result, recipe


def test_ipopt():
    x_constrs = []
    y_constrs = [
        (1, bv_logit, 1e9),
        (3, vth_logit - 0.1, vth_logit + 0.1),
    ]

    # Standard problem.
    nlp = FetProblem(dataset, x_constrs, y_constrs)
    result1, recipe1 = run_nlp(nlp)

    # Constrain to 1 well device.
    x_constrs.append((3, -1e9, well2_null))
    x_constrs.append((4, -1e9, well3_null))
    nlp = FetProblem(dataset, x_constrs, y_constrs)
    result2, recipe2 = run_nlp(nlp)

    write_recipes([recipe1, recipe2], "nodes.csv")
    plot_2d_trajs(dataset, [result1, result2], ["Standard", "Single well device"], 1)


def test_gd():
    """Test Adam vs SGD
    """
    designer = InverseGD(dataset, model)
    designer.add_criterion(wall_x(dataset), 1e-3)
    designer.add_criterion(y_minimize(0), 1)
    designer.add_criterion(y_floor(1, bv_logit), 1e-3)
    designer.add_criterion(y_target(3, vth_logit), 1)

    results = []
    results.append(designer.run_inverse_design(
        steps=20,
        lr=2e-1,
    ))

    plot_2d_trajs(dataset, results, ["GD method"], 1)
    return results[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/new_data_5_filtered.csv")
    parser.add_argument("--model")
    args = parser.parse_args()

    dataset = FetDataset(args.data, "cpu")

    model = FetDNNModel()
    model.load_state_dict(torch.load(args.model))
    model.eval()

    BV_TARGET = 18
    VTH_TARGET = 1.5
    bv_logit, vth_logit = dataset.raw_to_normed([[BV_TARGET, VTH_TARGET]], [-3, -1]).squeeze(0)

    # Doping value when a well is not used.
    WELL_NULL = 1e10
    well2_null, well3_null = dataset.raw_to_normed([[WELL_NULL, WELL_NULL]], [3, 4]).squeeze(0)

    for name in ("bv_logit", "vth_logit", "well2_null", "well3_null"):
        print(f"Target logit: {name} = {eval(name)}")

    test_ipopt()
    #test_gd()
