"""Adaptive LHS sampling of TCAD.
Stores each run's state on disk, so can be resumed between multiple script invocations.
"""

import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run, DEVNULL

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats.qmc import LatinHypercube

ROOT = Path(__file__).absolute().parent
# Dir of template TCAD files.
TCAD_DIR = ROOT / ".." / "tcad"

# For each param (factory_default, sample_default, min, max).
PARAMS = {
    "Lch": (1.5, 2, 1.5, 2.5),
    "Lacc": (0.2, 0.5, None, None),
    "Lsti": (2.5, 2.5, 1.5, 2.5),
    "tsti": (0.3, 0.3, 0.1, 0.5),
    "psubD": (5e16, 3e16, None, None),
    "nwellD": (1e13, 1e13, 0.5e13, 2e13),
    "nwell_energy": (300, 300, 225, 400),
    "nsD": (1e15, 1e15, None, None),
    "pbD": (1e15, 1e15, None, None),
}


def get_default_params():
    params = {}
    for key, value in PARAMS.items():
        params[key] = value[1]
    return params


def sample_test():
    sampler = LatinHypercube(10, optimization="random-cd")

    count = 30
    #samples = sampler.random(count)
    samples = np.random.rand(count, 10)

    for i in range(10):
        plt.subplot(4, 4, i + 1)
        plt.scatter(samples[:, 0], samples[:, i])

    plt.show()


def generate_tcad(params, run_dir):
    """Create new sim directory with given params.
    """
    params_file = "process_params.tcl"

    run_dir = Path(run_dir)
    run_dir.mkdir(exist_ok=True, parents=True)

    # Copy or symlink files.
    for file in TCAD_DIR.iterdir():
        if file.name != params_file:
            (run_dir / file.name).symlink_to(file)

    # Fill in params.
    with open(TCAD_DIR / params_file, "r") as fp:
        data = fp.read()
    for name, value in params.items():
        data = data.replace(f"@{name}@", str(value))

    with open(run_dir / params_file, "w") as fp:
        fp.write(data)


def concurrent_run(args, params_list):
    """Generate and run given experiment params."""
    def run_one(item):
        param_i, params = item
        run_dir = (args.out_dir / f"run{param_i}").resolve()
        generate_tcad(params, run_dir)

        print(f"Running {param_i}.")
        time_start = time.time()
        res = run(
            ["bash", "run.sh"],
            stdin=DEVNULL,
            stdout=DEVNULL,
            stderr=DEVNULL,
            cwd=run_dir,
            check=False,
        )

        success = res.returncode == 0
        status_str = "success" if success else "fail"
        elapse = time.time() - time_start
        print(f"Run {param_i} {status_str}, elapsed {elapse} sec.")

        # Delete tdr.
        if success:
            for file in run_dir.iterdir():
                if file.suffix == ".tdr":
                    file.unlink()

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run_one, enumerate(params_list)))


def corners_run(args):
    """Sample min and max of each parameter, keeping others default.
    """
    params_list = []
    for key, value in PARAMS.items():
        if value[2] is None:
            # No min/max given.
            continue

        params = get_default_params()
        params[key] = value[2]
        params_list.append(params)

        params = get_default_params()
        params[key] = value[3]
        params_list.append(params)

    print(f"Corners: Generated {len(params_list)} runs.")
    concurrent_run(args, params_list)


def log_rand(min, max):
    """Generate uniform sample in log space.
    """
    min = np.log1p(min)
    max = np.log1p(max)
    value = random.uniform(min, max)
    value = np.expm1(value)
    return value


def monte_carlo_run(args):
    params_list = []
    for i in range(args.n):
        params = get_default_params()
        for key, value in PARAMS.items():
            if value[2] is not None:
                params[key] = log_rand(value[2], value[3])

        params_list.append(params)

    concurrent_run(args, params_list)


def default_sim_run(args):
    generate_tcad(PARAMS, args.out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("-n", type=int, default=100)
    parser.add_argument("-j", "--jobs", type=int, default=12)
    args = parser.parse_args()

    #monte_carlo_run(args)
    corners_run(args)
