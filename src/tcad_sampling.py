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

DEFAULT_PARAMS = {
    "Lch": 2,#1.5,
    "Lacc": 0.5,#0.2,
    "Lsti": 2.5,
    "tsti": 0.3,
    "psubD": 3e16,#5e16,
    "nwellD": 1e13,
    "nwell_energy": 300,
    "nsD": 1e15,
    "pbD": 1e15,
}
PARAMS_FILE = "process_params.tcl"


def multiplicative_rand(max_mult):
    """Generate exponential distribution from 1 / max_mult to max_mult.
    """
    max_mult = np.log(max_mult)
    exp = random.uniform(-max_mult, max_mult)
    return np.exp(exp)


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
    run_dir = Path(run_dir)
    run_dir.mkdir(exist_ok=True, parents=True)

    # Copy or symlink files.
    for file in TCAD_DIR.iterdir():
        if file.name != PARAMS_FILE:
            (run_dir / file.name).symlink_to(file)

    # Fill in params.
    with open(TCAD_DIR / PARAMS_FILE, "r") as fp:
        data = fp.read()
    for name, value in params.items():
        data = data.replace(f"@{name}@", str(value))

    with open(run_dir / PARAMS_FILE, "w") as fp:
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
        status_str = "success" if res.returncode == 0 else "fail"
        elapse = time.time() - time_start
        print(f"Run {param_i} {status_str}, elapsed {elapse} sec.")

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run_one, enumerate(params_list)))


def test_random_sample(args):
    params_list = []
    for i in range(100):
        params = DEFAULT_PARAMS.copy()

        params["nwellD"] = 1e13 * multiplicative_rand(2 * 2)
        params["nwell_energy"] = 300 * multiplicative_rand(1.5 * 1.5)

        params_list.append(params)

    concurrent_run(args, params_list)


def generate_one_sim(args):
    generate_tcad(DEFAULT_PARAMS, args.out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("-j", "--jobs", type=int, default=12)
    args = parser.parse_args()

    test_random_sample(args)
