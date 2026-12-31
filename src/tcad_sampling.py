"""Adaptive LHS sampling of TCAD.
Stores each run's state on disk, so can be resumed between multiple script invocations.
"""

import argparse
from pathlib import Path
from subprocess import Popen, DEVNULL

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats.qmc import LatinHypercube

ROOT = Path(__file__).absolute().parent
TCAD_DIR = ROOT / ".." / "tcad"

PARAMS = {
    "Lch": 1.5,
    "Lacc": 0.2,
    "Lsti": 2.5,
    "tsti": 0.3,
    "psubD": 5e16,
    "nwellD": 1e13,
    "nsD": 1e15,
    "pbD": 1e15,
}
PARAMS_FILE = "process_params.tcl"


def run_tcad(params, run_dir):
    """Copy and run a sim with given params.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(exist_ok=True, parents=True)
    # Copy or symlink files.
    for file in TCAD_DIR.iterdir():
        if file.name != PARAMS_FILE:
            (run_dir / file.name).symlink_to(file)

    # TODO fill in params.
    with open(TCAD_DIR / PARAMS_FILE, "r") as fp:
        data = fp.read()
    for name, value in PARAMS.items():
        data = data.replace(f"@{name}@", str(value))
    with open(run_dir / PARAMS_FILE, "w") as fp:
        fp.write(data)

    # Launch run.
    run_sh = run_dir / "run.sh"
    #proc = Popen([run_sh], stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL)
    #return proc


def sample_test():
    sampler = LatinHypercube(10, optimization="random-cd")

    count = 30
    #samples = sampler.random(count)
    samples = np.random.rand(count, 10)

    for i in range(10):
        plt.subplot(4, 4, i + 1)
        plt.scatter(samples[:, 0], samples[:, i])

    plt.show()


def main():
    run_tcad(None, "test_run")


if __name__ == "__main__":
    main()
