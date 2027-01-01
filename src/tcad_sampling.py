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
# Dir of template TCAD files.
TCAD_DIR = ROOT / ".." / "tcad"

DEFAULT_PARAMS = {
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
    """Generate and run given experiment params.
    """
    procs = []
    for i, params in enumerate(params_list):
        run_dir = args.out_dir / f"exp{i}"
        generate_tcad(params, run_dir)

        proc = Popen([str(run_dir / "run.sh")], stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL)
        procs.append(proc)

    for proc in procs:
        proc.wait()


def sweep_nwelld(args):
    params_list = []
    for i in range(10):
        # Interp nwellD.
        factor = np.interp(i, [0, 9], [0.5, 2])
        params = DEFAULT_PARAMS.copy()
        params["nwellD"] = factor * 1e13
        params_list.append(params)

    concurrent_run(args, params_list)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()

    sweep_nwelld(args)
