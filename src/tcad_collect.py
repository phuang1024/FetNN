import argparse
from pathlib import Path

# Record these process params.
PROC_PARAMS = ("Lch", "Lsti", "tsti", "nwellD", "nwell_energy")


def read_process_params(dir):
    params = {}
    with open(dir / "process_params.tcl", "r") as fp:
        for line in fp:
            if line.startswith("fset"):
                parts = line.strip().split()
                params[parts[1]] = parts[2]

    return params


def read_perf_metrics(dir):
    values = []
    for name in ("Ron", "BV", "Vth"):
        file = dir / f"{name}.txt"
        if file.exists():
            v = float(file.read_text())
        else:
            v = ""
            print(f"{dir}: Missing {name}.txt")

        values.append(v)

    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument("out_csv")
    args = parser.parse_args()

    results = []
    for dir in args.runs_dir.iterdir():
        name = dir.name
        if name.startswith("run"):
            # Experiment number.
            number = int(name.replace("run", ""))
            # All process params.
            process_values = read_process_params(dir)
            # Performance metrics.
            perf_values = read_perf_metrics(dir)

            # Compile final list of values.
            row = [number]
            for name in PROC_PARAMS:
                row.append(process_values[name])
            row.extend(perf_values)
            results.append(row)

    # Sort by exp number.
    results.sort(key=lambda row: row[0])

    with open(args.out_csv, "w") as fp:
        # Header.
        header = "Run,"
        for name in PROC_PARAMS:
            header += name + ","
        header += "rsp,bv,vth\n"
        fp.write(header)

        for row in results:
            row = map(str, row)
            fp.write(",".join(row) + "\n")


if __name__ == "__main__":
    main()
