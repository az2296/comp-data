#!/usr/bin/env python3
"""Compare extrinsic and intrinsic SDID for one simulation setting.

    python intrinsic_sdid_sim_vector.py --psi 1 --units 200 --periods 10 --post-periods 2 --treated-share 0.1
    ./run_all.sh --reps 1000
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from simulation import PanelParameters, generate_panel
from solver import estimate_extrinsic_sdid, estimate_intrinsic_sdid


SETTINGS = {
    "psi": 1,
    "units": 50,
    "periods": 5,
    "post_periods": 1,
    "treated_share": 0.1,
}
PANEL_DEFAULTS = asdict(PanelParameters())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one SDID setting. Print CSV results and save simulation_config.txt.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    design = parser.add_argument_group("Setting", "psi = 1 selects on levels, 0 on trends.")
    for name, default in SETTINGS.items():
        design.add_argument(
            "--" + name.replace("_", "-"),
            type=type(default), default=default,
            help=name.replace("_", " "),
        )

    dgp = parser.add_argument_group("Simulation parameters", PanelParameters.__doc__)
    for name, default in PANEL_DEFAULTS.items():
        dgp.add_argument(
            "--" + name.replace("_", "-"),
            type=type(default), default=default, help=name.replace("_", " "),
        )

    parser.add_argument("--reps", type=int, default=1000, help="Replications for this setting")
    parser.add_argument("--workers", type=int, help="Parallel workers")
    parser.add_argument("--append-to", type=Path, help="Append to a CSV and its matching _config.txt file")
    return parser.parse_args()


def run_trial(_, units, periods, post_periods, treated_share, psi, params):
    N_tr = round(units * treated_share)
    Y, truth, N_co, T_pre = generate_panel(units, periods, post_periods, N_tr, psi, params)
    extrinsic = estimate_extrinsic_sdid(Y, N_co, T_pre)
    intrinsic = estimate_intrinsic_sdid(Y, N_co, T_pre)
    return truth, extrinsic, intrinsic


def metrics(truth, estimates):
    errors = 100 * (estimates - truth)
    return {
        "sd": np.sqrt(errors.var(axis=0, ddof=1).mean()),
        "rmse": np.sqrt((errors**2).mean()),
        "mae": np.abs(errors).mean(),
    }


def write_results(stream, rows, header=True):
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    if header:
        writer.writeheader()
    writer.writerows(rows)


def write_config(path, params, setting, reps, append=False):
    """Group settings that share the same simulation parameters."""
    header = (
        f"Replications per setting = {reps}\n"
        + "".join(f"{name} = {value}\n" for name, value in asdict(params).items())
        + "Treatment assignment intercept = logit(treated_share)\n"
        + "Initial trend and treatment shift apply to component 1 only.\n"
        + "psi = 1 selects on levels, 0 on trends.\n"
    )
    previous = path.read_text() if append else ""
    with path.open("a" if append else "w") as stream:
        if not previous.split("\n\n")[-1].startswith(header):
            if previous:
                print(file=stream)
            print(header, end="", file=stream)
            print("psi  units  periods  post_periods  treated_share", file=stream)
        print(
            f"{setting['psi']:>3}  {setting['units']:>5}  {setting['periods']:>7}  "
            f"{setting['post_periods']:>12}  {setting['treated_share']:>13}",
            file=stream,
        )


def main():
    args = parse_args()
    setting = {name: getattr(args, name) for name in SETTINGS}
    params = PanelParameters(**{name: getattr(args, name) for name in PANEL_DEFAULTS})

    trial = partial(run_trial, **setting, params=params)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(trial, range(args.reps), chunksize=8))

    truth, extrinsic, intrinsic = map(np.asarray, zip(*results))
    rows = [
        {**setting, "method": "extrinsic", **metrics(truth, extrinsic)},
        {**setting, "method": "intrinsic", **metrics(truth, intrinsic)},
    ]
    if args.append_to:
        csv_path = args.append_to
        config_path = csv_path.with_name(csv_path.stem + "_config.txt")
        with csv_path.open("a", newline="") as stream:
            append = stream.tell() > 0
            write_results(stream, rows, header=not append)
        write_config(config_path, params, setting, args.reps, append)
    else:
        write_results(sys.stdout, rows)
        write_config(Path("simulation_config.txt"), params, setting, args.reps)


if __name__ == "__main__":
    main()
