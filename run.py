"""Run experiments in parallel and append one JSON line per run to <out>/<experiment>.jsonl.

    python run.py timing --jobs 12          one experiment
    python run.py pilot --jobs 12           every experiment in a group (see grok/experiments.py)
    python run.py --list                    show experiments and groups

Runs already in the output file are skipped, so an interrupted command can simply be started again.
"""
import argparse
import json
import multiprocessing
import os
import platform
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one thread per run; parallelism comes from --jobs

from grok.experiments import EXPERIMENTS, GROUPS


def run_cell(job):
    name, cell = job
    start = time.time()
    res = EXPERIMENTS[name][0](cell)
    return name, dict(cell, **res, seconds=round(time.time() - start, 1))


def cell_key(cell):
    return json.dumps(cell, sort_keys=True)


def library_versions():
    import importlib
    out = dict(python=platform.python_version(), machine=platform.machine())
    for name in ("numpy", "scipy", "sklearn", "xgboost", "lightgbm", "torch"):
        try:
            out[name] = importlib.import_module(name).__version__
        except ImportError:
            pass
    return out


def cost(cell):
    """Rough size of a run, used to start the slowest runs first."""
    return max(cell["n"], 1) * max(cell["d"], 1) * cell.get("rounds", cell.get("steps", 4000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="experiment or group names")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--jobs", type=int, default=1, help="runs in parallel, one thread each")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list or not args.names:
        for group, names in GROUPS.items():
            print(f"{group}:")
            for name in names:
                print(f"  {name:16s} {len(EXPERIMENTS[name][1]()):5d} runs  {EXPERIMENTS[name][1].__doc__.splitlines()[0]}")
        return
    names = [n for name in args.names for n in GROUPS.get(name, [name])]
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"unknown experiment: {', '.join(unknown)} (see --list)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "versions.json").write_text(json.dumps(library_versions(), indent=1))
    jobs = []
    for name in names:
        path, cells = out / f"{name}.jsonl", EXPERIMENTS[name][1]()
        keysets = {tuple(sorted(cell)) for cell in cells}
        done = set()
        if path.exists():
            for line in open(path):
                row = json.loads(line)
                done |= {cell_key({k: row[k] for k in ks}) for ks in keysets if all(k in row for k in ks)}
        jobs += [(name, cell) for cell in cells if cell_key(cell) not in done]
    jobs.sort(key=lambda job: -cost(job[1]))
    print(f"{len(jobs)} runs to do", flush=True)
    files = {name: open(out / f"{name}.jsonl", "a") for name in names}
    t0 = time.time()
    with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
        for i, (name, row) in enumerate(pool.imap_unordered(run_cell, jobs), 1):
            files[name].write(json.dumps(row) + "\n")
            files[name].flush()
            print(f"{i}/{len(jobs)} {name} {row['arm']} {row.get('dataset', '')} k={row['k']} d={row['d']} n={row['n']} s={row['seed']} "
                  f"final={row['final']:.3f} jump={row.get('jump')} {time.time() - t0:.0f}s", flush=True)
    for f in files.values():
        f.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
