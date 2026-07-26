#!/usr/bin/env python3
"""
Compare OWC (C++) and ZOOpt on the same unconstrained box benchmarks.

Requires: pip install zoopt
Build OWC first: cmake -S . -B build && cmake --build build

Usage:
  python3 examples/compare_unconstrained.py
  python3 examples/compare_unconstrained.py --dim 30 --budget 3000 --seed 42
"""

from __future__ import annotations

import argparse
import contextlib
import io
import subprocess
import sys
from pathlib import Path

_EXAMPLES = Path(__file__).resolve().parent
if str(_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES))

from benchmark_suite import BOX_HI, BOX_LO, PROBLEMS_BY_ID

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCH = REPO_ROOT / "build" / "compare_bench"


def run_owc(bench_exe: Path, problem: str, dim: int, budget: int, seed: int) -> float:
    cmd = [str(bench_exe), problem, str(dim), str(budget), str(seed)]
    out = subprocess.check_output(cmd, text=True, cwd=REPO_ROOT)
    return float(out.strip().splitlines()[-1])


def run_zoopt(problem: str, dim: int, budget: int, seed: int) -> float:
    from zoopt import Dimension, Objective, Opt, Parameter, Solution

    func = PROBLEMS_BY_ID[problem]

    def objective(solution: Solution) -> float:
        return func(solution.get_x())

    zo_dim = Dimension(dim, [[BOX_LO, BOX_HI]] * dim, [True] * dim)
    obj = Objective(objective, zo_dim)
    param = Parameter(
        algorithm="sracos",
        budget=budget,
        exploration_rate=0.01,
        sequential=True,
        autoset=False,
        seed=seed,
    )
    param.set_train_size(20)
    param.set_positive_size(1)
    param.set_uncertain_bits(1)

    with contextlib.redirect_stdout(io.StringIO()):
        solution = Opt.min(obj, param)
    return float(solution.get_value())


def print_table(rows: list[tuple[str, float, float]]) -> None:
    name_w = max(len(r[0]) for r in rows)
    print()
    print(f"{'Problem':<{name_w}}  {'OWC':>14}  {'ZOOpt':>14}  {'OWC - ZOOpt':>14}")
    print(f"{'-' * name_w}  {'-' * 14}  {'-' * 14}  {'-' * 14}")
    for name, owc_v, zo_v in rows:
        print(f"{name:<{name_w}}  {owc_v:14.6f}  {zo_v:14.6f}  {owc_v - zo_v:14.6f}")
    print()
    print("Lower is better (minimization). Same SRACOS-style settings: train=20, positive=1,")
    print("uncertain_bits=1, exploration_rate=0.01 (probability 0.99), WorstReplace in OWC.")


def main() -> int:
    parser = argparse.ArgumentParser(description="OWC vs ZOOpt on unconstrained benchmarks")
    parser.add_argument("--dim", type=int, default=30, help="problem dimension (default: 30)")
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="evaluation budget (default: 100 * dim, ZOOpt-style)",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    parser.add_argument(
        "--bench-exe",
        type=Path,
        default=DEFAULT_BENCH,
        help="path to compare_bench executable",
    )
    args = parser.parse_args()

    budget = args.budget if args.budget is not None else args.dim * 100

    if not args.bench_exe.is_file():
        print(
            f"Missing {args.bench_exe}. Build with:\n"
            "  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build",
            file=sys.stderr,
        )
        return 1

    try:
        import zoopt  # noqa: F401
    except ImportError:
        print(
            "ZOOpt is not installed. Install with:\n"
            "  pip install zoopt\n"
            "or clone https://github.com/eyounx/ZOOpt and run setup.py install.",
            file=sys.stderr,
        )
        return 1

    print(
        f"Unconstrained box [{BOX_LO}, {BOX_HI}]^{args.dim}, "
        f"budget={budget}, seed={args.seed}"
    )

    rows: list[tuple[str, float, float]] = []
    for key in ("linear", "quadratic", "ackley"):
        label = f"{key} (d={args.dim})"
        owc_v = run_owc(args.bench_exe, key, args.dim, budget, args.seed)
        zo_v = run_zoopt(key, args.dim, budget, args.seed)
        rows.append((label, owc_v, zo_v))

    print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
