#!/usr/bin/env python3
"""
Compare OWC and ZOOpt on 10 convex + 10 non-convex box benchmarks.

Requires: .venv with zoopt (see project README) and built compare_bench.

Usage:
  .venv/bin/python examples/compare_suite.py
  .venv/bin/python examples/compare_suite.py --dim 20 --budget 2000
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_EXAMPLES = Path(__file__).resolve().parent
if str(_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES))

from benchmark_suite import (
    BOX_HI,
    BOX_LO,
    CONVEX_PROBLEMS,
    NONCONVEX_PROBLEMS,
    PROBLEMS_BY_ID,
    ProblemSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCH = REPO_ROOT / "build" / "compare_bench"


@dataclass
class RunResult:
    value: float
    x: list[float]


def run_owc(bench_exe: Path, problem_id: str, dim: int, budget: int, seed: int) -> RunResult:
    cmd = [str(bench_exe), "--json", problem_id, str(dim), str(budget), str(seed)]
    out = subprocess.check_output(cmd, text=True, cwd=REPO_ROOT)
    payload = json.loads(out.strip().splitlines()[-1])
    return RunResult(float(payload["value"]), [float(v) for v in payload["x"]])


def run_zoopt(problem_id: str, dim: int, budget: int, seed: int) -> RunResult:
    from zoopt import Dimension, Objective, Opt, Parameter, Solution

    func = PROBLEMS_BY_ID[problem_id]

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
    x = [float(v) for v in solution.get_x()]
    return RunResult(float(solution.get_value()), x)


def format_x(x: list[float], precision: int = 6) -> str:
    inner = ", ".join(f"{v:.{precision}g}" for v in x)
    return f"[{inner}]"


def print_solution_block(problem_id: str, category: str, owc: RunResult, zo: RunResult) -> None:
    print(f"\n--- {problem_id} ({category}) ---")
    print(f"  OWC   f = {owc.value:.10g}")
    print(f"        x = {format_x(owc.x)}")
    print(f"  ZOOpt f = {zo.value:.10g}")
    print(f"        x = {format_x(zo.x)}")


def write_solutions_report(
    path: Path,
    dim: int,
    budget: int,
    seed: int,
    convex: list[tuple[ProblemSpec, RunResult, RunResult]],
    nonconvex: list[tuple[ProblemSpec, RunResult, RunResult]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "dim": dim,
        "budget": budget,
        "seed": seed,
        "box": [BOX_LO, BOX_HI],
        "convex": [],
        "non_convex": [],
    }

    def add_entry(bucket: list, spec: ProblemSpec, owc: RunResult, zo: RunResult) -> None:
        bucket.append(
            {
                "id": spec.id,
                "category": spec.category,
                "owc": {"value": owc.value, "x": owc.x},
                "zoopt": {"value": zo.value, "x": zo.x},
            }
        )

    for spec, owc, zo in convex:
        add_entry(doc["convex"], spec, owc, zo)
    for spec, owc, zo in nonconvex:
        add_entry(doc["non_convex"], spec, owc, zo)

    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def print_section(title: str, rows: list[tuple[str, str, float, float]]) -> None:
    print()
    print(title)
    name_w = max(len(r[0]) for r in rows)
    cat_w = max(len(r[1]) for r in rows)
    print(f"{'Problem':<{name_w}}  {'Category':<{cat_w}}  {'OWC':>14}  {'ZOOpt':>14}  {'OWC-ZOOpt':>12}")
    print(f"{'-' * name_w}  {'-' * cat_w}  {'-' * 14}  {'-' * 14}  {'-' * 12}")
    owc_wins = 0
    zo_wins = 0
    for pid, cat, owc_v, zo_v in rows:
        if owc_v < zo_v:
            owc_wins += 1
        elif zo_v < owc_v:
            zo_wins += 1
        print(f"{pid:<{name_w}}  {cat:<{cat_w}}  {owc_v:14.6f}  {zo_v:14.6f}  {owc_v - zo_v:12.6f}")
    print(f"  OWC better on {owc_wins}/{len(rows)}, ZOOpt better on {zo_wins}/{len(rows)}")


def run_group(
    bench_exe: Path,
    problems: list[ProblemSpec],
    dim: int,
    budget: int,
    seed: int,
) -> tuple[list[tuple[str, str, float, float]], list[tuple[ProblemSpec, RunResult, RunResult]]]:
    rows: list[tuple[str, str, float, float]] = []
    details: list[tuple[ProblemSpec, RunResult, RunResult]] = []
    for p in problems:
        owc = run_owc(bench_exe, p.id, dim, budget, seed)
        zo = run_zoopt(p.id, dim, budget, seed)
        rows.append((p.id, p.category, owc.value, zo.value))
        details.append((p, owc, zo))
    return rows, details


def main() -> int:
    parser = argparse.ArgumentParser(description="OWC vs ZOOpt on 20 benchmark functions")
    parser.add_argument("--dim", type=int, default=30)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bench-exe", type=Path, default=DEFAULT_BENCH)
    parser.add_argument(
        "--solutions",
        action="store_true",
        help="print full best x vectors for OWC and ZOOpt after the summary tables",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="write all solutions to JSON (default: examples/out/solutions_d{dim}_seed{seed}.json when --solutions)",
    )
    args = parser.parse_args()

    if args.dim < 2:
        print("dim must be >= 2 (Rosenbrock, Dixon-Price)", file=sys.stderr)
        return 1

    budget = args.budget if args.budget is not None else args.dim * 100

    if not args.bench_exe.is_file():
        print(f"Missing {args.bench_exe}. Build compare_bench first.", file=sys.stderr)
        return 1

    try:
        import zoopt  # noqa: F401
    except ImportError:
        print("Install zoopt in a venv: python3 -m venv .venv && .venv/bin/pip install zoopt", file=sys.stderr)
        return 1

    print(
        f"Box [{BOX_LO}, {BOX_HI}]^{args.dim}, budget={budget}, seed={args.seed}, "
        "SRACOS (train=20, pos=1, ub=1, p=0.99)"
    )

    convex_rows, convex_details = run_group(args.bench_exe, CONVEX_PROBLEMS, args.dim, budget, args.seed)
    nonconvex_rows, nonconvex_details = run_group(
        args.bench_exe, NONCONVEX_PROBLEMS, args.dim, budget, args.seed
    )

    print_section("Convex (10 functions, distinct families)", convex_rows)
    print_section("Non-convex (10 functions, distinct families)", nonconvex_rows)

    all_rows = convex_rows + nonconvex_rows
    owc_better = sum(1 for _, _, o, z in all_rows if o < z)
    zo_better = sum(1 for _, _, o, z in all_rows if z < o)
    print()
    print(f"Overall: OWC lower objective on {owc_better}/20, ZOOpt on {zo_better}/20 (ties: {20 - owc_better - zo_better})")

    if args.solutions or args.output is not None:
        out_path = args.output
        if out_path is None:
            out_path = REPO_ROOT / "examples" / "out" / f"solutions_d{args.dim}_seed{args.seed}.json"
        write_solutions_report(out_path, args.dim, budget, args.seed, convex_details, nonconvex_details)
        print(f"\nFull solutions written to: {out_path}")

    if args.solutions:
        print("\n======== Detailed solutions (convex) ========")
        for spec, owc, zo in convex_details:
            print_solution_block(spec.id, spec.category, owc, zo)
        print("\n======== Detailed solutions (non-convex) ========")
        for spec, owc, zo in nonconvex_details:
            print_solution_block(spec.id, spec.category, owc, zo)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
