"""Benchmark definitions shared by comparison scripts (must match benchmark_suite.hpp)."""

from __future__ import annotations

import math
from typing import Callable

BOX_LO = -5.0
BOX_HI = 5.0

EvalFn = Callable[[list[float]], float]


def linear(x: list[float]) -> float:
    return sum(((i % 7) - 3) * v for i, v in enumerate(x))


def sphere(x: list[float]) -> float:
    return sum(v * v for v in x)


def l1(x: list[float]) -> float:
    return sum(abs(v) for v in x)


def linf(x: list[float]) -> float:
    return max(abs(v) for v in x) if x else 0.0


def logsumexp(x: list[float]) -> float:
    if not x:
        return 0.0
    m = max(x)
    return m + math.log(sum(math.exp(v - m) for v in x))


def exp_sum(x: list[float]) -> float:
    return sum(math.exp(v) for v in x)


def quartic(x: list[float]) -> float:
    return sum(v**4 for v in x)


def huber(x: list[float]) -> float:
    delta = 1.0
    total = 0.0
    for v in x:
        a = abs(v)
        if a <= delta:
            total += 0.5 * v * v
        else:
            total += delta * (a - 0.5 * delta)
    return total


def relu_sum(x: list[float]) -> float:
    return sum(max(0.0, v) for v in x)


def smooth_abs(x: list[float]) -> float:
    return sum(math.sqrt(v * v + 0.25) for v in x)


def ackley(x: list[float]) -> float:
    n = len(x)
    if n == 0:
        return 0.0
    bias = 0.2
    d = [v - bias for v in x]
    term1 = -20.0 * math.exp(-0.2 * math.sqrt(sum(di * di for di in d) / n))
    term2 = -math.exp(sum(math.cos(2.0 * math.pi * di) for di in d) / n)
    return term1 + term2 + 20.0 + math.e


def rastrigin(x: list[float]) -> float:
    a = 10.0
    return a * len(x) + sum(v * v - a * math.cos(2.0 * math.pi * v) for v in x)


def rosenbrock(x: list[float]) -> float:
    if len(x) < 2:
        return 0.0
    total = 0.0
    for i in range(len(x) - 1):
        t = x[i + 1] - x[i] * x[i]
        total += 100.0 * t * t + (1.0 - x[i]) ** 2
    return total


def griewank(x: list[float]) -> float:
    s = sum(v * v / 4000.0 for v in x)
    p = 1.0
    for i, v in enumerate(x):
        p *= math.cos(v / math.sqrt(i + 1))
    return s - p + 1.0


def schwefel(x: list[float]) -> float:
    return sum(-v * math.sin(math.sqrt(abs(v))) for v in x)


def levy(x: list[float]) -> float:
    if not x:
        return 0.0

    def w(i: int) -> float:
        return 1.0 + (x[i] - 1.0) / 4.0

    value = math.sin(math.pi * w(0)) ** 2
    for i in range(len(x) - 1):
        wi = w(i)
        t = wi - 1.0
        value += t * t * (1.0 + 10.0 * math.sin(math.pi * wi + 1.0) ** 2)
    wn = w(len(x) - 1)
    tn = wn - 1.0
    value += tn * tn * (1.0 + math.sin(2.0 * math.pi * wn) ** 2)
    return value


def styblinski_tang(x: list[float]) -> float:
    return sum(0.5 * (v**4 - 16.0 * v * v + 5.0 * v) for v in x)


def alpine(x: list[float]) -> float:
    return sum(abs(v * math.sin(v) + 0.1 * v) for v in x)


def weierstrass(x: list[float]) -> float:
    a, b, k_max = 0.5, 3.0, 12
    total = 0.0
    for v in x:
        for k in range(k_max + 1):
            total += (a**k) * math.cos(2.0 * math.pi * (b**k) * (v + 0.5))
    return total


def dixon_price(x: list[float]) -> float:
    if not x:
        return 0.0
    total = (x[0] - 1.0) ** 2
    for i in range(1, len(x)):
        t = 2.0 * x[i] * x[i] - x[i - 1]
        total += i * t * t
    return total


def quadratic(x: list[float]) -> float:
    bias = 0.2
    return sum((v - bias) ** 2 for v in x)


class ProblemSpec:
    __slots__ = ("id", "category", "convex", "eval")

    def __init__(self, id: str, category: str, convex: bool, eval_fn: EvalFn):
        self.id = id
        self.category = category
        self.convex = convex
        self.eval = eval_fn


ALL_PROBLEMS: list[ProblemSpec] = [
    ProblemSpec("linear", "affine", True, linear),
    ProblemSpec("sphere", "quadratic L2", True, sphere),
    ProblemSpec("l1", "L1 norm", True, l1),
    ProblemSpec("linf", "L-infinity", True, linf),
    ProblemSpec("logsumexp", "log-sum-exp", True, logsumexp),
    ProblemSpec("exp_sum", "sum of exponentials", True, exp_sum),
    ProblemSpec("quartic", "quartic", True, quartic),
    ProblemSpec("huber", "Huber loss", True, huber),
    ProblemSpec("relu_sum", "ReLU hinge", True, relu_sum),
    ProblemSpec("smooth_abs", "smooth absolute", True, smooth_abs),
    ProblemSpec("ackley", "Ackley", False, ackley),
    ProblemSpec("rastrigin", "Rastrigin", False, rastrigin),
    ProblemSpec("rosenbrock", "Rosenbrock", False, rosenbrock),
    ProblemSpec("griewank", "Griewank", False, griewank),
    ProblemSpec("schwefel", "Schwefel", False, schwefel),
    ProblemSpec("levy", "Levy", False, levy),
    ProblemSpec("styblinski_tang", "Styblinski-Tang", False, styblinski_tang),
    ProblemSpec("alpine", "Alpine", False, alpine),
    ProblemSpec("weierstrass", "Weierstrass", False, weierstrass),
    ProblemSpec("dixon_price", "Dixon-Price", False, dixon_price),
]

CONVEX_PROBLEMS = [p for p in ALL_PROBLEMS if p.convex]
NONCONVEX_PROBLEMS = [p for p in ALL_PROBLEMS if not p.convex]

PROBLEMS_BY_ID = {p.id: p.eval for p in ALL_PROBLEMS}
PROBLEMS_BY_ID["quadratic"] = quadratic
