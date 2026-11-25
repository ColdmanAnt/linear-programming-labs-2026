"""Continuous one-dimensional sheet cutting with exact order fulfillment."""

from dataclasses import dataclass

import numpy as np

from common import Model, SEED, maximum, verify


@dataclass(frozen=True)
class Pattern:
    stock: int
    counts: tuple[int, ...]
    trim: int


def generate():
    rng = np.random.default_rng(SEED)
    sheet_widths = np.array([98, 112, 130, 150]) + rng.integers(-3, 4, 4)
    availability = np.array([25, 24, 22, 18]) + rng.integers(-2, 3, 4)
    order_widths = np.array([19, 26, 33, 42, 55]) + rng.integers(-1, 2, 5)
    demand = np.array([62, 54, 53, 49, 47]) + rng.integers(-3, 4, 5)
    return {
        "variant": 10,
        "seed": SEED,
        "stocks": [{"id": f"L{i}", "width_cm": int(w), "available": int(s)}
                   for i, (w, s) in enumerate(zip(sheet_widths, availability), 1)],
        "orders": [{"id": f"P{i}", "width_cm": int(w), "demand": int(d)}
                   for i, (w, d) in enumerate(zip(order_widths, demand), 1)],
    }


def enumerate_patterns(sheet_widths, order_widths):
    def counts_at(index, remaining):
        if index == len(order_widths):
            yield (), remaining
            return
        width = order_widths[index]
        for count in range(remaining // width + 1):
            for rest, trim in counts_at(index + 1, remaining - count * width):
                yield (count,) + rest, trim

    return [
        Pattern(stock, counts, trim)
        for stock, width in enumerate(sheet_widths)
        for counts, trim in counts_at(0, width)
        if any(counts)
    ]


@dataclass
class Cutting:
    stock_names: list
    order_names: list
    sheet_widths: np.ndarray
    order_widths: np.ndarray
    stock: np.ndarray
    demand: np.ndarray
    patterns: list

    @classmethod
    def load(cls, data):
        stocks, orders = data["stocks"], data["orders"]
        sheets = np.array([item["width_cm"] for item in stocks])
        widths = np.array([item["width_cm"] for item in orders])
        return cls(
            [item["id"] for item in stocks], [item["id"] for item in orders], sheets, widths,
            np.array([item["available"] for item in stocks], dtype=float),
            np.array([item["demand"] for item in orders], dtype=float),
            enumerate_patterns(sheets, widths),
        )


def model(patterns, demand, stock, shortage_penalty=None, elastic_costs=None):
    lp = Model()
    for pattern in patterns:
        lp.variable(cost=pattern.trim if elastic_costs is None else 0.0)
    artificial = []
    if shortage_penalty is not None:
        artificial = [lp.variable(cost=shortage_penalty) for _ in demand]
    extra_stock = []
    if elastic_costs is not None:
        extra_stock = [lp.variable(cost=cost) for cost in elastic_costs]
    for i, required in enumerate(demand):
        coefficients = {j: pattern.counts[i] for j, pattern in enumerate(patterns)}
        if artificial:
            coefficients[artificial[i]] = 1.0
        lp.row(coefficients, lower=required, upper=required)
    for k, available in enumerate(stock):
        coefficients = {j: 1.0 for j, pattern in enumerate(patterns) if pattern.stock == k}
        if extra_stock:
            coefficients[extra_stock[k]] = -1.0
        lp.row(coefficients, upper=available)
    return lp


def quantities(case, patterns, x):
    counts = np.array([pattern.counts for pattern in patterns])
    kinds = np.array([pattern.stock for pattern in patterns])
    produced = counts.T @ x
    sheets = np.bincount(kinds, weights=x, minlength=len(case.stock))
    return produced, sheets


def check(case, patterns, x, stock, reported, extra_stock=None):
    produced, sheets = quantities(case, patterns, x)
    added = np.zeros_like(stock) if extra_stock is None else extra_stock
    intrinsic_trim = np.array([
        case.sheet_widths[p.stock] - np.dot(case.order_widths, p.counts) for p in patterns
    ])
    objective = intrinsic_trim @ x if extra_stock is None else case.sheet_widths @ added
    return verify({
        "nonnegative_max_violation": maximum(np.r_[-x, -added]),
        "exact_order_max_error": maximum(abs(produced - case.demand)),
        "stock_max_excess": maximum(sheets - stock - added),
        "pattern_max_width_excess": maximum(-intrinsic_trim),
    }, objective, reported)


def pattern_id(index):
    return f"C{index + 1:03}"
