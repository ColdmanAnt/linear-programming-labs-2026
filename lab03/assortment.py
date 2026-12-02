"""Binary SKU activations and continuous allocation of weekly demand."""

from dataclasses import dataclass
from itertools import combinations
import networkx as nx
import numpy as np

from common import FEAS_TOL, Model, SEED, maximum, verify

FORMS = ("tight", "loose", "strengthened")
LOOSE_M = 1_000_000


def generate(size=20):
    rng = np.random.default_rng([SEED, 3])
    labels = ["Быстрый завтрак", "Сытный перекус", "В дорогу", "Детский перекус",
              "К чаю", "С пониженным сахаром"]
    nominal = np.array([27, 25, 23, 22, 24, 26]) + rng.integers(-2, 3, len(labels))
    demand = np.ceil(nominal * size / 20).astype(int)
    categories = [{"id": f"C{i}", "name": name, "demand": int(d)}
                  for i, (name, d) in enumerate(zip(labels, demand), 1)]
    products = []
    for i in range(size):
        primary = i % len(labels)
        groups = {primary}
        if rng.random() < 0.68:
            groups.add((primary + int(rng.integers(1, len(labels)))) % len(labels))
        if rng.random() < 0.20:
            groups.add((primary + int(rng.integers(1, len(labels)))) % len(labels))
        products.append({
            "id": f"SKU{i+1:02}", "capacity": int(rng.integers(9, 25)),
            "categories": [categories[c]["id"] for c in sorted(groups)],
        })
    return {"variant": 10, "seed": SEED, "generator_salt": 3,
            "categories": categories, "products": products}


@dataclass
class Assortment:
    skus: list[str]
    categories: list[str]
    labels: list[str]
    capacity: np.ndarray
    demand: np.ndarray
    compatible: np.ndarray

    @classmethod
    def load(cls, data):
        products = data["products"]
        categories = data["categories"]
        ids = [item["id"] for item in categories]
        return cls(
            [sku["id"] for sku in products], ids, [item["name"] for item in categories],
            np.asarray([sku["capacity"] for sku in products], dtype=float),
            np.asarray([item["demand"] for item in categories], dtype=float),
            np.asarray([[i in sku["categories"] for i in ids] for sku in products], dtype=bool),
        )

    def big_m(self, formulation):
        return np.full_like(self.capacity, LOOSE_M) if formulation == "loose" else self.capacity


@dataclass
class Phase:
    variables: np.ndarray
    shortfall: list[int]

    def decode(self, vector):
        flow = np.zeros(self.variables.shape)
        exists = self.variables >= 0
        flow[exists] = vector[self.variables[exists]]
        missing = vector[self.shortfall] if self.shortfall else np.zeros(flow.shape[1])
        return flow, missing


def add_subset_cuts(lp, case, demand, activation):
    """At least k eligible SKUs are required if the best k−1 cannot cover a subset."""
    cuts = {}
    for size in range(1, len(demand) + 1):
        for group in combinations(range(len(demand)), size):
            possible = np.minimum(case.capacity, case.compatible[:, group] @ demand[list(group)])
            eligible = tuple(np.flatnonzero(possible > FEAS_TOL))
            ordered = np.sort(possible[list(eligible)])[::-1]
            required = np.sum(demand[list(group)])
            if required <= FEAS_TOL:
                continue
            minimum = int(np.searchsorted(np.cumsum(ordered) + FEAS_TOL, required) + 1)
            cuts[eligible] = max(cuts.get(eligible, 0), minimum)
    for eligible, minimum in cuts.items():
        lp.row({activation[i]: 1.0 for i in eligible}, lower=minimum)


def add_phase(lp, case, activation, demand, formulation="tight", penalty=None, probability=1.0):
    variables = np.full(case.compatible.shape, -1, dtype=int)
    for i, j in zip(*np.nonzero(case.compatible)):
        variables[i, j] = lp.variable(upper=min(case.capacity[i], demand[j]))
    shortfall = [] if penalty is None else [
        lp.variable(cost=probability * penalty, upper=d) for d in demand
    ]
    activation_limit = case.big_m(formulation)
    for i, capacity in enumerate(case.capacity):
        allocated = dict.fromkeys(variables[i, variables[i] >= 0], 1.0)
        if formulation == "loose":
            lp.row(allocated, upper=capacity)
        lp.row({**allocated, activation[i]: -activation_limit[i]}, upper=0)
    for j, required in enumerate(demand):
        allocated = dict.fromkeys(variables[variables[:, j] >= 0, j], 1.0)
        if shortfall:
            allocated[shortfall[j]] = 1.0
        lp.row(allocated, lower=required, upper=required)
    if formulation == "strengthened":
        for i, j in zip(*np.nonzero(case.compatible)):
            lp.row({variables[i, j]: 1.0, activation[i]: -min(case.capacity[i], demand[j])}, upper=0)
        add_subset_cuts(lp, case, demand, activation)
    return Phase(variables, shortfall)


def model(case, integer, formulation="tight"):
    lp = Model()
    active = [lp.variable(cost=1.0, upper=1.0, integer=integer) for _ in case.skus]
    return lp, add_phase(lp, case, active, case.demand, formulation=formulation)


def phase_violations(case, demand, y, shipments, missing, formulation="tight"):
    total_by_sku = shipments.sum(axis=1)
    return {
        "binary_bounds_max_violation": maximum(np.r_[-y, y - 1]),
        "nonnegative_flow_max_violation": maximum(np.r_[-shipments.ravel(), -missing]),
        "category_balance_max_error": maximum(abs(shipments.sum(axis=0) + missing - demand)),
        "incompatible_allocation_max": maximum(abs(shipments[~case.compatible])),
        "sku_capacity_max_excess": maximum(total_by_sku - case.capacity),
        "per_category_shipments_max_excess": maximum((shipments - np.minimum(
            case.capacity[:, None], demand)).ravel()),
        "activation_big_m_max_excess": maximum(total_by_sku - case.big_m(formulation) * y),
        "shortfall_max_excess": maximum(missing - demand),
    }


def check(case, y, shipments, missing, reported, integer, formulation="tight"):
    metrics = phase_violations(case, case.demand, y, shipments, missing, formulation)
    metrics["hard_demand_max_shortfall"] = maximum(missing)
    if integer:
        metrics["integrality_max_distance"] = maximum(abs(y - np.rint(y)))
    if formulation == "strengthened":
        activation_limit = np.minimum(case.capacity[:, None], case.demand) * y[:, None]
        metrics["disaggregated_activation_max_excess"] = maximum((shipments - activation_limit).ravel())
        violations = []
        for size in range(1, len(case.demand) + 1):
            for group in combinations(range(len(case.demand)), size):
                capacities = np.minimum(
                    case.capacity, np.sum(case.compatible[:, group] * case.demand[list(group)], axis=1))
                eligible = capacities > FEAS_TOL
                supplied = 0.0
                minimum = 0
                for capacity in sorted(capacities[eligible], reverse=True):
                    if supplied >= case.demand[list(group)].sum() - FEAS_TOL:
                        break
                    supplied += capacity
                    minimum += 1
                if supplied < case.demand[list(group)].sum() - FEAS_TOL:
                    minimum += 1
                violations.append(minimum - np.sum(y[eligible]))
        metrics["subset_cut_max_excess"] = maximum(violations)
    return verify(metrics, np.sum(y), reported)


def max_delivery(case, y, demand):
    """Independent max flow for a frozen set of active SKUs."""
    g = nx.DiGraph()
    source, sink = "source", "sink"
    g.add_nodes_from([source, sink])
    for j, d in enumerate(demand):
        g.add_edge(("category", j), sink, capacity=float(d))
    for i in np.flatnonzero(y > 0.5):
        sku = ("sku", i)
        g.add_edge(source, sku, capacity=float(case.capacity[i]))
        for j in np.flatnonzero(case.compatible[i]):
            g.add_edge(sku, ("category", j), capacity=float(min(case.capacity[i], demand[j])))
    _, result = nx.maximum_flow(g, source, sink, flow_func=nx.algorithms.flow.edmonds_karp)
    flow = np.zeros(case.compatible.shape)
    for i, j in zip(*np.nonzero(case.compatible)):
        flow[i, j] = result.get(("sku", i), {}).get(("category", j), 0.0)
    return flow, np.maximum(0.0, demand - flow.sum(axis=0))


def greedy(case):
    """Add the SKU that eliminates the most unmet demand after reallocating."""
    selected = np.zeros(len(case.skus))
    remaining = case.demand.copy()
    flow = np.zeros(case.compatible.shape)
    while remaining.sum() > FEAS_TOL:
        options = []
        for i in np.flatnonzero(selected == 0):
            trial = selected.copy()
            trial[i] = 1
            sent, missing = max_delivery(case, trial, case.demand)
            options.append((float(missing.sum()), -case.capacity[i], i, sent, missing))
        if not options:
            break
        _, _, i, best_flow, best_missing = min(options, key=lambda candidate: candidate[:3])
        if best_missing.sum() >= remaining.sum() - FEAS_TOL:
            break
        selected[i], flow, remaining = 1, best_flow, best_missing
    return selected, flow, remaining


def selected_ids(case, y):
    return " ".join(sku for sku, flag in zip(case.skus, y) if flag > 0.5)
