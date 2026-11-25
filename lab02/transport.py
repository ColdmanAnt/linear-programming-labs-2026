"""Capacitated warehouse transport with penalized shortage arcs."""

from dataclasses import dataclass
from math import inf

import numpy as np

from common import Model, SEED, maximum, verify


def generate():
    rng = np.random.default_rng([SEED, 2])
    stock = np.array([40, 38, 36, 32]) + rng.integers(-3, 4, 4)
    demand = np.array([30, 25, 35, 30, 25, 25]) + 5 * rng.integers(-1, 2, 6)
    penalty = np.array([36, 30, 44, 33, 42, 39]) + rng.integers(-2, 3, 6)
    costs = rng.integers(4, 27, (4, 6))
    capacity = rng.integers(8, 23, (4, 6))
    return {
        "variant": 10, "seed": SEED, "generator_salt": 2,
        "warehouses": [{"id": f"W{i}", "stock": int(n)} for i, n in enumerate(stock, 1)],
        "stores": [{"id": f"M{j}", "demand": int(d), "shortage_penalty": int(p)}
                   for j, (d, p) in enumerate(zip(demand, penalty), 1)],
        "routes": [{"warehouse": f"W{i+1}", "store": f"M{j+1}",
                    "unit_cost": int(costs[i, j]), "capacity": int(capacity[i, j])}
                   for i, j in np.ndindex(costs.shape)],
    }


@dataclass
class Transport:
    warehouses: list[str]
    stores: list[str]
    stock: np.ndarray
    demand: np.ndarray
    penalty: np.ndarray
    costs: np.ndarray
    capacity: np.ndarray

    @classmethod
    def load(cls, data):
        warehouses = [w["id"] for w in data["warehouses"]]
        stores = [s["id"] for s in data["stores"]]
        shape = len(warehouses), len(stores)
        costs, capacity = np.zeros(shape), np.zeros(shape)
        for route in data["routes"]:
            index = warehouses.index(route["warehouse"]), stores.index(route["store"])
            costs[index], capacity[index] = route["unit_cost"], route["capacity"]
        return cls(
            warehouses, stores, np.array([w["stock"] for w in data["warehouses"]], dtype=float),
            np.array([s["demand"] for s in data["stores"]], dtype=float),
            np.array([s["shortage_penalty"] for s in data["stores"]], dtype=float), costs, capacity,
        )


@dataclass(frozen=True)
class Arc:
    tail: int
    head: int
    cost: float
    capacity: float
    kind: str


@dataclass
class Network:
    nodes: list[str]
    requirement: np.ndarray
    arcs: list[Arc]


def make_network(case, hard_demand=False):
    nw, nm = case.costs.shape
    nodes = ["S"] + case.warehouses + case.stores
    requirement = np.r_[-np.sum(case.demand), np.zeros(nw), case.demand]
    supply = [Arc(0, i + 1, 0, cap, "supply") for i, cap in enumerate(case.stock)]
    routes = [Arc(i + 1, nw + j + 1, case.costs[i, j], case.capacity[i, j], "route")
              for i, j in np.ndindex(case.costs.shape)]
    short = [Arc(0, nw + j + 1, p, 0 if hard_demand else inf, "shortage")
             for j, p in enumerate(case.penalty)]
    return Network(nodes, requirement, supply + routes + short)


def arc_model(network, integer=False):
    lp = Model()
    balances = [{} for _ in network.nodes]
    for arc in network.arcs:
        column = lp.variable(arc.cost, upper=arc.capacity, integer=integer)
        balances[arc.tail][column] = -1.0
        balances[arc.head][column] = 1.0
    for coefficients, rhs in zip(balances, network.requirement):
        lp.row(coefficients, lower=rhs, upper=rhs)
    return lp


def route_model(case):
    """One decision per complete S-W-M or S-M path."""
    lp = Model()
    routes = np.empty(case.costs.shape, dtype=int)
    for i, j in np.ndindex(routes.shape):
        routes[i, j] = lp.variable(case.costs[i, j], upper=case.capacity[i, j])
    missing = [lp.variable(p) for p in case.penalty]
    for ids, cap in zip(routes, case.stock):
        lp.row(dict.fromkeys(ids, 1.0), upper=cap)
    for j, demand in enumerate(case.demand):
        lp.row(dict.fromkeys([*routes[:, j], missing[j]], 1.0), lower=demand, upper=demand)
    return lp


def unpack(case, x):
    nw, nm = case.costs.shape
    released, routes, missing = np.split(x, [nw, nw + nw * nm])
    return released, routes.reshape(nw, nm), missing


def check(case, x, reported, integer=False):
    released, routes, missing = unpack(case, x)
    node_residual = np.r_[
        np.sum(case.demand) - np.sum(released) - np.sum(missing),
        released - np.sum(routes, axis=1),
        np.sum(routes, axis=0) + missing - case.demand,
    ]
    shortfall_upper = missing - case.demand  # implied by nonnegative shipments and store balances
    violations = {
        "node_balance_max_abs_error": maximum(abs(node_residual)),
        "lower_bound_max_violation": maximum(-x),
        "arc_capacity_max_excess": maximum(np.r_[released - case.stock,
                                                 (routes - case.capacity).ravel()]),
        "shortage_max_excess": maximum(shortfall_upper),
    }
    if integer:
        violations["integrality_max_distance"] = maximum(abs(x - np.rint(x)))
    cost = np.sum(routes * case.costs) + case.penalty @ missing
    return verify(violations, cost, reported), node_residual


def greedy(case):
    """Fill the best net saving against the store's shortage penalty first."""
    stock, need = case.stock.copy(), case.demand.copy()
    routes = np.zeros(case.costs.shape)
    savings = case.penalty - case.costs
    pairs = sorted(np.ndindex(routes.shape), key=lambda pair: (-savings[pair], pair))
    for i, j in pairs:
        if savings[i, j] > 0:
            sent = min(stock[i], need[j], case.capacity[i, j])
            routes[i, j] = sent
            stock[i] -= sent
            need[j] -= sent
    objective = np.sum(routes * case.costs) + case.penalty @ need
    return np.r_[routes.sum(axis=1), routes.ravel(), need], float(objective)
