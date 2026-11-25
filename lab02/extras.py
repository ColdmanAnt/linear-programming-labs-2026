"""Network formulation comparison and an independently verified explicit dual."""

from dataclasses import replace
from math import inf, isfinite
from statistics import median

import numpy as np

from common import FEAS_TOL, Model, maximum, require_optimal, solve, verify, write_csv, write_json
from lab02 import transport


def compare_models(case, network, primal, out):
    integer_model = transport.arc_model(network, integer=True)
    integer = require_optimal(solve(integer_model, out / "integer_trips.log", method="choose"))
    checks, _ = transport.check(case, integer.x, integer.objective, integer=True)
    if abs(integer.objective - primal.objective) > FEAS_TOL:
        raise AssertionError("Unexpected objective separation for an integral network")
    write_csv(out / "integer_trips.csv", [{
        "from": network.nodes[arc.tail], "to": network.nodes[arc.head], "kind": arc.kind,
        "lp_flow": p, "integer_flow": m,
    } for arc, p, m in zip(network.arcs, primal.x, integer.x)])
    write_json(out / "integer_verification.json", {
        **checks, "lp_objective": primal.objective, "milp_objective": integer.objective,
        "branch_and_bound_nodes": integer.nodes, "mip_gap": integer.mip_gap,
    })
    stats = []
    for name, lp in [("node_arc", transport.arc_model(network)), ("route_path", transport.route_model(case))]:
        logged = require_optimal(solve(lp, out / f"{name}.log"))
        runs = [require_optimal(solve(lp)) for _ in range(7)]
        if max(abs(value.objective - primal.objective) for value in runs + [logged]) > FEAS_TOL:
            raise AssertionError("The node–arc and path models disagree")
        if name == "route_path":
            routes = logged.x[:case.costs.size].reshape(case.costs.shape)
            as_arcs = np.r_[routes.sum(axis=1), logged.x]
            transport.check(case, as_arcs, logged.objective)
        stats.append({
            "formulation": name, "columns": len(lp.columns), "rows": len(lp.rows),
            "nonzero_coefficients": sum(sum(v != 0 for v in row.values()) for row, _, _ in lp.rows),
            "objective": logged.objective, "simplex_iterations": logged.simplex_iterations,
            "median_solve_ms": 1000 * median(x.seconds for x in runs), "repeats": len(runs),
        })
    write_csv(out / "network_formulations.csv", stats)


def dual_experiment(case, network, primal, out):
    dual = Model()
    for i, b in enumerate(network.requirement):
        dual.variable(cost=-b, lower=0 if i == 0 else -inf, upper=0 if i == 0 else inf)
    caps = {}
    for k, arc in enumerate(network.arcs):
        if isfinite(arc.capacity):
            caps[k] = dual.variable(cost=arc.capacity)
        coefficients = {arc.tail: -1., arc.head: 1.}
        if k in caps:
            coefficients[caps[k]] = -1.
        dual.row(coefficients, upper=arc.cost)
    answer = require_optimal(solve(dual, out / "explicit_dual.log"))
    pi = answer.x[:len(network.nodes)]
    lam = np.array([answer.x[caps[k]] if k in caps else 0.0 for k in range(len(network.arcs))])
    margin = np.array([a.cost - pi[a.head] + pi[a.tail] for a in network.arcs]) + lam
    complementary_cap = np.array([lam[k] * (network.arcs[k].capacity - primal.x[k]) for k in caps])
    dual_value = network.requirement @ pi - sum(network.arcs[k].capacity * lam[k] for k in caps)
    proof = verify({
        "dual_arc_inequalities_max_excess": maximum(-margin),
        "nonnegative_multipliers_max_violation": maximum(-lam),
        "anchor_abs_error": abs(pi[0]),
        "arc_complementarity_max_error": maximum(abs(primal.x * margin)),
        "capacity_complementarity_max_error": maximum(abs(complementary_cap)),
    }, dual_value, -answer.objective)
    if abs(primal.objective - dual_value) > FEAS_TOL:
        raise AssertionError("Primal and explicit dual objectives do not agree")
    write_json(out / "duality_verification.json", {
        **proof, "primal_objective": primal.objective, "dual_objective": float(dual_value),
        "absolute_duality_gap": abs(primal.objective - dual_value),
    })
    normalized = primal.row_dual - primal.row_dual[0]
    write_csv(out / "node_potentials.csv", [{
        "node": tag, "balance_rhs": b, "explicit_potential": p, "primal_solver_potential": n,
    } for tag, b, p, n in zip(network.nodes, network.requirement, pi, normalized)])
    write_csv(out / "capacity_prices.csv", [{
        "from": network.nodes[arc.tail], "to": network.nodes[arc.head], "kind": arc.kind,
        "flow": primal.x[k], "capacity": arc.capacity, "upper_bound_price": -lam[k],
        "dual_arc_slack": margin[k],
    } for k, arc in enumerate(network.arcs)])

    # Widen the physical route with the largest local saving.
    nw, nm = case.costs.shape
    physical = lam[nw:nw + nw * nm].reshape(nw, nm)
    i, j = np.unravel_index(np.argmax(physical), physical.shape)
    changed_capacity = case.capacity.copy()
    increase = 0.25
    changed_capacity[i, j] += increase
    changed = replace(case, capacity=changed_capacity)
    new = require_optimal(solve(transport.arc_model(transport.make_network(changed)),
                                out / "wider_route.log"))
    transport.check(changed, new.x, new.objective)
    write_csv(out / "capacity_perturbation.csv", [{
        "from": case.warehouses[i], "to": case.stores[j], "extra_capacity_crates": increase,
        "dual_change": -physical[i, j] * increase, "actual_change": new.objective - primal.objective,
    }])
