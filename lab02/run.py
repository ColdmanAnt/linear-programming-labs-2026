"""Solve the transport lab, perform the route shocks and export the checks."""

from dataclasses import replace
from math import isfinite
from time import perf_counter

import numpy as np

from common import FEAS_TOL, cli, read_json, require_optimal, solve, write_csv, write_json
from lab02 import extras, figures, transport


def run(data_path, out):
    case = transport.Transport.load(read_json(data_path))
    out.mkdir(parents=True, exist_ok=True)
    network = transport.make_network(case)
    base = require_optimal(solve(transport.arc_model(network), out / "base.log"))
    _, baseline, _ = transport.unpack(case, base.x)
    i, j = max(np.ndindex(baseline.shape),
               key=lambda pos: (baseline[pos], baseline[pos] / case.capacity[pos]
                                if case.capacity[pos] > 0 else 0))
    route_id = case.warehouses[i] + "–" + case.stores[j]
    blockage, congestion = case.capacity.copy(), case.capacity.copy()
    blockage[i, j], congestion[i, j] = 0, case.capacity[i, j] * 0.5
    cases = {
        "base": case, "arc_failure": replace(case, capacity=blockage),
        "demand_120": replace(case, demand=case.demand * 1.2),
        "arc_congestion": replace(case, capacity=congestion),
    }
    arc_rows, node_rows, scenarios, stores, checks, heuristics = [], [], [], [], [], []
    for name, scenario in cases.items():
        current = transport.make_network(scenario)
        result = base if name == "base" else require_optimal(solve(
            transport.arc_model(current), out / f"{name}.log"))
        metrics, residual = transport.check(scenario, result.x, result.objective)
        checks.append({"scenario": name, "method": "highs", **metrics})
        _, routes, missing = transport.unpack(scenario, result.x)
        start = perf_counter()
        g_flow, g_objective = transport.greedy(scenario)
        g_time = perf_counter() - start
        g_check, _ = transport.check(scenario, g_flow, g_objective)
        checks.append({"scenario": name, "method": "greedy", **g_check})
        _, g_routes, g_short = transport.unpack(scenario, g_flow)
        heuristics.append({
            "scenario": name, "optimum": result.objective, "greedy_objective": g_objective,
            "excess_cost": g_objective - result.objective,
            "relative_excess_percent": 100 * (g_objective - result.objective) / result.objective,
            "highs_shortage": float(np.sum(missing)), "greedy_shortage": float(np.sum(g_short)),
            "highs_ms": result.seconds * 1000, "greedy_ms": g_time * 1000,
        })
        scenarios.append({
            "scenario": name, "status": result.status, "demand_crates": np.sum(scenario.demand),
            "delivered_crates": np.sum(routes), "shortage_crates": np.sum(missing),
            "shipping_cost": np.sum(routes * scenario.costs), "shortage_cost": scenario.penalty @ missing,
            "objective": result.objective, "change_from_base": result.objective - base.objective,
            "monitored_route": route_id, "route_capacity": scenario.capacity[i, j],
            "route_flow": routes[i, j], "simplex_iterations": result.simplex_iterations,
        })
        for k, arc in enumerate(current.arcs):
            flow = result.x[k]
            tight = isfinite(arc.capacity) and abs(flow - arc.capacity) <= FEAS_TOL
            arc_rows.append({
                "scenario": name, "kind": arc.kind, "tail": current.nodes[arc.tail],
                "head": current.nodes[arc.head], "flow_crates": flow, "capacity_crates": arc.capacity,
                "unit_cost": arc.cost, "arc_cost": flow * arc.cost, "at_capacity": tight,
                "capacity_marginal": min(0.0, result.col_dual[k]) if tight and arc.capacity > 0 else None,
                "greedy_flow_crates": g_flow[k],
            })
        for tag, b, res, price in zip(current.nodes, current.requirement, residual, result.row_dual):
            node_rows.append({"scenario": name, "node": tag, "required_net_inflow": b,
                              "net_inflow": b + res, "residual": res,
                              "potential_from_source": price - result.row_dual[0]})
        for k, tag in enumerate(case.stores):
            stores.append({
                "scenario": name, "store": tag, "demand_crates": scenario.demand[k],
                "received_crates": np.sum(routes[:, k]), "shortage_crates": missing[k],
                "penalty_per_crate": scenario.penalty[k], "greedy_receipts": np.sum(g_routes[:, k]),
                "greedy_shortage": g_short[k],
            })

    strict = solve(transport.arc_model(transport.make_network(case, hard_demand=True)),
                   out / "strict_service.log")
    write_json(out / "strict_service.json", {
        "status": strict.status, "total_demand_crates": float(np.sum(case.demand)),
        "total_supply_crates": float(np.sum(case.stock)),
        "shortage_lower_bound_crates": max(0.0, float(np.sum(case.demand) - np.sum(case.stock))),
    })
    write_csv(out / "scenarios.csv", scenarios)
    write_csv(out / "solution.csv", arc_rows)
    write_csv(out / "node_balances.csv", node_rows)
    write_csv(out / "store_service.csv", stores)
    write_csv(out / "verification.csv", checks)
    write_csv(out / "greedy.csv", heuristics)
    extras_out = out / "extras"
    extras_out.mkdir(exist_ok=True)
    extras.compare_models(case, network, base, extras_out)
    extras.dual_experiment(case, network, base, extras_out)
    figures.network(case, base.x, out)
    figures.animation(case, extras_out)
    print("Lab 02:", ", ".join(f"{r['scenario']}={r['status']}" for r in scenarios))


if __name__ == "__main__":
    args = cli(__file__, "Transport LP with penalized shortage, variant 10")
    if args.generate:
        write_json(args.data, transport.generate())
    run(args.data, args.out)
