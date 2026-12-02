"""Formulation, scaling, and stochastic assortment experiments."""

from dataclasses import replace
from statistics import median

import numpy as np

from common import FEAS_TOL, Model, maximum, palette, require_optimal, solve, verify, write_csv, write_json
from lab03 import assortment


def evaluate(case, result, phase, integer, formulation="tight"):
    y = result.x[:len(case.skus)]
    allocated, missing = phase.decode(result.x)
    check = assortment.check(case, y, allocated, missing, result.objective, integer, formulation)
    return y, allocated, check


def compare_formulations(case, out):
    rows, relaxations, checks = [], [], []
    for formulation in assortment.FORMS:
        lp, flow = assortment.model(case, integer=False, formulation=formulation)
        relaxed = require_optimal(solve(lp, out / f"{formulation}_lp.log"))
        y_lp, _, lp_check = evaluate(case, relaxed, flow, False, formulation)
        mip, flow = assortment.model(case, integer=True, formulation=formulation)
        integer = require_optimal(solve(mip, out / f"{formulation}_mip.log", method="choose", time_limit=10))
        y_mip, _, mip_check = evaluate(case, integer, flow, True, formulation)
        rows.append({
            "formulation": formulation, "variables": len(lp.columns), "constraints": len(lp.rows),
            "lp_bound": relaxed.objective, "milp_objective": integer.objective,
            "integrality_gap_percent": 100 * (1 - relaxed.objective / integer.objective),
            "lp_ms": 1000 * relaxed.seconds, "milp_ms": 1000 * integer.seconds,
            "milp_nodes": integer.nodes, "milp_dual_bound": integer.bound,
            "milp_final_gap_percent": 100 * integer.mip_gap,
            "milp_selected": assortment.selected_ids(case, y_mip),
        })
        relaxations.extend({"formulation": formulation, "sku": sku, "activation_lp": yr,
                            "activation_milp": yi}
                           for sku, yr, yi in zip(case.skus, y_lp, y_mip))
        checks.extend([{"formulation": formulation, "method": "lp", **lp_check},
                       {"formulation": formulation, "method": "milp", **mip_check}])
    bounds = {row["formulation"]: row["lp_bound"] for row in rows}
    if (len({round(row["milp_objective"]) for row in rows}) != 1
            or bounds["loose"] > bounds["tight"] + FEAS_TOL
            or bounds["tight"] > bounds["strengthened"] + FEAS_TOL):
        raise AssertionError("Unexpected order of equivalent MILPs and their LP bounds")
    write_csv(out / "formulations.csv", rows)
    write_csv(out / "formulation_activations.csv", relaxations)
    fields = list(dict.fromkeys(key for row in checks for key in row))
    write_csv(out / "formulation_verification.csv", [{key: row.get(key) for key in fields} for row in checks])


def scaling(out):
    trials, seconds = 3, 2.0
    summary, trial_rows, data_rows = [], [], []
    for size in [10, 20, 40, 80]:
        case = assortment.Assortment.load(assortment.generate(size))
        nominal = case.demand
        _, unmet = assortment.max_delivery(case, np.ones(size), nominal)
        case = replace(case, demand=np.rint(nominal - unmet))
        data_rows.extend({"skus": size, "category": tag, "nominal_demand": original,
                          "demand_used": feasible, "adjustment": feasible - original}
                         for tag, original, feasible in zip(case.categories, nominal, case.demand))
        lp, phase = assortment.model(case, integer=False)
        relaxed = require_optimal(solve(lp))
        evaluate(case, relaxed, phase, False)
        mip, phase = assortment.model(case, integer=True)
        logged = solve(mip, out / f"scale_{size}.log", method="choose", time_limit=seconds)
        if logged.x is not None:
            evaluate(case, logged, phase, True)
        results = []
        for trial in range(trials):
            result = solve(mip, method="choose", time_limit=seconds)
            if result.x is not None:
                evaluate(case, result, phase, True)
            trial_rows.append({
                "skus": size, "trial": trial + 1, "status": result.status,
                "incumbent": result.objective, "dual_bound": result.bound, "mip_gap": result.mip_gap,
                "solve_ms": 1000 * result.seconds, "nodes": result.nodes,
            })
            results.append(result)
        feasible = [r for r in results if r.objective is not None]
        chosen = min(feasible, key=lambda r: (r.objective, r.mip_gap)) if feasible else results[0]
        summary.append({
            "skus": size, "variables": len(lp.columns), "rows": len(lp.rows),
            "total_demand": case.demand.sum(), "lp_bound": relaxed.objective,
            "status_of_best_result": chosen.status, "incumbent": chosen.objective,
            "dual_bound": chosen.bound, "nodes": chosen.nodes,
            "incumbent_to_lp_gap_percent": None if chosen.x is None
            else 100 * (1 - relaxed.objective / chosen.objective),
            "mip_final_gap_percent": None if chosen.mip_gap is None else 100 * chosen.mip_gap,
            "median_ms": 1000 * median(r.seconds for r in results), "time_limit_seconds": seconds,
            "repeats": trials,
        })
    write_csv(out / "scaling.csv", summary)
    write_csv(out / "scaling_trials.csv", trial_rows)
    write_csv(out / "scaling_demand.csv", data_rows)
    plt = palette()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    sizes = [r["skus"] for r in summary]
    axes[0].plot(sizes, [r["median_ms"] for r in summary], "o-", color="#246a82")
    axes[0].set(title="Время решения MILP", ylabel="Медиана, мс", ylim=(0, None))
    axes[1].plot(sizes, [r["incumbent_to_lp_gap_percent"] for r in summary], "o-",
                 label="Между планом и ЛП", color="#cf733b")
    axes[1].plot(sizes, [r["mip_final_gap_percent"] for r in summary], "s--",
                 label="Итоговый зазор ветвления", color="#386a53")
    axes[1].set(title="Два вида зазора", ylabel="Зазор, %")
    axes[1].legend(frameon=False, fontsize=9)
    for axis in axes:
        axis.set_xlabel("Число SKU")
        axis.set_xticks(sizes)
        axis.grid(axis="y")
    fig.savefig(out / "scaling.png")
    plt.close(fig)


def recourse_model(case, demands, probabilities, penalty):
    lp = Model()
    active = [lp.variable(cost=1.0, upper=1.0, integer=True) for _ in case.skus]
    phases = [assortment.add_phase(lp, case, active, d, penalty=penalty, probability=p)
              for d, p in zip(demands, probabilities)]
    return lp, phases


def recourse_solution(case, demands, probabilities, penalty, log):
    lp, phases = recourse_model(case, demands, probabilities, penalty)
    result = require_optimal(solve(lp, log, method="choose", time_limit=20))
    y = result.x[:len(case.skus)]
    metrics = {"integrality_max_distance": maximum(abs(y - np.rint(y)))}
    shortages = []
    for demand, phase in zip(demands, phases):
        shipped, missing = phase.decode(result.x)
        for name, error in assortment.phase_violations(case, demand, y, shipped, missing).items():
            metrics[name] = max(metrics.get(name, 0.0), error)
        shortages.append(np.sum(missing))
    value = y.sum() + penalty * np.dot(probabilities, shortages)
    return y, result.objective, verify(metrics, value, result.objective)


def stochastic(case, out):
    probabilities = np.array([0.25, 0.50, 0.25])
    penalty = 0.23
    demands = np.vstack([
        np.rint(case.demand * [0.75, 0.80, 0.86, 0.72, 0.80, 0.78]),
        case.demand,
        np.ceil(case.demand * [1.20, 1.60, 1.15, 1.50, 1.20, 1.48]),
    ])
    names = ["low", "base", "high"]
    two_stage, objective, proof = recourse_solution(
        case, demands, probabilities, penalty, out / "stochastic.log")
    mean_demand = probabilities @ demands
    expected, mean_value, ev_check = recourse_solution(
        case, [mean_demand], [1.0], penalty, out / "stochastic_mean_demand.log")
    policies = {"two_stage": two_stage, "expected_demand": expected}
    checks = {"two_stage": proof, "expected_demand": ev_check}
    scenario_optima = []
    for name, demand in zip(names, demands):
        y, value, check = recourse_solution(case, [demand], [1.0], penalty, out / f"stochastic_{name}.log")
        policies[f"only_{name}"] = y
        checks[f"only_{name}"] = check
        scenario_optima.append(value)
    recourse_rows, summary = [], []
    for name, y in policies.items():
        shortages = []
        for scenario, probability, demand in zip(names, probabilities, demands):
            shipment, missing = assortment.max_delivery(case, y, demand)
            violations = assortment.phase_violations(case, demand, y, shipment, missing)
            if max(violations.values()) > FEAS_TOL:
                raise AssertionError("Max-flow evaluation failed feasibility")
            shortages.append(missing.sum())
            for j, cat in enumerate(case.categories):
                recourse_rows.append({
                    "policy": name, "scenario": scenario, "probability": probability,
                    "category": cat, "demand": demand[j], "fulfilled": shipment[:, j].sum(),
                    "missing": missing[j],
                })
        expected_shortage = probabilities @ shortages
        summary.append({
            "policy": name, "skus": int(round(y.sum())), "selected": assortment.selected_ids(case, y),
            "shortage_low": shortages[0], "shortage_base": shortages[1], "shortage_high": shortages[2],
            "expected_shortage": expected_shortage,
            "expected_objective": y.sum() + penalty * expected_shortage,
        })
    rp, eev = (row["expected_objective"] for row in summary[:2])
    wait_and_see = probabilities @ scenario_optima
    if abs(rp - objective) > FEAS_TOL or rp > eev + FEAS_TOL or wait_and_see > rp + FEAS_TOL:
        raise AssertionError("Inconsistent stochastic objectives")
    write_csv(out / "stochastic_policies.csv", summary)
    write_csv(out / "stochastic_recourse.csv", recourse_rows)
    write_csv(out / "stochastic_wait_and_see.csv", [{
        "scenario": name, "probability": probability, "scenario_optimum": optimum,
        "chosen": assortment.selected_ids(case, policies[f"only_{name}"]),
    } for name, probability, optimum in zip(names, probabilities, scenario_optima)])
    write_json(out / "stochastic_verification.json", {
        "penalty_sku_equivalent_per_short_unit": penalty,
        "two_stage_objective": float(rp), "wait_and_see_objective": float(wait_and_see),
        "mean_demand_model_objective": mean_value, "mean_demand_policy_expected_objective": float(eev),
        "value_of_stochastic_solution": float(eev - rp),
        "expected_value_of_perfect_information": float(rp - wait_and_see), "checks": checks,
    })
