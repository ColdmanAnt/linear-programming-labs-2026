"""Solve, check, and compare weekly assortment plans."""

from dataclasses import replace
from time import perf_counter

import numpy as np

from common import FEAS_TOL, cli, palette, read_json, require_optimal, solve, write_csv, write_json
from lab03 import assortment, budget, extras


def plot(case, scenarios, selections, out):
    plt = palette()
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 4.2),
                                     gridspec_kw={"width_ratios": [1, 1.25]},
                                     layout="constrained")
    labels = ["Базовый", "Дефицитный", "Стрессовый"]
    positions = np.arange(len(case.categories))
    colors = ["#29697c", "#669373", "#c3744e"]
    for i, (scenario, label, color) in enumerate(zip(scenarios, labels, colors)):
        left.bar(positions + (i - 1) * 0.24, scenario.demand, width=0.23, color=color, label=label)
    left.set_xticks(positions, case.categories)
    left.set(title="Покрытый спрос", ylabel="Единиц в неделю",
             ylim=(0, max(np.max(s.demand) for s in scenarios) * 1.25))
    left.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    left.grid(axis="y")

    values = np.vstack(selections)
    right.imshow(values, cmap=plt.matplotlib.colors.ListedColormap(["#eef3f1", "#29697c"]),
                 vmin=0, vmax=1, aspect="auto")
    right.set_xticks(np.arange(len(case.skus)), case.skus, rotation=90, fontsize=8)
    right.set_yticks(np.arange(len(labels)), labels)
    right.set_title("Выбранные позиции")
    right.set_xticks(np.arange(len(case.skus)) - 0.5, minor=True)
    right.set_yticks(np.arange(len(labels)) - 0.5, minor=True)
    right.grid(which="minor", color="white", linewidth=1.2, alpha=1)
    right.tick_params(which="minor", bottom=False, left=False)
    for i, j in np.ndindex(values.shape):
        if values[i, j] > 0.5:
            right.text(j, i, "●", ha="center", va="center", fontsize=6, color="white")
    fig.savefig(out / "assortment.png")
    plt.close(fig)


def export_plan(case, method, scenario, y, volume, use, allocations, coverage):
    for i, sku in enumerate(case.skus):
        use.append({
            "scenario": scenario, "method": method, "sku": sku, "activation": y[i],
            "category_ids": " ".join(np.array(case.categories)[case.compatible[i]]),
            "capacity_per_week": case.capacity[i], "assigned_per_week": volume[i].sum(),
            "fractional": abs(y[i] - np.rint(y[i])) > FEAS_TOL,
        })
    for i, j in zip(*np.nonzero(case.compatible)):
        allocations.append({
            "scenario": scenario, "method": method, "sku": case.skus[i],
            "category": case.categories[j], "units": volume[i, j],
        })
    for j, category in enumerate(case.categories):
        coverage.append({
            "scenario": scenario, "method": method, "category": category, "demand": case.demand[j],
            "fulfilled": volume[:, j].sum(),
        })


def run(data_path, out):
    case = assortment.Assortment.load(read_json(data_path))
    out.mkdir(parents=True, exist_ok=True)
    cases = {
        "base": case,
        "shortage": replace(case, demand=np.ceil(case.demand * [1, 1.28, 1, 1, 1.20, 1])),
        "stress": replace(case, demand=np.ceil(case.demand * [1.30, 1.35, 1.25, 1.40, 1.25, 1.45]),
                          capacity=np.floor(case.capacity * 0.85)),
    }
    summary, sku_rows, allocations, coverage, verification, greedy, selections = [], [], [], [], [], [], []
    for name, scenario in cases.items():
        mip_model, stage = assortment.model(scenario, integer=True)
        mip = require_optimal(solve(mip_model, out / f"{name}_milp.log", method="choose", time_limit=10))
        y, volume, check = extras.evaluate(scenario, mip, stage, True)
        selections.append(y)
        verification.append({"scenario": name, "method": "milp", **check})
        export_plan(scenario, "milp", name, y, volume, sku_rows, allocations, coverage)

        lp_model, stage = assortment.model(scenario, integer=False)
        relax = require_optimal(solve(lp_model, out / f"{name}_relaxation.log"))
        fractional, relaxed_volume, check = extras.evaluate(scenario, relax, stage, False)
        verification.append({"scenario": name, "method": "lp", **check})
        export_plan(scenario, "lp", name, fractional, relaxed_volume, sku_rows, allocations, coverage)

        start = perf_counter()
        heuristic, g_volume, missing = assortment.greedy(scenario)
        greedy_seconds = perf_counter() - start
        g_check = assortment.check(scenario, heuristic, g_volume, missing, heuristic.sum(), True)
        verification.append({"scenario": name, "method": "greedy", **g_check})
        export_plan(scenario, "greedy", name, heuristic, g_volume, sku_rows, allocations, coverage)
        greedy.append({
            "scenario": name, "optimum": mip.objective, "greedy_skus": heuristic.sum(),
            "extra_skus": heuristic.sum() - mip.objective,
            "greedy_gap_percent": 100 * (heuristic.sum() / mip.objective - 1),
            "highs_ms": 1000 * mip.seconds, "greedy_ms": 1000 * greedy_seconds,
            "greedy_selected": assortment.selected_ids(scenario, heuristic),
        })
        summary.append({
            "scenario": name, "status": mip.status, "lp_status": relax.status,
            "demand_per_week": scenario.demand.sum(), "available_per_week": scenario.capacity.sum(),
            "lp_bound": relax.objective, "milp_skus": int(round(mip.objective)),
            "integrality_gap_percent": 100 * (1 - relax.objective / mip.objective),
            "milp_dual_bound": mip.bound, "mip_gap_percent": 100 * mip.mip_gap,
            "milp_nodes": mip.nodes, "mip_ms": 1000 * mip.seconds,
            "lp_fractional_skus": int(np.sum(abs(fractional - np.rint(fractional)) > FEAS_TOL)),
            "selected": assortment.selected_ids(scenario, y),
        })
    write_csv(out / "scenarios.csv", summary)
    write_csv(out / "solution.csv", sku_rows)
    write_csv(out / "allocations.csv", allocations)
    write_csv(out / "coverage.csv", coverage)
    write_csv(out / "verification.csv", verification)
    write_csv(out / "greedy.csv", greedy)
    plot(case, list(cases.values()), selections, out)

    extra = out / "extras"
    extra.mkdir(exist_ok=True)
    extras.compare_formulations(case, extra)
    extras.scaling(extra)
    extras.stochastic(case, extra)
    budget.frontier(case, extra)
    budget.report(case, 6, False, extra)
    print("Lab 03:", ", ".join(f"{r['scenario']}={r['milp_skus']} SKU" for r in summary))


if __name__ == "__main__":
    args = cli(__file__, "Minimum assortment MILP, variant 10")
    if args.generate:
        write_json(args.data, assortment.generate())
    run(args.data, args.out)
