"""Solve the sheet-cutting variant and retain each numerical deliverable."""

import numpy as np

from common import cli, palette, read_json, require_optimal, solve, write_csv, write_json
from lab01 import cutting, extras


def plot(case, plans, out):
    plt = palette()
    fig, (stocks, pieces) = plt.subplots(1, 2, figsize=(9, 3.75), layout="constrained")
    positions = np.arange(len(case.stock))
    for offset, (name, label, color) in enumerate([
        ("base", "Базовый", "#246a82"), ("shortage", "Дефицитный", "#cf733b"),
    ]):
        used, available = plans[name]
        at = positions + (offset - 0.5) * 0.32
        stocks.bar(at, available, width=0.29, alpha=0.20, color=color)
        stocks.bar(at, used, width=0.29, color=color, label=label)
    stocks.set_xticks(positions, case.stock_names)
    stocks.set_ylabel("Листов, эквивалент")
    stocks.set_title("Расход и лимит листов")
    stocks.text(0.02, -0.2, "Светлая часть столбца показывает резерв.", transform=stocks.transAxes)
    stocks.grid(axis="y")
    stocks.legend(frameon=False)
    pieces.bar(case.order_names, case.demand, color="#386a53")
    pieces.set_title("Выполненный заказ")
    pieces.set_ylabel("Полос, шт.")
    pieces.grid(axis="y")
    fig.savefig(out / "plan.png", bbox_inches="tight")
    plt.close(fig)


def run(data_path, out):
    case = cutting.Cutting.load(read_json(data_path))
    out.mkdir(parents=True, exist_ok=True)
    base = require_optimal(solve(cutting.model(case.patterns, case.demand, case.stock), out / "base.log"))
    stock_duals = base.row_dual[len(case.demand):]
    scarce = int(np.argmin(np.round(stock_duals, 7)))
    shortage = case.stock.copy()
    shortage[scarce] *= 0.8
    stress = case.stock.copy()
    stress[-2:] *= 0.5
    inputs = {"base": case.stock, "shortage": shortage, "stress": stress}
    scenario_results = {"base": base}
    for name, stock in list(inputs.items())[1:]:
        scenario_results[name] = solve(cutting.model(case.patterns, case.demand, stock),
                                       out / f"{name}.log")

    scenarios, pattern_rows, stock_rows, demand_rows, checks = [], [], [], [], []
    plans = {}
    for name, result in scenario_results.items():
        stock = inputs[name]
        projected = base.objective + float(stock_duals @ (stock - case.stock))
        produced = sheets = None
        if result.x is not None:
            checks.append({"scenario": name, **cutting.check(case, case.patterns, result.x,
                                                           stock, result.objective)})
            produced, sheets = cutting.quantities(case, case.patterns, result.x)
            plans[name] = (sheets, stock)
            for index, (pattern, value) in enumerate(zip(case.patterns, result.x)):
                pattern_rows.append({
                    "scenario": name, "pattern": cutting.pattern_id(index),
                    "sheet": case.stock_names[pattern.stock], "trim_cm_per_sheet": pattern.trim,
                    **dict(zip(case.order_names, pattern.counts)), "sheets": value,
                    "trim_cm_total": pattern.trim * value, "reduced_cost_cm": result.col_dual[index],
                })
        scenarios.append({
            "scenario": name, "status": result.status, "trim_cm": result.objective,
            "change_cm": None if result.objective is None else result.objective - base.objective,
            "dual_linear_forecast_cm": projected, "material_limit_cm": case.sheet_widths @ stock,
            "ordered_width_cm": case.order_widths @ case.demand,
            "active_patterns": None if result.x is None else int(np.sum(result.x > 1e-7)),
            "simplex_iterations": result.simplex_iterations, "solve_ms": 1000 * result.seconds,
        })
        for k, limit in enumerate(stock):
            used = None if sheets is None else sheets[k]
            stock_rows.append({
                "scenario": name, "sheet": case.stock_names[k], "width_cm": case.sheet_widths[k],
                "stock": limit, "used": used, "remaining": None if used is None else limit - used,
                "marginal_trim_cm_per_sheet": None if result.x is None else result.row_dual[len(case.demand) + k],
            })
        for i, demand in enumerate(case.demand):
            demand_rows.append({
                "scenario": name, "order": case.order_names[i], "width_cm": case.order_widths[i],
                "demand": demand, "produced": None if produced is None else produced[i],
                "marginal_trim_cm_per_strip": None if produced is None else result.row_dual[i],
            })
    write_csv(out / "scenarios.csv", scenarios)
    write_csv(out / "solution.csv", pattern_rows)
    write_csv(out / "stock_usage.csv", stock_rows)
    write_csv(out / "order_fulfillment.csv", demand_rows)
    write_csv(out / "verification.csv", checks)
    if {"base", "shortage"}.issubset(plans):
        plot(case, plans, out)
    extras.run(case, base, stress, out / "extras")
    print("Lab 01:", ", ".join(f"{r['scenario']}={r['status']}" for r in scenarios))


if __name__ == "__main__":
    args = cli(__file__, "Sheet cutting LP, variant 10")
    if args.generate:
        write_json(args.data, cutting.generate())
    run(args.data, args.out)
