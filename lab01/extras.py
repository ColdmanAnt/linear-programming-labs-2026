"""Computations for the starred extensions of the sheet-cutting lab."""

from fractions import Fraction
from math import inf
from statistics import median

import highspy
import numpy as np

from common import FEAS_TOL, Model, SEED, palette, require_optimal, solve, write_csv, write_json
from lab01 import cutting
from lab01.simplex import simplex


def elastic_filter(case, stress, out):
    lp = cutting.model(case.patterns, case.demand, stress, elastic_costs=case.sheet_widths)
    result = require_optimal(solve(lp, out / "elastic.log"))
    plan, extra = np.split(result.x, [len(case.patterns)])
    _, sheets = cutting.quantities(case, case.patterns, plan)
    check = cutting.check(case, case.patterns, plan, stress, result.objective, extra)
    write_csv(out / "elastic_stock.csv", [{
        "sheet": label, "stress_stock": stress[k], "extra_sheets": extra[k],
        "repaired_stock": stress[k] + extra[k], "used_sheets": sheets[k],
        "extra_width_cm": case.sheet_widths[k] * extra[k],
    } for k, label in enumerate(case.stock_names)])
    write_csv(out / "elastic_plan.csv", [{
        "pattern": cutting.pattern_id(i), "sheet": case.stock_names[p.stock],
        **dict(zip(case.order_names, p.counts)), "sheets": value,
    } for i, (p, value) in enumerate(zip(case.patterns, plan)) if value > FEAS_TOL])
    write_json(out / "elastic_verification.json", {
        **check,
        "width_deficit_lower_bound_cm": max(0.0, float(case.order_widths @ case.demand
                                                       - case.sheet_widths @ stress)),
    })


def one_parameter_range(constant, slope):
    """Intersect the scalar intervals on which constant + slope * delta >= 0."""
    low, high = -inf, inf
    constant = np.maximum(constant, 0.0)
    for value, rate in zip(constant, slope):
        if rate > 1e-9:
            low = max(low, -value / rate)
        if rate < -1e-9:
            high = min(high, -value / rate)
    return low, high


def sensitivity(case, baseline, out):
    n = len(case.patterns)
    nd, ns = len(case.demand), len(case.stock)
    rhs = np.r_[case.demand, case.stock]
    cost = np.r_[[p.trim for p in case.patterns], np.zeros(ns)]
    matrix = np.zeros((nd + ns, n + ns))
    for j, pattern in enumerate(case.patterns):
        matrix[:nd, j] = pattern.counts
        matrix[nd + pattern.stock, j] = 1.0
    matrix[nd:, n:] = np.eye(ns)

    status, indices = baseline.solver.getBasicVariables()
    if status != highspy.HighsStatus.kOk or any(-nd <= i < 0 for i in indices):
        raise RuntimeError("Expected an invertible cutting basis without fixed order slacks")
    basic = [int(i) if i >= 0 else n + (-int(i) - 1 - nd) for i in indices]
    nonbasic = [j for j in range(n + ns) if j not in basic]
    inverse = np.linalg.inv(matrix[:, basic])
    basic_values = inverse @ rhs
    prices = cost[basic] @ inverse
    reduction = cost[nonbasic] - prices @ matrix[:, nonbasic]
    direction = inverse @ matrix[:, nonbasic]
    if (np.min(reduction) < -FEAS_TOL or np.min(basic_values) < -FEAS_TOL
            or not np.allclose(prices, baseline.row_dual, rtol=0, atol=FEAS_TOL)):
        raise AssertionError("The reconstructed basis fails primal or dual feasibility")

    ranges = []
    for j, original in enumerate(cost[:n]):
        if j in basic:
            low, high = one_parameter_range(reduction, -direction[basic.index(j), :])
        else:
            low, high = -max(0.0, reduction[nonbasic.index(j)]), inf
        ranges.append({"pattern": cutting.pattern_id(j), "current": original,
                       "from": original + low, "to": original + high, "basic": j in basic,
                       "value": baseline.x[j]})
    write_csv(out / "cost_ranges.csv", ranges)
    rhs_ranges = []
    for i, (name, original) in enumerate(zip(case.order_names + case.stock_names, rhs)):
        low, high = one_parameter_range(basic_values, inverse[:, i])
        rhs_ranges.append({"constraint": name, "current": original, "from": original + low,
                           "to": original + high, "marginal": prices[i]})
    write_csv(out / "rhs_ranges.csv", rhs_ranges)

    perturbations = []
    for field, candidates in [
        ("cost", [(j, row, baseline.x[j]) for j, row in enumerate(ranges) if row["basic"]]),
        ("order", [(i, rhs_ranges[i], prices[i]) for i in range(nd)]),
        ("stock", [(i, rhs_ranges[i], prices[i]) for i in range(nd, nd + ns)]),
    ]:
        for index, row, derivative in candidates:
            delta = 0.0
            for endpoint, sign in [("to", 1), ("from", -1)]:
                distance = row[endpoint] - row["current"]
                if sign * distance > 1e-5:
                    delta = float(np.clip(distance / 2, -1, 1))
                    break
            if not delta or abs(derivative) < FEAS_TOL:
                continue
            new_rhs = rhs.copy()
            if field != "cost":
                new_rhs[index] += delta
            lp = cutting.model(case.patterns, new_rhs[:nd], new_rhs[nd:])
            if field == "cost":
                original, lower, upper, integer = lp.columns[index]
                lp.columns[index] = (original + delta, lower, upper, integer)
            result = require_optimal(solve(lp, out / f"sensitivity_{field}.log"))
            predicted = baseline.objective + delta * derivative
            error = abs(predicted - result.objective)
            if error > FEAS_TOL:
                raise AssertionError("A perturbation inside a basis interval changed its forecast")
            perturbations.append({
                "parameter_type": field, "parameter": row.get("pattern", row.get("constraint")),
                "delta": delta, "prediction": predicted, "highs_objective": result.objective,
                "abs_error": error,
            })
            break
    write_csv(out / "range_checks.csv", perturbations)


def price_pattern(width, order_widths, profits):
    """Unbounded integer knapsack, with the best value for each width budget."""
    best = np.zeros(width + 1)
    choices = np.full(width + 1, -1)
    for room in range(1, width + 1):
        for i, piece in enumerate(order_widths):
            if piece <= room and best[room - piece] + profits[i] > best[room] + 1e-10:
                best[room] = best[room - piece] + profits[i]
                choices[room] = i
    counts = [0] * len(profits)
    room = width
    while choices[room] >= 0:
        i = choices[room]
        counts[i] += 1
        room -= order_widths[i]
    return tuple(counts), int(room), float(best[width])


def column_generation(case, direct, out):
    penalty = 10_000
    patterns = [p for p in case.patterns if sum(v > 0 for v in p.counts) == 1]
    existing = set(patterns)
    trace = []
    for iteration in range(len(case.patterns) + 1):
        master = cutting.model(patterns, case.demand, case.stock, shortage_penalty=penalty)
        result = require_optimal(solve(master, out / "column_generation_master.log"))
        demand_dual, stock_dual = np.split(result.row_dual, [len(case.demand)])
        columns, reduced_costs = [], []
        for k, sheet in enumerate(case.sheet_widths):
            counts, trim, value = price_pattern(int(sheet), case.order_widths,
                                                case.order_widths + demand_dual)
            reduced_cost = sheet - stock_dual[k] - value
            reduced_costs.append(reduced_cost)
            candidate = cutting.Pattern(k, counts, trim)
            if any(counts) and reduced_cost < -FEAS_TOL:
                if candidate in existing:
                    raise AssertionError("Pricing returned a negative reduced cost for an existing column")
                columns.append(candidate)
        shortage = float(np.sum(result.x[len(patterns):]))
        trace.append({
            "iteration": iteration, "real_columns": len(patterns), "master_cm": result.objective,
            "artificial_demand": shortage, "most_negative_reduced_cost_cm": min(reduced_costs),
            "columns_added": len(columns),
        })
        if not columns:
            break
        patterns.extend(columns)
        existing.update(columns)
    else:
        raise RuntimeError("Pricing did not terminate")
    if shortage > FEAS_TOL or abs(result.objective - direct.objective) > FEAS_TOL:
        raise AssertionError("Column generation does not match the full model")
    check = cutting.check(case, patterns, result.x[:len(patterns)], case.stock, result.objective)
    write_csv(out / "column_generation.csv", trace)
    write_csv(out / "column_generation_plan.csv", [{
        "sheet": case.stock_names[p.stock], **dict(zip(case.order_names, p.counts)),
        "trim_cm_per_sheet": p.trim, "sheets": value,
    } for p, value in zip(patterns, result.x) if value > FEAS_TOL])
    write_json(out / "column_generation_verification.json", {
        **check, "full_model_columns": len(case.patterns), "generated_model_columns": len(patterns),
        "full_model_objective_cm": direct.objective, "generated_model_objective_cm": result.objective,
    })


def max_lp(profit, matrix, rhs):
    lp = Model()
    for value in profit:
        lp.variable(cost=-float(value))
    for row, bound in zip(matrix, rhs):
        lp.row(dict(enumerate(map(float, row))), upper=float(bound))
    return lp


def simplex_extensions(case, out):
    pattern_counts = [[2, 1], [1, 2]]
    profit = [int(np.dot(p, case.order_widths[:2])) for p in pattern_counts]
    matrix, rhs = [[1, 1], [2, 1], [1, 2]], [4, 6, 7]
    demo = simplex(profit, matrix, rhs)
    end = demo["trace"][-1]
    result = require_optimal(solve(max_lp(profit, matrix, rhs), out / "simplex_demo_highs.log"))
    if end["status"] != "optimal" or abs(float(Fraction(end["objective"])) + result.objective) > FEAS_TOL:
        raise AssertionError("The educational simplex disagrees with HiGHS")
    point = np.array([float(Fraction(v)) for v in end["point"]])
    if not np.allclose(point, result.x, rtol=0, atol=FEAS_TOL):
        raise AssertionError("The demo optima should agree in both variables")
    write_json(out / "simplex_tableaux.json", demo)
    write_json(out / "simplex_comparison.json", {
        "profit_cm": profit, "matrix": matrix, "rhs": rhs, "own_x": point.tolist(),
        "highs_x": result.x.tolist(), "own_objective_cm": float(Fraction(end["objective"])),
        "highs_objective_cm": -result.objective, "own_pivots": end["iteration"],
        "highs_simplex_iterations": result.simplex_iterations,
    })

    beale = [[Fraction(1, 2), Fraction(-11, 2), Fraction(-5, 2), 9],
             [Fraction(1, 2), Fraction(-3, 2), Fraction(-1, 2), 1], [1, 0, 0, 0]]
    objective, bound = [10, -57, -9, -24], [0, 0, 1]
    dantzig = simplex(objective, beale, bound, "dantzig")
    bland = simplex(objective, beale, bound, "bland")
    highs = require_optimal(solve(max_lp(objective, beale, bound), out / "cycling_highs.log"))
    if (dantzig["trace"][-1]["status"] != "cycle" or bland["trace"][-1]["status"] != "optimal"
            or abs(float(Fraction(bland["trace"][-1]["objective"])) + highs.objective) > FEAS_TOL):
        raise AssertionError("Unexpected cycling benchmark outcome")
    write_json(out / "cycling_tableaux.json", {"dantzig": dantzig, "bland": bland})

    alt = require_optimal(solve(max_lp([1, 1], [[1, 1]], [4]), out / "alternative_optima_highs.log"))
    alternatives = []
    for x, y in [(0, 4), (2, 2), (4, 0)]:
        if not (min(x, y) >= 0 and x + y <= 4 and abs(x + y + alt.objective) <= FEAS_TOL):
            raise AssertionError("A proposed alternative optimum does not pass the check")
        alternatives.append({"x1": x, "x2": y, "objective": x + y})
    write_csv(out / "alternative_optima.csv", alternatives)
    for name, trace in [("simplex_steps", demo["trace"]),
                        ("cycling_steps", dantzig["trace"] + bland["trace"])]:
        write_csv(out / f"{name}.csv", [{
            "rule": "dantzig" if name == "cycling_steps" and i < len(dantzig["trace"]) else "bland",
            **{k: (" ".join(v) if isinstance(v, list) else v) for k, v in row.items() if k != "tableau"},
        } for i, row in enumerate(trace)])


def benchmark(out):
    trials = 3
    rows, measurements = [], []
    for size in [40, 70, 100, 140, 180, 230, 290, 365, 450, 550]:
        rng = np.random.default_rng([SEED, size])
        count = max(12, size // 3)
        matrix = rng.integers(0, 12, (count, size)) * (rng.random((count, size)) < 0.24)
        rhs = matrix @ rng.uniform(0.2, 0.8, size)
        profit = rng.integers(5, 40, size)
        lp = max_lp(profit, matrix, rhs)
        for j, (value, lo, _, integer) in enumerate(lp.columns):
            lp.columns[j] = (value, lo, 1.0, integer)
        outcomes = {"simplex": [], "ipm": []}
        for trial in range(trials):
            methods = ("simplex", "ipm") if trial % 2 == 0 else ("ipm", "simplex")
            for method in methods:
                result = require_optimal(solve(lp, method=method, presolve="off"))
                outcomes[method].append(result)
                iterations = result.simplex_iterations if method == "simplex" else result.ipm_iterations
                measurements.append({
                    "variables": size, "rows": count, "method": method, "trial": trial + 1,
                    "solve_ms": 1000 * result.seconds, "iterations": iterations,
                    "crossover_iterations": result.crossover_iterations,
                    "maximum": -result.objective,
                })
        results = outcomes["simplex"] + outcomes["ipm"]
        if max(r.objective for r in results) - min(r.objective for r in results) > FEAS_TOL:
            raise AssertionError("Simplex and IPM disagree")
        rows.append({
            "variables": size, "rows": count, "nonzeros": np.count_nonzero(matrix),
            "simplex_ms": median(r.seconds * 1000 for r in outcomes["simplex"]),
            "ipm_ms": median(r.seconds * 1000 for r in outcomes["ipm"]),
            "simplex_iterations": median(r.simplex_iterations for r in outcomes["simplex"]),
            "ipm_iterations": median(r.ipm_iterations for r in outcomes["ipm"]),
            "crossover_iterations": median(r.crossover_iterations for r in outcomes["ipm"]),
        })
    write_csv(out / "lp_benchmark.csv", rows)
    write_csv(out / "lp_benchmark_trials.csv", measurements)
    plt = palette()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), layout="constrained")
    sizes = [row["variables"] for row in rows]
    for method, label, color in [("simplex", "Двойственный симплекс", "#246a82"),
                                 ("ipm", "Внутренняя точка", "#cf733b")]:
        for suffix, axis in zip(("ms", "iterations"), axes):
            axis.plot(sizes, [r[f"{method}_{suffix}"] for r in rows], "o-",
                      color=color, label=label)
    axes[0].set(title="Время HiGHS", ylabel="Медиана, мс", yscale="log")
    axes[1].set(title="Итерации алгоритма", ylabel="Итерации", yscale="log")
    for axis in axes:
        axis.set_xlabel("Число переменных")
        axis.grid(axis="y")
        axis.legend(frameon=False, fontsize=8)
    fig.savefig(out / "lp_benchmark.png")
    plt.close(fig)


def run(case, base, stress, out):
    elastic_filter(case, stress, out)
    sensitivity(case, base, out)
    column_generation(case, base, out)
    simplex_extensions(case, out)
    benchmark(out)
