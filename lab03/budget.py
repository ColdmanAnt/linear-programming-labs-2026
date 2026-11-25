"""Optimize coverage under a user-controlled cap on the assortment size."""

import argparse
from pathlib import Path

import numpy as np

from common import Model, palette, read_json, require_optimal, solve, verify, write_csv
from lab03 import assortment


def solve_budget(case, limit):
    if not 0 <= limit <= len(case.skus):
        raise ValueError("The SKU limit must lie between zero and the candidate count")
    lp = Model()
    active = [lp.variable(upper=1.0, integer=True) for _ in case.skus]
    phase = assortment.add_phase(lp, case, active, case.demand, penalty=1.0)
    lp.row(dict.fromkeys(active, 1.0), upper=limit)
    first = require_optimal(solve(lp, method="choose", time_limit=10))
    # Minimize the number of positions among the plans with least unserved demand.
    lp.row(dict.fromkeys(phase.shortfall, 1.0), lower=first.objective, upper=first.objective)
    for index, (_, lower, upper, integer) in enumerate(lp.columns):
        lp.columns[index] = (float(index in active), lower, upper, integer)
    best = require_optimal(solve(lp, method="choose", time_limit=10))
    y = best.x[:len(case.skus)]
    volumes, shortage = phase.decode(best.x)
    violations = assortment.phase_violations(case, case.demand, y, volumes, shortage)
    violations.update({
        "budget_excess": max(0.0, float(y.sum() - limit)),
        "integrality_max_distance": float(np.max(abs(y - np.rint(y)))),
        "shortage_minimum_abs_error": abs(shortage.sum() - first.objective),
    })
    verify(violations, y.sum(), best.objective)
    return y, volumes, shortage


def frontier(case, out):
    records = []
    for limit in range(len(case.skus) + 1):
        y, volumes, shortage = solve_budget(case, limit)
        records.append({"sku_limit": limit, "selected": int(round(y.sum())),
                        "covered_per_week": volumes.sum(), "shortage_per_week": shortage.sum(),
                        "selection": assortment.selected_ids(case, y)})
    write_csv(out / "budget_limits.csv", records)


def report(case, limit, interactive, out):
    if interactive:
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider
    else:
        plt = palette()
    fig, axis = plt.subplots(figsize=(8.5, 4.5))
    fig.subplots_adjust(bottom=0.24 if interactive else 0.20, top=0.87)
    heading = fig.suptitle("", fontsize=15, fontweight="bold")
    choices = fig.text(0.5, 0.11 if interactive else 0.06, "", ha="center", fontsize=9)

    def refresh(current):
        y, volume, short = solve_budget(case, int(current))
        fulfilled = volume.sum(axis=0)
        axis.clear()
        axis.bar(case.categories, fulfilled, label="Покрыто", color="#246a82")
        axis.bar(case.categories, short, bottom=fulfilled, label="Недопоставка", color="#cf733b")
        axis.set(ylabel="Единиц в неделю", ylim=(0, case.demand.max() * 1.24))
        axis.legend(frameon=False, loc="upper right")
        axis.grid(axis="y", alpha=0.22)
        heading.set_text(f"Лимит {int(current)} SKU · покрыто {fulfilled.sum():g} из {case.demand.sum():g}")
        choices.set_text(assortment.selected_ids(case, y) or "Выбранных позиций нет")
        fig.canvas.draw_idle()

    refresh(limit)
    if interactive:
        slider = Slider(fig.add_axes([0.21, 0.045, 0.62, 0.03]), "Лимит SKU", 0,
                        len(case.skus), valinit=limit, valstep=1)
        slider.on_changed(refresh)
        plt.show()
    else:
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"budget_{limit}.png")
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(__file__).parent
    parser = argparse.ArgumentParser(description="Assortment coverage under a SKU limit")
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--data", type=Path, default=folder / "data" / "variant.json")
    parser.add_argument("--out", type=Path, default=folder / "results" / "extras")
    args = parser.parse_args()
    case = assortment.Assortment.load(read_json(args.data))
    report(case, args.limit, args.interactive, args.out)
