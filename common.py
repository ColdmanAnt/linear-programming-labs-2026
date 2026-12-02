"""Minimal HiGHS adapter, result I/O and common numerical tolerances."""

import argparse
import csv
import json
from dataclasses import dataclass
from math import inf
from pathlib import Path
from time import perf_counter

import highspy
import numpy as np

SEED = 10128
FEAS_TOL = 1e-7


class Model:
    def __init__(self):
        self.columns = []
        self.rows = []

    def variable(self, cost=0.0, lower=0.0, upper=inf, integer=False):
        self.columns.append((cost, lower, upper, integer))
        return len(self.columns) - 1

    def row(self, coefficients, lower=-inf, upper=inf):
        self.rows.append((coefficients, lower, upper))
        return len(self.rows) - 1

    def highs_lp(self):
        lp = highspy.HighsLp()
        lp.num_col_ = len(self.columns)
        lp.num_row_ = len(self.rows)
        cost, lower, upper, integer = zip(*self.columns)
        lp.col_cost_ = np.asarray(cost, dtype=np.float64)
        lp.col_lower_ = np.asarray(lower, dtype=np.float64)
        lp.col_upper_ = np.asarray(upper, dtype=np.float64)
        if any(integer):
            lp.integrality_ = [
                highspy.HighsVarType.kInteger if flag else highspy.HighsVarType.kContinuous
                for flag in integer
            ]
        starts, indices, values = [0], [], []
        lower, upper = [], []
        for coefficients, lo, hi in self.rows:
            for column, value in sorted(coefficients.items()):
                if value:
                    indices.append(column)
                    values.append(value)
            starts.append(len(indices))
            lower.append(lo)
            upper.append(hi)
        lp.row_lower_ = np.asarray(lower, dtype=np.float64)
        lp.row_upper_ = np.asarray(upper, dtype=np.float64)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_ = np.asarray(starts, dtype=np.int32)
        lp.a_matrix_.index_ = np.asarray(indices, dtype=np.int32)
        lp.a_matrix_.value_ = np.asarray(values, dtype=np.float64)
        return lp


@dataclass
class Result:
    status: str
    solver_message: str
    x: np.ndarray | None
    objective: float | None
    row_dual: np.ndarray | None
    col_dual: np.ndarray | None
    seconds: float
    simplex_iterations: int
    ipm_iterations: int
    crossover_iterations: int
    nodes: int | None
    bound: float | None
    mip_gap: float | None
    solver: highspy.Highs


def solve(model, log=None, method="simplex", presolve="on", time_limit=None, options=None):
    solver = highspy.Highs()
    settings = {
        "output_flag": log is not None,
        "log_to_console": False,
        "threads": 1,
        "random_seed": SEED,
        "solver": method,
        "presolve": presolve,
        "primal_feasibility_tolerance": 1e-9,
        "dual_feasibility_tolerance": 1e-9,
        "mip_feasibility_tolerance": 1e-8,
        "mip_rel_gap": 0.0,
        "mip_abs_gap": 0.0,
    }
    if time_limit is not None:
        settings["time_limit"] = time_limit
    if options is not None:
        settings.update(options)
    if log is not None:
        log = Path(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("", encoding="utf-8")
        settings["log_file"] = str(log)
    for key, value in settings.items():
        if solver.setOptionValue(key, value) != highspy.HighsStatus.kOk:
            raise ValueError(f"HiGHS rejected option {key}={value}")
    if solver.passModel(model.highs_lp()) != highspy.HighsStatus.kOk:
        raise ValueError("HiGHS rejected the model")
    start = perf_counter()
    solver.run()
    seconds = perf_counter() - start
    code = solver.getModelStatus()
    message = solver.modelStatusToString(code)
    statuses = highspy.HighsModelStatus
    status = {
        statuses.kOptimal: "optimal",
        statuses.kInfeasible: "infeasible",
        statuses.kUnbounded: "unbounded",
        statuses.kUnboundedOrInfeasible: "unbounded_or_infeasible",
        statuses.kTimeLimit: "time_limit",
    }.get(code, message.lower().replace(" ", "_"))
    solution = solver.getSolution()
    info = solver.getInfo()
    feasible = (
        solution.value_valid
        and info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible
    )
    has_duals = status == "optimal" and solution.dual_valid
    mip = any(column[3] for column in model.columns)
    solver.setOptionValue("log_file", "")
    return Result(
        status, message, np.asarray(solution.col_value) if feasible else None,
        float(info.objective_function_value) if feasible else None,
        np.asarray(solution.row_dual) if has_duals else None,
        np.asarray(solution.col_dual) if has_duals else None,
        seconds, info.simplex_iteration_count, info.ipm_iteration_count,
        info.crossover_iteration_count, info.mip_node_count if mip else None,
        float(info.mip_dual_bound) if mip and np.isfinite(info.mip_dual_bound) else None,
        float(info.mip_gap) if mip and np.isfinite(info.mip_gap) else None,
        solver,
    )


def require_optimal(result):
    if result.status != "optimal" or result.x is None:
        raise RuntimeError(f"Expected an optimum, received {result.solver_message}")
    return result


def maximum(values):
    return float(np.max(values, initial=0.0)) + 0.0


def verify(violations, objective, reported):
    metrics = {**violations, "objective_recomputed": float(objective),
               "objective_abs_error": abs(float(objective) - reported)}
    metrics["passed"] = all(error <= FEAS_TOL for error in violations.values()) and (
        metrics["objective_abs_error"] <= FEAS_TOL
    )
    if not metrics["passed"]:
        raise AssertionError(f"Independent feasibility check failed: {metrics}")
    return metrics


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def write_csv(path, records):
    if not records:
        raise ValueError(f"No records for {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def cli(lab_path, description):
    folder = Path(lab_path).parent
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=folder / "data" / "variant.json")
    parser.add_argument("--out", type=Path, default=folder / "results")
    parser.add_argument("--generate", action="store_true",
                        help="Regenerate the input file with the fixed variant seed before solving")
    return parser.parse_args()


def palette():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "figure.dpi": 125,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.alpha": 0.22,
        "savefig.facecolor": "white",
    })
    return plt
