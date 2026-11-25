"""Educational primal simplex for max c*x, A*x <= b, x >= 0 and b >= 0."""

from fractions import Fraction


def simplex(profit, matrix, rhs, rule="bland"):
    """Return the full exact tableau trace, including any repeated basis."""
    if rule not in {"bland", "dantzig"}:
        raise ValueError("Unknown pivot rule")
    if any(b < 0 for b in rhs):
        raise ValueError("This implementation requires a feasible slack start (b >= 0)")
    n, m = len(profit), len(rhs)
    tableau = [
        list(map(Fraction, row)) + [Fraction(i == j) for j in range(m)] + [Fraction(b)]
        for i, (row, b) in enumerate(zip(matrix, rhs))
    ]
    tableau.append([-Fraction(c) for c in profit] + [Fraction(0)] * (m + 1))
    basis = list(range(n, n + m))
    iterations, visited = [], set()
    names = [f"x{i + 1}" for i in range(n)] + [f"s{i + 1}" for i in range(m)]
    for iteration in range(1000):
        state = tuple(basis)
        point = [Fraction(0)] * (n + m)
        for i, column in enumerate(basis):
            point[column] = tableau[i][-1]
        record = {
            "iteration": iteration,
            "basis": [names[j] for j in basis],
            "point": [str(v) for v in point[:n]],
            "objective": str(tableau[-1][-1]),
            "enter": "",
            "leave": "",
            "step": "",
            "status": "",
            "tableau": [[str(v) for v in row] for row in tableau],
        }
        iterations.append(record)
        if state in visited:
            record["status"] = "cycle"
            break
        visited.add(state)
        choices = [j for j, value in enumerate(tableau[-1][:-1]) if value < 0]
        if not choices:
            record["status"] = "optimal"
            break
        enter = choices[0] if rule == "bland" else min(choices, key=lambda j: tableau[-1][j])
        record["enter"] = names[enter]
        eligible = [i for i in range(m) if tableau[i][enter] > 0]
        if not eligible:
            record["status"] = "unbounded"
            break
        ratios = [(tableau[i][-1] / tableau[i][enter], basis[i] if rule == "bland" else i, i)
                  for i in eligible]
        step, _, pivot = min(ratios)
        record["leave"], record["step"], record["status"] = names[basis[pivot]], str(step), "pivot"
        pivot_row = [v / tableau[pivot][enter] for v in tableau[pivot]]
        tableau = [
            pivot_row if i == pivot else [v - row[enter] * p for v, p in zip(row, pivot_row)]
            for i, row in enumerate(tableau)
        ]
        basis[pivot] = enter
    else:
        raise RuntimeError("Educational simplex iteration limit reached")
    return {"columns": names + ["RHS"], "trace": iterations}
