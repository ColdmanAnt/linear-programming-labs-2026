"""Readable diagrams of every arc, and a demand-growth animation."""

from dataclasses import replace
from math import isinf

import networkx as nx
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from common import palette, require_optimal, solve, write_csv
from lab02 import transport


def display_value(value):
    if isinf(value):
        return "∞"
    clean = 0.0 if abs(value) < 1e-9 else value
    return f"{clean:.2f}".rstrip("0").rstrip(".")


def draw_star(axis, title, center, leaves, flows, capacities):
    graph = nx.DiGraph()
    graph.add_edges_from((center, leaf) for leaf in leaves)
    layout = {center: (0.03, 0.5), **{leaf: (0.98, y) for leaf, y in
              zip(leaves, np.linspace(0.93, 0.07, len(leaves)))}}
    nx.draw_networkx_nodes(graph, layout, ax=axis, nodelist=[center],
                           node_size=490, node_color="#174e61")
    nx.draw_networkx_nodes(graph, layout, ax=axis, nodelist=leaves,
                           node_size=410, node_color="#e3edf1")
    nx.draw_networkx_labels(graph, layout, labels={center: center}, ax=axis,
                            font_size=9, font_color="white", font_weight="bold")
    nx.draw_networkx_labels(graph, layout, labels={s: s for s in leaves}, ax=axis,
                            font_size=9, font_color="#143547")
    for leaf, flow, limit in zip(leaves, flows, capacities):
        active = flow > 1e-7
        tight = active and abs(flow - limit) <= 1e-7
        color = "#a4492d" if tight else "#247b93" if active else "#8b989d"
        nx.draw_networkx_edges(graph, layout, edgelist=[(center, leaf)], ax=axis,
                               edge_color=color, width=1.7 if active else 0.7,
                               style="solid" if active else "dashed",
                               node_size=450, arrowsize=11)
        y = layout[leaf][1]
        axis.text(0.71, 0.5 + 0.71 * (y - 0.5), f"{display_value(flow)} / {display_value(limit)}",
                  ha="center", va="center", fontsize=8, color=color,
                  bbox={"boxstyle": "round,pad=0.1", "facecolor": "white", "edgecolor": "none"})
    axis.set_title(title, pad=3, fontsize=11)
    axis.set(xlim=(-0.13, 1.14), ylim=(-0.02, 1.02))
    axis.set_axis_off()


def network(case, flow, out):
    released, routes, missing = transport.unpack(case, flow)
    plt = palette()
    fig, panels = plt.subplots(2, 3, figsize=(12.5, 6.7))
    fig.subplots_adjust(top=0.845, left=0.035, right=0.978, bottom=0.08, wspace=0.24, hspace=0.40)
    fig.suptitle("Базовый план перевозок", fontsize=18, fontweight="bold", y=0.969)
    fig.text(0.5, 0.899, "Подписи на дугах показывают поток и ёмкость в ящиках.",
             ha="center", color="#4c6068")
    for i, axis in enumerate(panels.flat[:4]):
        draw_star(axis, f"Маршруты склада {case.warehouses[i]}", case.warehouses[i], case.stores,
                  routes[i], case.capacity[i])
    draw_star(panels.flat[4], "Неудовлетворённый спрос", "S", case.stores, missing,
              np.full(len(case.stores), np.inf))
    draw_star(panels.flat[5], "Отпуск со складов", "S", case.warehouses, released, case.stock)
    fig.text(0.5, 0.022, "Коричневый — насыщенная дуга, синий — поток с резервом, "
             "серый пунктир — нулевой поток. S — условный источник.",
             ha="center", fontsize=9, color="#4c6068")
    fig.savefig(out / "network.png", dpi=145)
    plt.close(fig)


def animation(case, out):
    plt = palette()
    frames, records = [], []
    for growth in np.linspace(1, 1.4, 9):
        scenario = replace(case, demand=case.demand * growth)
        result = require_optimal(solve(transport.arc_model(transport.make_network(scenario))))
        transport.check(scenario, result.x, result.objective)
        _, routes, missing = transport.unpack(scenario, result.x)
        frames.append(np.vstack([routes, missing]))
        records.append({
            "demand_ratio": growth, "demand_crates": float(np.sum(scenario.demand)),
            "shortage_crates": float(np.sum(missing)), "total_cost": result.objective,
        })
    write_csv(out / "demand_animation.csv", records)
    fig, axis = plt.subplots(figsize=(6.7, 4.6), layout="constrained")
    title = fig.suptitle("", fontsize=13, fontweight="bold")
    image = axis.imshow(frames[0], cmap="YlGnBu", vmin=0, vmax=max(f.max() for f in frames))
    axis.set_xticks(np.arange(len(case.stores)), case.stores)
    axis.set_yticks(np.arange(len(case.warehouses) + 1), [*case.warehouses, "Дефицит"])
    fig.colorbar(image, ax=axis, label="Ящиков")
    labels = [[axis.text(j, i, "", ha="center", va="center") for j in range(frames[0].shape[1])]
              for i in range(frames[0].shape[0])]

    def update(index):
        frame, row = frames[index], records[index]
        image.set_data(frame)
        title.set_text(f"Спрос {row['demand_ratio']:.0%} · "
                       f"дефицит {display_value(row['shortage_crates'])} ящ.")
        for i, j in np.ndindex(frame.shape):
            labels[i][j].set_text(display_value(frame[i, j]))
            labels[i][j].set_color("white" if image.norm(frame[i, j]) > 0.55 else "#17313b")

    movie = FuncAnimation(fig, update, frames=len(frames))
    movie.save(out / "demand_growth.gif", writer=PillowWriter(fps=2), dpi=120)
    plt.close(fig)
