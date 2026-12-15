import os 
import json
from library.CEOP.helpers import (
    load_instance,
    PATH_TO_BNC_RESULTS,
    PATH_TO_INSTANCES,
    RS,
    KS,
    PATH_TO_BNB_RESULTS,
)
from library.CEOP.CE_path_TSP import solve_CE_path_TSP
from typing import Dict, Any
from itertools import product
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from matplotlib.ticker import MaxNLocator

LAYOUTS = [f"tsiligirides_problem_{i}" for i in range(1, 4)]
bnc_results: Dict[str, Dict[str, Any]] = dict()
FILENAME_AND_EXTENSIONS = sorted(map(str, os.listdir(PATH_TO_BNC_RESULTS)))
for filename_and_extension in FILENAME_AND_EXTENSIONS:
    filename = os.path.splitext(filename_and_extension)[0]
    r, k = float(filename.split("_")[-2]), int(filename.split("_")[-1])
    with open(os.path.join(PATH_TO_BNC_RESULTS, filename_and_extension), "r") as file:
        bnc_results[filename] = json.load(file)

bnb_results: Dict[str, Dict[str, Any]] = dict()
FILENAME_AND_EXTENSIONS = sorted(map(str, os.listdir(PATH_TO_BNB_RESULTS)))
for filename_and_extension in FILENAME_AND_EXTENSIONS:
    filename = os.path.splitext(filename_and_extension)[0]
    r = float(filename.split("_")[-1])
    with open(os.path.join(PATH_TO_BNB_RESULTS, filename_and_extension), "r") as file:
        bnb_results[filename] = json.load(file)

def generate_algorithm_comparison_table(
    layout: str,
    r: float,
) -> str:
    """Return a LaTeX table comparing BnB and BnC on one layout and radius.

    Keys should follow the existing instance naming convention. BnB keys end
    in ``_<T_max>_<r>``; BnC keys additionally end in ``_<K>``.
    """
    def normalized_key(key: str) -> str:
        return os.path.splitext(os.path.basename(key))[0]

    def same_instance_family(key: str, is_bnc: bool) -> bool:
        parts = key.split("_")
        try:
            radius = float(parts[-2] if is_bnc else parts[-1])
            #print(key, key.startswith(layout), radius, np.isclose(radius, r))
            return key.startswith(layout) and np.isclose(radius, r)
        except (IndexError, ValueError):
            return False

    bnb_by_tmax = {}
    for key, res in bnb_results.items():
        if same_instance_family(key, is_bnc=False):
            bnb_by_tmax[int(normalized_key(key).split("_")[-2])] = res

    bnc_by_tmax = {}
    for key, res in bnc_results.items():
        if same_instance_family(key, is_bnc=True):
            parts = key.split("_")
            t_max, k = int(parts[-3]), int(parts[-1])
            bnc_by_tmax.setdefault(t_max, []).append((k, res))

    rows = [
        r"\begin{table}",
        r"\centering"
        r"\begin{tabular}{c|ccc|cccc}",
        r"\toprule",
        r" & \multicolumn{3}{c|}{\textbf{Branch-and-Bound}} & \multicolumn{4}{c}{\textbf{Branch-and-Cut}} \\",
        r"$T_{\max}$ & \textit{LB} & \textit{Gap} (\%) & \textit{Runtime} (s) & $K$ & \textit{LB} & \textit{Gap} (\%) & \textit{Runtime} (s) \\",
        r"\midrule",
    ]
    for t_max in sorted(set(bnb_by_tmax) | set(bnc_by_tmax)):
        bnb_cells = "-- & -- & --"
        if t_max in bnb_by_tmax:
            res = bnb_by_tmax[t_max]
            lb, ub = float(res["lb"]), float(res["ub"])
            gap = 0.0 if ub == lb else ((ub - lb) / abs(ub) * 100 if ub else float("nan"))
            bnb_cells = f"{lb:g} & {gap:.1f} & {float(res['total_runtime']):.2f}"

        bnc_cells = "-- & -- & -- & --"
        candidates = bnc_by_tmax.get(t_max, [])
        if candidates:
            # Minimize the gap first; runtime only breaks equal-gap ties.
            k, res = min(
                candidates,
                key=lambda item: (float(item[1].get("gap", 0.0)), float(item[1]["total_runtime"])),
            )
            lb = float(res["lb"])
            gap_fraction = float(res.get("gap", 0.0))
            bnc_cells = f"{k} & {lb:g} & {gap_fraction * 100:.1f} & {float(res['total_runtime']):.2f}"
        rows.append(f"{t_max} & {bnb_cells} & {bnc_cells} \\\\")
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    rows.append(f"\\caption{{Results for \\textsc{{Set {layout[-1]}}} with $r = {float(r):g}$}}")
    rows.append(f"\\label{{tab:set_{layout[-1]}_r={float(r):g}}}")
    rows.append(r"\end{table}")
    rows.append("\n")
    return "\n".join(rows)


def generate_bnb_results_table(layout: str, radii=RS) -> str:
    """Return a landscape LaTeX table of BnB results across the given radii."""
    radii = list(radii)
    results_by_radius_and_tmax = {radius: {} for radius in radii}

    for key, res in bnb_results.items():
        parts = key.split("_")
        try:
            radius = float(parts[-1])
            t_max = int(parts[-2])
        except (IndexError, ValueError):
            continue
        if not key.startswith(layout):
            continue
        for requested_radius in radii:
            if np.isclose(radius, requested_radius):
                results_by_radius_and_tmax[requested_radius][t_max] = res

    column_spec = "c|" + "|".join("ccc" for _ in radii)
    radius_headers = []
    for index, radius in enumerate(radii):
        boundary = "|" if index < len(radii) - 1 else ""
        radius_headers.append(
            r"\multicolumn{3}{c"
            + boundary
            + r"}{\textbf{$r = "
            + f"{float(radius):g}"
            + r"$}}"
        )
    header = " & " + " & ".join(radius_headers) + r" \\"
    subheader = " & ".join(
        [r"$T_{\max}$"] + [r"\textit{LB} & \textit{Gap} & \textit{Runtime} (s)" for _ in radii]
    ) + r" \\"

    rows = [
        r"\begin{landscape}",
        r"\begin{table}",
        r"\centering",
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"\toprule",
        header,
        subheader,
        r"\midrule",
    ]
    t_max_values = sorted(
        {t_max for results in results_by_radius_and_tmax.values() for t_max in results}
    )
    for t_max in t_max_values:
        cells = [str(t_max)]
        for radius in radii:
            res = results_by_radius_and_tmax[radius].get(t_max)
            if res is None:
                cells.extend(["--", "--", "--"])
                continue
            lb, ub = float(res["lb"]), float(res["ub"])
            gap = 0.0 if ub == lb else ((ub - lb) / abs(ub) * 100 if ub else float("nan"))
            cells.extend([f"{lb:g}", f"{gap:.1f}\\%", f"{float(res['total_runtime']):.2f}"])
        rows.append(" & ".join(cells) + r" \\")

    rows.append(r"\midrule")
    
    for label, statistic in (("Mean", np.mean), ("Median", np.median)):
        cells = [label]
        for radius in radii:
            metric_values = [[], [], []]
            for res in results_by_radius_and_tmax[radius].values():
                lb, ub = float(res["lb"]), float(res["ub"])
                gap = 0.0 if ub == lb else ((ub - lb) / abs(ub) * 100 if ub else float("nan"))
                metric_values[0].append(lb)
                metric_values[1].append(gap)
                metric_values[2].append(float(res["total_runtime"]))
            if not metric_values[0]:
                cells.extend(["--", "--", "--"])
                continue
            cells.extend(
                (f"{float(statistic(values)):.1f}\\%" if index == 1 else
                 f"{float(statistic(values)):.1f}" if index == 0 else
                 f"{float(statistic(values)):.2f}")
                for index, values in enumerate(metric_values)
            )
        rows.append(" & ".join(cells) + r" \\")

    # End & Caption
    rows.extend([
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Branch-and-bound results for \textsc{{Set {layout.split("_")[-1]}}}}}",
        rf"\label{{tab:bnb_set_{layout.split("_")[-1]}}}",
        r"\end{table}",
        r"\end{landscape}",
        "",
    ])
    return "\n".join(rows)

def is_all_node_optimal(instance_id, result, node_counts):
    """Return whether a proven-optimal incumbent visits every instance node."""
    incumbent = result.get("incumbent")
    if not isinstance(incumbent, list):
        raise ValueError("Expected an incumbent route for {}".format(instance_id))

    if "gap" in result:
        is_optimal = abs(float(result["gap"])) <= 1e-9
    elif "lb" in result and "ub" in result:
        is_optimal = np.isclose(
            float(result["lb"]),
            float(result["ub"]),
            rtol=1e-9,
            atol=1e-9,
        )
    else:
        raise ValueError("Missing optimality bounds for {}".format(instance_id))

    if not is_optimal:
        return False

    if instance_id not in node_counts:
        instance_path = os.path.join(PATH_TO_INSTANCES, "{}.txt".format(instance_id))
        points, _, _ = load_instance(instance_path)
        node_counts[instance_id] = len(points)
    return len(incumbent) == node_counts[instance_id]


def set_title(layout):
    """Return a short Set label for supported layout names."""
    if layout.startswith("tsiligirides_problem_"):
        set_number = layout.rsplit("_", 1)[-1]
    elif layout.startswith("set_"):
        set_number = layout.split("_")[1]
    else:
        raise ValueError("Unsupported layout name: {}".format(layout))
    return "Set {}".format(set_number)


def plot_runtimes():
    """Plot BnB and BnC runtimes by T_max, with one subplot per layout."""
    plt.rcParams['figure.figsize'] = [12, 9]
    plt.style.use("seaborn-v0_8-ticks")
    fig, axs = plt.subplots(3, 1)

    all_radii = set(RS)
    for key in bnb_results:
        try:
            all_radii.add(float(key.split("_")[-1]))
        except ValueError:
            continue
    for key in bnc_results:
        try:
            all_radii.add(float(key.split("_")[-2]))
        except (IndexError, ValueError):
            continue
    radius_cmap = plt.get_cmap("tab10")
    radius_colors = {
        radius: radius_cmap(index % radius_cmap.N)
        for index, radius in enumerate(sorted(all_radii))
    }
    node_counts = {}

    for i, layout in enumerate(LAYOUTS):
        bnb_by_radius_and_tmax = {}
        for key, res in bnb_results.items():
            parts = key.split("_")
            try:
                radius = float(parts[-1])
                t_max = int(parts[-2])
                runtime = float(res["total_runtime"])
            except (IndexError, ValueError, KeyError, TypeError):
                continue
            if key.startswith(layout):
                instance_id = "_".join(parts[:-1])
                bnb_by_radius_and_tmax[(radius, t_max)] = (
                    runtime,
                    is_all_node_optimal(instance_id, res, node_counts),
                )

        bnc_by_radius_and_tmax = {}
        for key, res in bnc_results.items():
            parts = key.split("_")
            try:
                radius = float(parts[-2])
                t_max = int(parts[-3])
                gap = float(res.get("gap", 0.0))
                runtime = float(res["total_runtime"])
            except (IndexError, ValueError, KeyError, TypeError):
                continue
            if not key.startswith(layout):
                continue
            pair = (radius, t_max)
            instance_id = "_".join(parts[:-2])
            candidate = (
                gap,
                runtime,
                is_all_node_optimal(instance_id, res, node_counts),
            )
            if (
                pair not in bnc_by_radius_and_tmax
                or candidate[:2] < bnc_by_radius_and_tmax[pair][:2]
            ):
                bnc_by_radius_and_tmax[pair] = candidate

        radii = sorted(
            {radius for radius, _ in bnb_by_radius_and_tmax}
            | {radius for radius, _ in bnc_by_radius_and_tmax}
        )
        for radius in radii:
            bnb_t_max_values = sorted(
                t_max for result_radius, t_max in bnb_by_radius_and_tmax
                if result_radius == radius
            )
            if bnb_t_max_values:
                axs[i].plot(
                    bnb_t_max_values,
                    [bnb_by_radius_and_tmax[(radius, t_max)][0] for t_max in bnb_t_max_values],
                    color=radius_colors[radius],
                    linestyle="-",
                    label="_nolegend_",
                )
                for full_node_optimal, marker in ((False, "o"), (True, "s")):
                    marked_t_max_values = [
                        t_max for t_max in bnb_t_max_values
                        if bnb_by_radius_and_tmax[(radius, t_max)][1]
                        == full_node_optimal
                    ]
                    if marked_t_max_values:
                        axs[i].scatter(
                            marked_t_max_values,
                            [
                                bnb_by_radius_and_tmax[(radius, t_max)][0]
                                for t_max in marked_t_max_values
                            ],
                            marker=marker,
                            color=radius_colors[radius],
                            edgecolors=radius_colors[radius],
                            zorder=3,
                        )

            bnc_t_max_values = sorted(
                t_max for result_radius, t_max in bnc_by_radius_and_tmax
                if result_radius == radius
            )
            if bnc_t_max_values:
                axs[i].plot(
                    bnc_t_max_values,
                    [bnc_by_radius_and_tmax[(radius, t_max)][1] for t_max in bnc_t_max_values],
                    color=radius_colors[radius],
                    linestyle="--",
                    label="_nolegend_",
                )
                for full_node_optimal, marker in ((False, "o"), (True, "s")):
                    marked_t_max_values = [
                        t_max for t_max in bnc_t_max_values
                        if bnc_by_radius_and_tmax[(radius, t_max)][2]
                        == full_node_optimal
                    ]
                    if marked_t_max_values:
                        axs[i].scatter(
                            marked_t_max_values,
                            [
                                bnc_by_radius_and_tmax[(radius, t_max)][1]
                                for t_max in marked_t_max_values
                            ],
                            marker=marker,
                            color=radius_colors[radius],
                            edgecolors=radius_colors[radius],
                            zorder=3,
                        )

        axs[i].set_title(set_title(layout), fontsize=18)
        if i == 2:
            axs[i].set_xlabel(r"$T_{\max}$", fontsize=14, labelpad=14)
        if i == 1:
            axs[i].set_ylabel(
                r"Runtime (s) [$\log_{10}$ scale]", fontsize=14
            )

        axs[i].set_yscale("log")
        axs[i].xaxis.set_major_locator(MaxNLocator(integer=True))
        axs[i].grid(visible=True, which="major", axis="both", alpha=0.5)

    legend_handles = [
        Line2D(
            [], [], color=radius_colors[radius], linewidth=2,
            label=rf"$r={radius:g}$",
        )
        for radius in sorted(all_radii)
    ]
    legend_handles.extend([
        Line2D(
            [], [], color="black", linestyle="-", linewidth=2,
            label="Branch-and-Bound",
        ),
        Line2D(
            [], [], color="black", linestyle="--", linewidth=2,
            label="Branch-and-Cut",
        ),
        Line2D(
            [], [], color="black", marker="o", linestyle="None",
            label="Optimal solution does not contain all nodes",
        ),
        Line2D(
            [], [], color="black", marker="s", linestyle="None",
            label="Optimal solution contains all nodes",
        ),
    ])
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        frameon=False,
        fontsize=14,
        columnspacing=0.7,
        handlelength=1.2,
    )
    fig.tight_layout(pad=0.15, h_pad=0.1, rect=(0, 0, 1, 0.93))
    plt.savefig("runtime_comparison.png", dpi=300)
    #return fig, axs

def _matched_optimal_runtime_ratios(
    layout=None,
    radii=RS,
    optimality_tolerance=1e-9,
):
    """Return BnB/BnC runtime ratios for matched instances solved optimally."""
    radii = list(radii)
    bnb_by_instance = {}
    for key, result in bnb_results.items():
        parts = key.split("_")
        try:
            result_layout = "_".join(parts[:-2])
            t_max, radius = int(parts[-2]), float(parts[-1])
            lb, ub = float(result["lb"]), float(result["ub"])
            runtime = float(result["total_runtime"])
        except (IndexError, ValueError, KeyError, TypeError):
            continue
        if (layout is not None and result_layout != layout) or not any(
            np.isclose(radius, requested_radius) for requested_radius in radii
        ):
            continue
        if np.isclose(lb, ub, rtol=optimality_tolerance, atol=optimality_tolerance):
            bnb_by_instance[(result_layout, t_max, radius)] = runtime

    bnc_by_instance = {}
    for key, result in bnc_results.items():
        parts = key.split("_")
        try:
            result_layout = "_".join(parts[:-3])
            t_max, radius = int(parts[-3]), float(parts[-2])
            runtime = float(result["total_runtime"])
            if "gap" in result:
                gap = abs(float(result["gap"]))
            else:
                lb, ub = float(result["lb"]), float(result["ub"])
                gap = 0.0 if np.isclose(
                    lb, ub, rtol=optimality_tolerance, atol=optimality_tolerance
                ) else float("inf")
        except (IndexError, ValueError, KeyError, TypeError):
            continue
        if (layout is not None and result_layout != layout) or not any(
            np.isclose(radius, requested_radius) for requested_radius in radii
        ):
            continue
        instance = (result_layout, t_max, radius)
        candidate = (gap, runtime)
        if instance not in bnc_by_instance or candidate < bnc_by_instance[instance]:
            bnc_by_instance[instance] = candidate

    return {
        instance: bnb_runtime / bnc_by_instance[instance][1]
        for instance, bnb_runtime in bnb_by_instance.items()
        if instance in bnc_by_instance
        and bnc_by_instance[instance][0] <= optimality_tolerance
        and bnc_by_instance[instance][1] > 0
    }


def runtime_difference_statistics(layout=None, radii=RS, optimality_tolerance=1e-9):
    """Return mean/median percentage runtime savings of BnB over BnC.

    A BnC result is considered optimal when its reported gap is within
    ``optimality_tolerance`` (or its lower and upper bounds agree). If there
    are multiple BnC runs for an instance, the run with the smallest gap is
    selected, with runtime breaking ties. ``layout`` may restrict the results
    to one layout; ``radii`` controls which radii are included.
    """
    percentages = [
        100 * (1 - ratio)
        for ratio in _matched_optimal_runtime_ratios(
            layout=layout,
            radii=radii,
            optimality_tolerance=optimality_tolerance,
        ).values()
    ]
    return {
        "count": len(percentages),
        "mean": float(np.mean(percentages)) if percentages else None,
        "median": float(np.median(percentages)) if percentages else None,
    }


def generate_runtime_ratio_table(radii=RS, optimality_tolerance=1e-9):
    """Return a LaTeX matrix of median BnB/BnC ratios across T_max values.

    Only matched instances where both algorithms are optimal are included.
    For multiple BnC runs on an instance, the smallest-gap run is selected,
    with runtime breaking ties. Columns are layouts and rows are radii, each
    with an overall aggregate.
    """
    radii = list(radii)
    ratios_by_instance = _matched_optimal_runtime_ratios(
        radii=radii,
        optimality_tolerance=optimality_tolerance,
    )
    radii = sorted(radii)

    instance_types = [
        ("Set {}".format(layout.rsplit("_", 1)[-1]), layout)
        for layout in LAYOUTS
    ] + [("Overall", None)]
    table_rows = [
        r"\begin{table}",
        r"\centering",
        r"\begin{tabular}{c|cccc}",
        r"\toprule",
        "Radius & " + " & ".join(label for label, _ in instance_types) + r" \\",
        r"\midrule",
    ]

    def selected_ratios(layout, radius):
        return [
            ratio
            for (result_layout, _, result_radius), ratio in ratios_by_instance.items()
            if (layout is None or result_layout.startswith(layout + "_"))
            and (radius is None or np.isclose(result_radius, radius))
        ]

    row_definitions = [
        ("{:g}".format(radius), radius) for radius in radii
    ] + [("Overall", None)]
    for radius_label, radius in row_definitions:
        if radius is None:
            table_rows.append(r"\midrule")
        cells = [radius_label]
        for _, layout in instance_types:
            ratios = selected_ratios(layout, radius)
            cells.append("--" if not ratios else "{:.3f}".format(float(np.median(ratios))))
        table_rows.append(" & ".join(cells) + r" \\")
    table_rows.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Median BnB/BnC runtime ratio across $T_{\max}$ values for each "
        r"layout and radius. Overall values aggregate across all layouts and/or "
        r"radii as indicated. Only matched instances solved optimally by both "
        r"algorithms are included; "
        r"values below 1 indicate that branch-and-bound is faster.}",
        r"\label{tab:bnb_bnc_runtime_ratios}",
        r"\end{table}",
    ])
    return "\n".join(table_rows)


if __name__ == "__main__":
    plot_runtimes()
    #for layout in LAYOUTS + ["set_64", "set_66", "set_130"]:
    #    print(generate_bnb_results_table(layout, RS))
        
    print(generate_runtime_ratio_table())