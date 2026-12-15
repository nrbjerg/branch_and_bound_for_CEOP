import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Tuple
from matplotlib.patches import Rectangle
import numpy as np            

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import median_abs_deviation as mad

from library.CEOP.helpers import (
    PATH_TO_BNB_ABLATION_RESULTS,
    PATH_TO_BNB_RESULTS,
    PATH_TO_INSTANCES,
    TIME_LIMIT,
    compute_overlap_ratio,
    load_instance,
)


ABLATION_ASPECTS = ("completion", "infeasibility")
RESULT_FIELDS = ("lb", "ub", "total_runtime", "node_count")
GAP_TOLERANCE = 1e-9
DEFAULT_ABLATION_DIR = Path(PATH_TO_BNB_ABLATION_RESULTS)
DEFAULT_BASELINE_DIR = Path(PATH_TO_BNB_RESULTS)
DEFAULT_OUTPUT_DIR = DEFAULT_ABLATION_DIR / "analysis"
ResultKey = Tuple[str, float]


def load_results(directory: Path) -> Dict[ResultKey, Dict[str, float]]:
    """Load result JSON files, keyed by instance name and radius."""
    results: Dict[ResultKey, Dict[str, float]] = {}
    files = sorted(directory.glob("*.json"))
    if not files:
        raise FileNotFoundError("No result JSON files found in {}".format(directory))

    for path in files:
        try:
            instance, radius_text = path.stem.rsplit("_", 1)
            radius = float(radius_text)
        except ValueError as error:
            raise ValueError("Unexpected result filename: {}".format(path)) from error
        if not math.isfinite(radius):
            raise ValueError("Invalid radius in result filename: {}".format(path))

        try:
            with path.open(encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("Could not read result file: {}".format(path)) from error
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object in {}".format(path))

        result: Dict[str, float] = {}
        for field in RESULT_FIELDS:
            if field not in data:
                raise ValueError("Missing '{}' in {}".format(field, path))
            try:
                value = float(data[field])
            except (TypeError, ValueError) as error:
                raise ValueError("Invalid '{}' in {}".format(field, path)) from error
            if not math.isfinite(value):
                raise ValueError("Non-finite '{}' in {}".format(field, path))
            result[field] = value

        key = (instance, radius)
        if key in results:
            raise ValueError("Duplicate instance/radius result for {}".format(path))
        results[key] = result

    return results


def has_converged(result: Dict[str, float]) -> bool:
    """Return whether the lower and upper bounds indicate convergence."""
    return math.isclose(
        result["lb"],
        result["ub"],
        rel_tol=GAP_TOLERANCE,
        abs_tol=GAP_TOLERANCE,
    )


def summarize_runtime_wins(
    baseline: Dict[ResultKey, Dict[str, float]],
    not_completion: Dict[ResultKey, Dict[str, float]],
    not_lazy: Dict[ResultKey, Dict[str, float]],
) -> Dict[str, Dict[str, int]]:
    """Count runtime wins, using relative gaps when either run misses the time limit."""
    results_by_algorithm = {
        "baseline": baseline,
        "not_completion": not_completion,
        "not_lazy": not_lazy,
    }
    comparisons = (
        ("baseline", "not_completion"),
        ("baseline", "not_lazy"),
        ("not_completion", "not_lazy"),
    )
    summary: Dict[str, Dict[str, int]] = {}
    for left_name, right_name in comparisons:
        left_results = results_by_algorithm[left_name]
        right_results = results_by_algorithm[right_name]
        matched_keys = set(left_results) & set(right_results)
        pair_summary = {
            "{}_wins".format(left_name): 0,
            "{}_wins".format(right_name): 0,
            "ties": 0,
            "runtime_decisions": 0,
            "gap_decisions": 0,
            "matched_runs": len(matched_keys),
            "unmatched_runs": len(set(left_results) ^ set(right_results)),
        }
        for key in matched_keys:
            left = left_results[key]
            right = right_results[key]
            left_finished = (
                has_converged(left) and left["total_runtime"] <= TIME_LIMIT
            )
            right_finished = (
                has_converged(right) and right["total_runtime"] <= TIME_LIMIT
            )

            if left_finished and right_finished:
                pair_summary["runtime_decisions"] += 1
                left_runtime = min(left["total_runtime"], TIME_LIMIT)
                right_runtime = min(right["total_runtime"], TIME_LIMIT)
                if left_runtime < right_runtime:
                    pair_summary["{}_wins".format(left_name)] += 1
                elif right_runtime < left_runtime:
                    pair_summary["{}_wins".format(right_name)] += 1
                else:
                    pair_summary["ties"] += 1
            else:
                pair_summary["gap_decisions"] += 1
                left_gap = relative_gap_percent(left)
                right_gap = relative_gap_percent(right)
                if not math.isfinite(left_gap) or not math.isfinite(right_gap):
                    raise ValueError(
                        "Cannot compare non-finite relative gaps for {} and {}".format(
                            left_name, right_name
                        )
                    )
                if math.isclose(
                    left_gap,
                    right_gap,
                    rel_tol=GAP_TOLERANCE,
                    abs_tol=GAP_TOLERANCE,
                ):
                    pair_summary["ties"] += 1
                elif left_gap < right_gap:
                    pair_summary["{}_wins".format(left_name)] += 1
                else:
                    pair_summary["{}_wins".format(right_name)] += 1

        summary["{}_vs_{}".format(left_name, right_name)] = pair_summary
    return summary


def relative_gap_percent(result: Dict[str, float]) -> float:
    """Return the relative upper/lower-bound gap as a percentage."""
    upper_bound = result["ub"]
    if upper_bound == 0:
        return 0.0 if result["lb"] == 0 else float("nan")
    return max(0.0, upper_bound - result["lb"]) / abs(upper_bound) * 100


def compare_results(
    baseline: Dict[ResultKey, Dict[str, float]],
    ablation: Dict[ResultKey, Dict[str, float]],
    aspect: str,
) -> List[Dict[str, Any]]:
    """Build paired metrics for keys present in both result sets."""
    rows = []
    overlap_ratios: Dict[Tuple[str, float], float] = {}
    for instance, radius in sorted(set(baseline) & set(ablation)):
        base = baseline[(instance, radius)]
        removed = ablation[(instance, radius)]
        baseline_runtime = base["total_runtime"]
        baseline_nodes = base["node_count"]
        if baseline_runtime <= 0 or baseline_nodes <= 0:
            raise ValueError(
                "Baseline runtime and node count must be positive: {} r={}".format(
                    instance, radius
                )
            )
        key = (instance, radius)
        if key not in overlap_ratios:
            instance_path = Path(PATH_TO_INSTANCES) / "{}.txt".format(instance)
            points, _, _ = load_instance(str(instance_path))
            overlap_ratios[key] = compute_overlap_ratio(points, radius)
        rows.append(
            {
                "aspect_removed": aspect,
                "instance": instance,
                "radius": radius,
                "overlap_ratio": overlap_ratios[key],
                "baseline_runtime_s": baseline_runtime,
                "ablation_runtime_s": removed["total_runtime"],
                "runtime_ratio": removed["total_runtime"] / baseline_runtime,
                "runtime_change_pct": (
                    removed["total_runtime"] / baseline_runtime - 1
                )
                * 100,
                "baseline_node_count": int(baseline_nodes),
                "ablation_node_count": int(removed["node_count"]),
                "node_count_ratio": removed["node_count"] / baseline_nodes,
                "baseline_lb": base["lb"],
                "baseline_ub": base["ub"],
                "baseline_gap_pct": relative_gap_percent(base),
                "ablation_lb": removed["lb"],
                "ablation_ub": removed["ub"],
                "ablation_gap_pct": relative_gap_percent(removed),
            }
        )
    return rows


def generate_convergence_table(
    baseline: Dict[ResultKey, Dict[str, float]],
    ablations: Dict[str, Dict[ResultKey, Dict[str, float]]],
) -> str:
    """Return a LaTeX table for runs that timed out or have no result file."""
    results_by_algorithm = {"Baseline": baseline}
    results_by_algorithm.update(
        {
            "{} ablation".format(aspect): ablations.get(aspect, {})
            for aspect in ABLATION_ASPECTS
        }
    )

    def status(results: Dict[ResultKey, Dict[str, float]], key: ResultKey) -> str:
        result = results.get(key)
        if result is None:
            return "Missing"
        if not has_converged(result):
            return "Timed out"
        return "Converged"

    keys = set().union(*(set(results) for results in results_by_algorithm.values()))
    rows = []
    for instance, radius in sorted(keys):
        key = (instance, radius)
        statuses = [
            status(results, key) for results in results_by_algorithm.values()
        ]
        if all(run_status == "Converged" for run_status in statuses):
            continue
        escaped_instance = instance.replace("_", r"\_")
        rows.append(
            "{} & {:g} & {} \\\\".format(
                escaped_instance,
                radius,
                " & ".join(statuses),
            )
        )

    if not rows:
        rows.append(r"\multicolumn{5}{c}{All runs converged} \\")

    return "\n".join(
        [
            r"\begin{table}",
            r"\centering",
            r"\caption{Ablation runs that timed out or are missing.}",
            r"\label{tab:ablation-convergence}",
            r"\begin{tabular}{lrccc}",
            r"\toprule",
            r"Instance & $r$ & Baseline & Completion ablation & Infeasibility ablation \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def summarize_results(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Summarize paired runtime, search effort, and solution gaps by radius."""
    groups: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["aspect_removed"], row["radius"]), []).append(row)

    summary = []
    for (aspect, radius), group in sorted(groups.items()):
        summary.append(
            {
                "aspect_removed": aspect,
                "radius": radius,
                "n": len(group),
                "median_runtime_ratio": statistics.median(
                    row["runtime_ratio"] for row in group
                ),
                "mean_runtime_change_pct": statistics.mean(
                    row["runtime_change_pct"] for row in group
                ),
                "median_node_count_ratio": statistics.median(
                    row["node_count_ratio"] for row in group
                ),
                "baseline_optimal_fraction": statistics.mean(
                    row["baseline_gap_pct"] <= GAP_TOLERANCE for row in group
                ),
                "ablation_optimal_fraction": statistics.mean(
                    row["ablation_gap_pct"] <= GAP_TOLERANCE for row in group
                ),
                "median_baseline_gap_pct": statistics.median(
                    row["baseline_gap_pct"] for row in group
                ),
                "median_ablation_gap_pct": statistics.median(
                    row["ablation_gap_pct"] for row in group
                ),
            }
        )
    return summary


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty results table to {}".format(path))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_ratios(summary: List[Dict[str, Any]], output_dir: Path) -> None:
    """Plot median paired runtime ratios across radii."""
    field = "median_runtime_ratio"
    radii = sorted({row["radius"] for row in summary})
    fig, ax = plt.subplots(figsize=(8, 5))
    for aspect in ABLATION_ASPECTS:
        values = {
            row["radius"]: row[field]
            for row in summary
            if row["aspect_removed"] == aspect
        }
        present_radii = [radius for radius in radii if radius in values]
        if present_radii:
            ax.plot(
                present_radii,
                [values[radius] for radius in present_radii],
                marker="o",
                label=aspect,
            )
    ax.axhline(1.0, color="black", linewidth=1, linestyle="--")
    ax.set_xlabel("Radius")
    ax.set_ylabel("Median runtime ratio (ablated / baseline)")
    ax.set_title("Effect of removing branch-and-bound components")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Aspect removed")
    fig.tight_layout()
    fig.savefig(output_dir / "ablation_runtime_ratios.png", dpi=200)
    plt.close(fig)

def plot_runtimes_by_overlap_ratio(
    rows: List[Dict[str, Any]], output_dir: Path
) -> int:
    """Plot runtimes against overlap ratio by layout, separately and together."""
    layouts = sorted(
        {layout_name(row["instance"]) for row in rows},
        key=lambda layout: int(layout_title(layout).split()[-1]),
    )
    plt.style.use("seaborn-v0_8-ticks")
    plt.grid(visible=False)
    radii = sorted({row["radius"] for row in rows})
    radius_cmap = plt.get_cmap("tab10")
    radius_colors = {
        radius: radius_cmap(index % radius_cmap.N)
        for index, radius in enumerate(radii)
    }
    run_markers = {
        "completion": "D",
        "infeasibility": "x",
    }
    run_labels = {
        "completion": "$\\neg$Completion",
        "infeasibility": "$\\neg$Lazy",
    }
    run_line_styles = {
        "completion": "none",
        "infeasibility": "none",
    }

    def make_legend_handles(plot_rows):
        radius_handles = [
            Patch(
                facecolor=radius_colors[radius],
                edgecolor=radius_colors[radius],
                label="r={:g}".format(radius),
            )
            for radius in radii
            if any(row["radius"] == radius for row in plot_rows)
        ]
        aspect_handles = [
            Line2D(
                [0], [0],
                color="black",
                marker=run_markers[run_type],
                linestyle=run_line_styles[run_type],
                label=run_labels[run_type],
            )
            for run_type in ABLATION_ASPECTS
        ]
        return radius_handles, aspect_handles

    def add_legend_groups(fig, plot_rows, combined=False):
        radius_handles, aspect_handles = make_legend_handles(plot_rows)
        fig.suptitle(
            r"Color: Radius | Marker: Outlier for Ablated Algorithm",
            y=0.995,
        )
        if combined:
            separator = Line2D(
                [0], [0],
                color="black",
                marker="|",
                linestyle="None",
                markersize=14,
                label=" ",
            )
            fig.legend(
                handles=radius_handles + [separator] + aspect_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.96),
                ncol=len(radius_handles) + 1 + len(aspect_handles),
                fontsize=11,
                frameon=False,
                handlelength=2.0,
                handletextpad=0.4,
                columnspacing=0.8,
            )
        else:
            fig.legend(
                handles=radius_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.96),
                ncol=len(radius_handles),
                fontsize=11,
                frameon=False,
                handlelength=1.2,
            )
            fig.legend(
                handles=aspect_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.91),
                ncol=len(aspect_handles),
                fontsize=11,
                frameon=False,
                handlelength=2.8,
            )

    def plot_layout(ax, layout_rows, layout, label_axes=True):

        def half_boxplot(ax, data, run_type, color, center=0, width=0.5):
            q1, median, q3 = np.percentile(data, [25, 50, 75])
            iqr = q3 - q1
        
            lower = np.min(data[data >= q1 - 1.5 * iqr])
            upper = np.max(data[data <= q3 + 1.5 * iqr])
        
            # Box boundaries
            if run_type == "completion":
                x0, x1 = center - width, center
            else:
                x0, x1 = center, center + width
        
            # Half box
            ax.add_patch(Rectangle((x0, q1), x1 - x0, q3 - q1, facecolor=color, edgecolor="black", linewidth=1))
        
            # Median
            ax.plot([x0, x1], [median, median],
                    color="black", linewidth=1)
        
            # Whiskers
            ax.plot([center, center], [lower, q1],
                    color="black", linewidth=1)
            ax.plot([center, center], [q3, upper],
                    color="black", linewidth=1)
        
            # Whisker caps
            cap = width * 0.5
            cap_x = ([center-cap, center] if run_type == "completion"
                     else [center, center+cap])
        
            ax.plot(cap_x, [lower, lower], color="black", linewidth=0.8)
            ax.plot(cap_x, [upper, upper], color="black", linewidth=0.8)
        
            # Outliers
            outliers = data[
                (data < q1 - 1.5 * iqr) |
                (data > q3 + 1.5 * iqr)
            ]
        
            ax.scatter(np.full(len(outliers), center + width * 0.5 * (-1) ** int(run_type == "completion")), outliers, color=color, s=24, marker=run_markers[run_type])


        for run_type in ABLATION_ASPECTS:
            grouped_runtimes: Dict[float, List[float]] = {}
            for row in layout_rows:
                if row["aspect_removed"] == run_type:
                    grouped_runtimes.setdefault(
                        (row["overlap_ratio"], row["radius"]), []
                    ).append(row["ablation_runtime_s"] if row["aspect_removed"] == "completion" else row["baseline_runtime_s"])
                    #).append(row["runtime_ratio"])
            overlap_ratios = sorted(list({row["overlap_ratio"] for row in layout_rows if row["aspect_removed"] == run_type}))
            width = (overlap_ratios[1] - overlap_ratios[0]) / 3
            
            for (overlap_ratio, r), runtime_ratios_for_overlap_ratio in grouped_runtimes.items():
                half_boxplot(ax, np.array(runtime_ratios_for_overlap_ratio), run_type, radius_colors[r], center=overlap_ratio, width=width)

        #ax.axhline(
        #    1.0,
        #    color="black",
        #    linewidth=1,
        #    linestyle=":",
        #    zorder=0,
        #)
        if label_axes:
            ax.set_xlabel(r"Overlap Ratio $\varphi_{or}$")
            ax.set_ylabel(
                r"Runtime Ratio (Ablated / Baseline) [$\log_{10}$ Scale]"
            )
        ax.set_title(layout_title(layout))
        ax.set_yscale("log")
        ax.set_xticks(overlap_ratios)
        ax.set_xticklabels([f"{ratio:.3f}" for ratio in overlap_ratios])
        ax.grid(True, alpha=0.3)

    for layout in layouts:
        layout_rows = [
            row for row in rows if layout_name(row["instance"]) == layout
        ]
        fig, ax = plt.subplots(figsize=(9, 5))
        plot_layout(ax, layout_rows, layout)
        add_legend_groups(fig, layout_rows)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(
            output_dir / "ablation_runtimes_vs_overlap_{}.png".format(layout),
            dpi=200,
        )
        plt.close(fig)

    fig = plt.figure(figsize=(10, 6))
    grid = fig.add_gridspec(2, 6)
    axes = [
        fig.add_subplot(grid[0, 2 * index:2 * index + 2])
        for index in range(3)
    ]
    axes.extend(
        fig.add_subplot(grid[1, 3 * index:3 * index + 3])
        for index in range(2)
    )
    for ax, layout in zip(axes, layouts):
        layout_rows = [
            row for row in rows if layout_name(row["instance"]) == layout
        ]
        plot_layout(ax, layout_rows, layout, label_axes=False)

    fig.supxlabel(r"Overlap Ratio $\varphi_{or}$")
    fig.supylabel(r"Runtime (S) [$\log_{10}$ Scale]")
    add_legend_groups(fig, rows, combined=True)
    fig.tight_layout(rect=(0.0, 0.0, 1, 0.95))
    fig.savefig(
        output_dir / "ablation_runtimes_vs_overlap_all_layouts.png",
        dpi=200,
    )
    plt.close(fig)

    return len(layouts)


def plot_runtime_ratios_by_t_max(
    rows: List[Dict[str, Any]], output_dir: Path
) -> int:
    """Plot geometric mean runtime ratios against T_max by layout."""
    layouts = sorted(
        {layout_name(row["instance"]) for row in rows},
        key=lambda layout: int(layout_title(layout).split()[-1]),
    )
    plt.style.use("seaborn-v0_8-ticks")
    plt.grid(visible=False)
    run_colors = {
        "completion": "black",
        "infeasibility": "black",
    }
    run_markers = {
        "completion": "D",
        "infeasibility": "x",
    }
    run_line_styles = {
        "completion": "-",
        "infeasibility": "--",
    }
    run_labels = {
        "completion": "$\\neg$Completion",
        "infeasibility": "$\\neg$Lazy",
    }

    def make_legend_handles(plot_rows):
        aspect_handles = [
            Line2D(
                [0], [0],
                color=run_colors[run_type],
                marker=run_markers[run_type],
                linestyle=run_line_styles[run_type],
                label=run_labels[run_type],
            )
            for run_type in ABLATION_ASPECTS
            if any(row["aspect_removed"] == run_type for row in plot_rows)
        ]
        return aspect_handles

    def add_legend_groups(fig, plot_rows):
        aspect_handles = make_legend_handles(plot_rows)
        fig.suptitle(
            r"Marker / Line: Ablation",
            y=0.995,
        )
        fig.legend(
            handles=aspect_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.96),
            ncol=len(aspect_handles),
            fontsize=11,
            frameon=False,
            handlelength=2.8,
        )

    def plot_layout(ax, layout_rows, layout, label_axes=True):
        t_max_values = sorted(
            {instance_t_max(row["instance"]) for row in layout_rows}
        )

        grouped_ratios: Dict[Tuple[str, float], List[float]] = {}
        for row in layout_rows:
            key = (
                row["aspect_removed"],
                instance_t_max(row["instance"]),
            )
            grouped_ratios.setdefault(key, []).append(row["runtime_ratio"])

        for run_type in ABLATION_ASPECTS:
            geometric_means_by_t_max = {
                t_max: statistics.geometric_mean(ratios)
                for (aspect, t_max), ratios in grouped_ratios.items()
                if aspect == run_type
            }
            if not geometric_means_by_t_max:
                continue
            series_t_maxes = sorted(geometric_means_by_t_max)
            ax.plot(
                series_t_maxes,
                [
                    geometric_means_by_t_max[t_max]
                    for t_max in series_t_maxes
                ],
                color=run_colors[run_type],
                marker=run_markers[run_type],
                linestyle=run_line_styles[run_type],
                markersize=6,
                linewidth=1.5,
                label=run_labels[run_type],
            )

        if label_axes:
            ax.set_xlabel(r"$T_{\max}$")
            ax.set_ylabel(
                r"Geometric Mean Runtime Ratio (Ablated / Baseline) [$\log_{10}$ Scale]"
            )
        ax.set_title(layout_title(layout))
        ax.set_yscale("log")
        if not label_axes:
            ax.tick_params(axis="x", labelsize=8)
        ax.set_xticks(t_max_values)
        ax.set_xticklabels(
            ["{:g}".format(value) for value in t_max_values],
            rotation=45,
            ha="right",
        )
        ax.grid(True, alpha=0.3)

    for layout in layouts:
        layout_rows = [
            row for row in rows if layout_name(row["instance"]) == layout
        ]
        fig, ax = plt.subplots(figsize=(9, 5))
        plot_layout(ax, layout_rows, layout)
        add_legend_groups(fig, layout_rows)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(
            output_dir / "ablation_runtimes_vs_T_max_{}.png".format(layout),
            dpi=200,
        )
        plt.close(fig)

    fig = plt.figure(figsize=(10, 6))
    grid = fig.add_gridspec(2, 6)
    axes = [
        fig.add_subplot(grid[0, 2 * index:2 * index + 2])
        for index in range(3)
    ]
    axes.extend(
        fig.add_subplot(grid[1, 3 * index:3 * index + 3])
        for index in range(2)
    )
    for ax, layout in zip(axes, layouts):
        layout_rows = [
            row for row in rows if layout_name(row["instance"]) == layout
        ]
        plot_layout(ax, layout_rows, layout, label_axes=False)
    fig.supxlabel(r"$T_{\max}$")
    fig.supylabel(
        r"Geometric Mean Runtime Ratio (Ablated / Baseline) [$\log_{10}$ Scale]"
    )
    add_legend_groups(fig, rows)
    fig.tight_layout(rect=(0.0, 0.0, 1, 0.95))
    fig.savefig(
        output_dir / "ablation_runtimes_vs_T_max_all_layouts.png",
        dpi=200,
    )
    plt.close(fig)

    return len(layouts)


def plot_runtimes_by_overlap_ratio_old(
    rows: List[Dict[str, Any]], output_dir: Path
) -> int:
    """Plot runtimes against overlap ratio by layout, separately and together."""
    layouts = sorted(
        {layout_name(row["instance"]) for row in rows},
        key=lambda layout: int(layout_title(layout).split()[-1]),
    )
    plt.style.use("seaborn-v0_8-ticks")
    plt.grid(visible=False)
    radii = sorted({row["radius"] for row in rows})
    radius_cmap = plt.get_cmap("tab10")
    radius_colors = {
        radius: radius_cmap(index % radius_cmap.N)
        for index, radius in enumerate(radii)
    }
    run_markers = {
        "completion": "D",
        "infeasibility": "X",
    }
    run_line_styles = {
        "completion": "-",
        "infeasibility": "dashed",
    }
    run_labels = {
        "completion": "$\\neg$Completion",
        "infeasibility": "$\\neg$Lazy",
    }

    def make_legend_handles(plot_rows):
        radius_handles = [
            Patch(
                facecolor=radius_colors[radius],
                edgecolor=radius_colors[radius],
                label="r={:g}".format(radius),
            )
            for radius in radii
            if any(row["radius"] == radius for row in plot_rows)
        ]
        aspect_handles = [
            Line2D(
                [0], [0],
                color="black",
                marker=run_markers[run_type],
                linestyle=run_line_styles[run_type],
                label=run_labels[run_type],
            )
            for run_type in ABLATION_ASPECTS
        ]
        return radius_handles, aspect_handles

    def add_legend_groups(fig, plot_rows, combined=False):
        radius_handles, aspect_handles = make_legend_handles(plot_rows)
        fig.suptitle(
            r"Color: Radius | Marker / Line: Ablated Algorithm",
            y=0.995,
        )
        if combined:
            separator = Line2D(
                [0], [0],
                color="black",
                marker="|",
                linestyle="None",
                markersize=14,
                label=" ",
            )
            fig.legend(
                handles=radius_handles + [separator] + aspect_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.96),
                ncol=len(radius_handles) + 1 + len(aspect_handles),
                fontsize=11,
                frameon=False,
                handlelength=2.0,
                handletextpad=0.4,
                columnspacing=0.8,
            )
        else:
            fig.legend(
                handles=radius_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.96),
                ncol=len(radius_handles),
                fontsize=11,
                frameon=False,
                handlelength=1.2,
            )
            fig.legend(
                handles=aspect_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.91),
                ncol=len(aspect_handles),
                fontsize=11,
                frameon=False,
                handlelength=2.8,
            )

    def plot_layout(ax, layout_rows, layout, label_axes=True):
        run_rows = {
            aspect: [
                row for row in layout_rows
                if row["aspect_removed"] == aspect
            ]
            for aspect in ABLATION_ASPECTS
        }

        for run_type, series_rows in run_rows.items():
            runtime_ratios = [row["runtime_ratio"] for row in series_rows]
            if any(runtime_ratio <= 0 for runtime_ratio in runtime_ratios):
                raise ValueError(
                    "Runtime ratios must be positive for the log-scale plot "
                    "({})".format(layout_title(layout))
                )
            ax.scatter(
                [row["overlap_ratio"] for row in series_rows],
                runtime_ratios,
                color=[radius_colors[row["radius"]] for row in series_rows],
                marker=run_markers[run_type],
                s=36,
                alpha=0.65,
                zorder=3,
            )
            grouped_runtimes: Dict[float, List[float]] = {}
            for row, runtime_ratio in zip(series_rows, runtime_ratios):
                grouped_runtimes.setdefault(
                    row["overlap_ratio"], []
                ).append(runtime_ratio)
            overlap_ratios = sorted(grouped_runtimes)
            ax.plot(
                overlap_ratios,
                [
                    statistics.median(grouped_runtimes[overlap_ratio])
                    for overlap_ratio in overlap_ratios
                ],
                color="black",
                marker=run_markers[run_type],
                linestyle=run_line_styles[run_type],
                markersize=6,
                linewidth=1.5,
                zorder=4,
            )

        ax.axhline(
            1.0,
            color="black",
            linewidth=1,
            linestyle=":",
            zorder=2,
        )
        if label_axes:
            ax.set_xlabel(r"Overlap Ratio $\varphi_{or}$")
            ax.set_ylabel(
                r"Runtime Ratio (Ablated / Baseline) [$\log_{10}$ Scale]"
            )
        ax.set_title(layout_title(layout))
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    for layout in layouts:
        layout_rows = [
            row for row in rows if layout_name(row["instance"]) == layout
        ]
        fig, ax = plt.subplots(figsize=(9, 5))
        plot_layout(ax, layout_rows, layout)
        add_legend_groups(fig, layout_rows)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(
            output_dir / "ablation_runtimes_vs_overlap_{}.png".format(layout),
            dpi=200,
        )
        plt.close(fig)

    fig = plt.figure(figsize=(10, 6))
    grid = fig.add_gridspec(2, 6)
    axes = [
        fig.add_subplot(grid[0, 2 * index:2 * index + 2])
        for index in range(3)
    ]
    axes.extend(
        fig.add_subplot(grid[1, 3 * index:3 * index + 3])
        for index in range(2)
    )
    for ax, layout in zip(axes, layouts):
        layout_rows = [
            row for row in rows if layout_name(row["instance"]) == layout
        ]
        plot_layout(ax, layout_rows, layout, label_axes=False)
    fig.supxlabel(r"Overlap Ratio $\varphi_{or}$")
    fig.supylabel(r"Runtime Ratio (Ablated / Baseline) [$\log_{10}$ Scale]")
    add_legend_groups(fig, rows, combined=True)
    fig.tight_layout(rect=(0.0, 0.0, 1, 0.95))
    fig.savefig(
        output_dir / "ablation_runtimes_vs_overlap_all_layouts.png",
        dpi=200,
    )
    plt.close(fig)

    return len(layouts)


def layout_name(instance: str) -> str:
    """Return the common layout prefix for the supported instance names."""
    return "_".join(instance.split("_")[:3])


def layout_title(layout: str) -> str:
    """Return a short Set label for supported layout names."""
    if layout.startswith("tsiligirides_problem_"):
        set_number = layout.rsplit("_", 1)[-1]
    elif layout.startswith("set_"):
        set_number = layout.split("_")[1]
    else:
        raise ValueError("Unsupported layout name: {}".format(layout))
    return "Set {}".format(set_number)


def instance_t_max(instance: str) -> float:
    """Extract T_max from the supported instance naming conventions."""
    parts = instance.split("_")
    t_max_index = parts.index("budget") + 1 if "budget" in parts else 3
    try:
        t_max = float(parts[t_max_index])
    except (IndexError, ValueError) as error:
        raise ValueError("Could not extract T_max from instance {}".format(instance)) from error
    if not math.isfinite(t_max):
        raise ValueError("Invalid T_max in instance {}".format(instance))
    return t_max


def full_node_optimal_t_maxes(baseline_dir: Path) -> set[Tuple[str, float]]:
    """Find layouts/T_max values with full-node optimal solutions at every radius."""
    results_by_instance: Dict[str, List[bool]] = {}
    node_counts: Dict[str, int] = {}
    for path in sorted(baseline_dir.glob("*.json")):
        instance, _ = path.stem.rsplit("_", 1)
        try:
            with path.open(encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("Could not read result file: {}".format(path)) from error
        if not isinstance(data, dict) or not isinstance(data.get("incumbent"), list):
            raise ValueError("Expected an incumbent route in {}".format(path))
        if "lb" not in data or "ub" not in data:
            raise ValueError("Missing optimality bounds in {}".format(path))

        if instance not in node_counts:
            instance_path = Path(PATH_TO_INSTANCES) / "{}.txt".format(instance)
            points, _, _ = load_instance(str(instance_path))
            node_counts[instance] = len(points)

        results_by_instance.setdefault(instance, []).append(
            math.isclose(
                float(data["lb"]),
                float(data["ub"]),
                rel_tol=GAP_TOLERANCE,
                abs_tol=GAP_TOLERANCE,
            )
            and len(data["incumbent"]) == node_counts[instance]
        )

    results_by_layout_t_max: Dict[Tuple[str, float], List[bool]] = {}
    for instance, radius_results in results_by_instance.items():
        key = (layout_name(instance), instance_t_max(instance))
        results_by_layout_t_max.setdefault(key, []).extend(radius_results)
    return {
        key for key, radius_results in results_by_layout_t_max.items()
        if radius_results and all(radius_results)
    }


def plot_ratios_by_layout(
    rows: List[Dict[str, Any]],
    output_dir: Path,
    full_node_t_maxes: set[Tuple[str, float]],
) -> int:
    """Plot median runtime ratios against T_max, with one figure per layout."""
    groups: Dict[Tuple[str, str, float], List[float]] = {}
    for row in rows:
        key = (
            layout_name(row["instance"]),
            row["aspect_removed"],
            instance_t_max(row["instance"]),
        )
        groups.setdefault(key, []).append(row["runtime_ratio"])

    layouts = sorted({layout for layout, _, _ in groups})
    for layout in layouts:
        fig, ax = plt.subplots(figsize=(8, 5))
        for aspect in ABLATION_ASPECTS:
            values = {
                t_max: statistics.median(groups[(layout, aspect, t_max)])
                for group_layout, group_aspect, t_max in groups
                if group_layout == layout and group_aspect == aspect
            }
            if values:
                t_max_values = sorted(values)
                ax.plot(
                    t_max_values,
                    [values[t_max] for t_max in t_max_values],
                    marker="o",
                    label=aspect,
                )
        marked_t_maxes = sorted(
            t_max for marked_layout, t_max in full_node_t_maxes
            if marked_layout == layout
        )
        for t_max in marked_t_maxes:
            ax.axvline(t_max, color="tab:green", linestyle=":", alpha=0.6)
        if marked_t_maxes:
            ax.scatter(
                marked_t_maxes,
                [0.97] * len(marked_t_maxes),
                transform=ax.get_xaxis_transform(),
                marker="*",
                color="tab:green",
                edgecolors="black",
                linewidths=0.4,
                s=110,
                zorder=5,
                label="Full-node optimal at all radii",
            )
        ax.axhline(1.0, color="black", linewidth=1, linestyle="--")
        ax.set_xlabel(r"$T_{\max}$")
        ax.set_ylabel("Median runtime ratio (ablated / baseline)")
        ax.set_title("Effect of removing branch-and-bound components\n{}".format(layout))
        ax.grid(True, alpha=0.3)
        ax.legend(title="Aspect removed")
        fig.tight_layout()
        fig.savefig(
            output_dir / "ablation_runtime_ratios_by_T_max_{}.png".format(layout),
            dpi=200,
        )
        plt.close(fig)
    return len(layouts)


def plot_node_count_boxplots(
    rows: List[Dict[str, Any]], output_dir: Path
) -> int:
    """Plot node-count ratios in layout-by-ablation subplots."""
    boxplot_path = output_dir / "ablation_node_count_boxplots.png"
    groups: Dict[Tuple[str, str, float], List[float]] = {}
    for row in rows:
        key = (
            layout_name(row["instance"]),
            row["aspect_removed"],
            row["radius"],
        )
        groups.setdefault(key, []).append(row["node_count_ratio"])

    layouts = sorted({layout for layout, _, _ in groups})
    radii = sorted({radius for _, _, radius in groups})
    if not layouts or not radii:
        raise ValueError("No node-count ratios available for box plots")

    fig, axes = plt.subplots(
        len(layouts),
        len(ABLATION_ASPECTS),
        figsize=(15, 3.5 * len(layouts)),
        squeeze=False,
    )
    for column, aspect in enumerate(ABLATION_ASPECTS):
        axes[0, column].set_title(aspect)

    for row_index, layout in enumerate(layouts):
        for column, aspect in enumerate(ABLATION_ASPECTS):
            ax = axes[row_index, column]
            plot_radii = [
                radius
                for radius in radii
                if (layout, aspect, radius) in groups
            ]
            if plot_radii:
                ax.boxplot(
                    [groups[(layout, aspect, radius)] for radius in plot_radii],
                    positions=list(range(1, len(plot_radii) + 1)),
                    tick_labels=["{:g}".format(radius) for radius in plot_radii],
                    showfliers=True,
                )
            ax.axhline(1.0, color="black", linewidth=1, linestyle="--")
            ax.grid(True, axis="y", alpha=0.3)
            if column == 0:
                ax.set_ylabel(
                    "{}\nNode-count ratio\n(ablated / baseline)".format(layout)
                )
            ax.set_xlabel("Radius")

    fig.suptitle("Node-count ratios by layout, ablation, and radius", y=1.002)
    fig.tight_layout()
    fig.savefig(boxplot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return len(layouts) * len(ABLATION_ASPECTS)


def analyze(
    ablation_dir: Path = DEFAULT_ABLATION_DIR,
    baseline_dir: Path = DEFAULT_BASELINE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Analyze the ablation runs and write paired CSV tables and plots."""
    baseline = load_results(baseline_dir)
    all_rows: List[Dict[str, Any]] = []
    ablations: Dict[str, Dict[ResultKey, Dict[str, float]]] = {}
    for aspect in ABLATION_ASPECTS:
        ablation = load_results(ablation_dir / aspect)
        ablations[aspect] = ablation
        rows = compare_results(baseline, ablation, aspect)
        if not rows:
            raise ValueError("No baseline/ablation results match for {}".format(aspect))
        unmatched = len(set(baseline) ^ set(ablation))
        if unmatched:
            print(
                "{}: {} baseline/ablation keys are unmatched and excluded".format(
                    aspect, unmatched
                )
            )
        all_rows.extend(rows)

    summary = summarize_results(all_rows)
    runtime_summary = summarize_runtime_wins(
        baseline,
        ablations["completion"],
        ablations["infeasibility"],
    )
    algorithm_names = {
        "baseline": "Baseline",
        "not_completion": "Not completion",
        "not_lazy": "Not lazy",
    }
    print("Pairwise runtime wins (four-hour limit):")
    for comparison, counts in runtime_summary.items():
        left, right = comparison.split("_vs_", 1)
        print(
            "  {} vs {} ({} matched, {} unmatched): {} wins {}, {} wins {}, "
            "{} ties; {} decided by runtime, {} decided by gap".format(
                algorithm_names[left],
                algorithm_names[right],
                counts["matched_runs"],
                counts["unmatched_runs"],
                algorithm_names[left],
                counts["{}_wins".format(left)],
                algorithm_names[right],
                counts["{}_wins".format(right)],
                counts["ties"],
                counts["runtime_decisions"],
                counts["gap_decisions"],
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "ablation_paired_results.csv", all_rows)
    write_csv(output_dir / "ablation_summary.csv", summary)
    convergence_table = generate_convergence_table(baseline, ablations)
    (output_dir / "ablation_convergence.tex").write_text(
        convergence_table, encoding="utf-8"
    )
    plot_ratios(summary, output_dir)
    runtime_plot_count = plot_runtimes_by_overlap_ratio(all_rows, output_dir)
    print(
        "Wrote {} per-layout and one combined runtime-vs-overlap plot to {}".format(
            runtime_plot_count, output_dir
        )
    )
    t_max_runtime_plot_count = plot_runtime_ratios_by_t_max(all_rows, output_dir)
    print(
        "Wrote {} per-layout and one combined runtime-vs-T_max plot to {}".format(
            t_max_runtime_plot_count, output_dir
        )
    )
    full_node_t_maxes = full_node_optimal_t_maxes(baseline_dir)
    layout_plot_count = plot_ratios_by_layout(
        all_rows, output_dir, full_node_t_maxes
    )
    plot_count = plot_node_count_boxplots(all_rows, output_dir)
    print("Wrote {} T_max runtime-ratio plots to {}".format(layout_plot_count, output_dir))
    print("Wrote {} node-count box-plot subplots to {}".format(plot_count, output_dir))
    return all_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-dir", type=Path, default=DEFAULT_ABLATION_DIR)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    rows, summary = analyze(args.ablation_dir, args.baseline_dir, args.output_dir)
    print(
        "Analyzed {} matched runs; wrote {} summary groups to {}".format(
            len(rows), len(summary), args.output_dir
        )
    )


if __name__ == "__main__":
    main()
