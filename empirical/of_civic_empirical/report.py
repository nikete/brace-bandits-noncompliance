from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from of_civic_empirical.benchmark import build_track
from of_civic_empirical.runner import run_agent
from of_civic_empirical.scenarios import ScenarioSpec, scenario_catalog

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid")


SCENARIO_LABELS = {
    "direct_control_equivalence": "Direct control",
    "strong_iv_easy": "Strong IV",
    "private_signal_operational": "Private signal",
    "weak_iv_abstention": "Weak IV",
    "weak_iv_small_gap": "Weak IV + small gap",
    "operational_structural_tradeoff": "REC/TRT tradeoff",
    "workflow_redesign_future_control": "Workflow redesign",
    "harmful_actual_trap": "Actual trap",
    "rectangular_overidentified": "Rectangular",
    "weak_iv_rescued_by_extra_instrument": "Rescued IV",
    "homogeneity_violation": "Homogeneity fail",
    "rare_context": "Rare context",
}

ALGORITHM_LABELS = {
    "BRACE-REC": "BRACE-REC",
    "BRACE-REC-FAST": "BRACE-REC-FAST",
    "BRACE-TRT": "BRACE-TRT",
    "BRACE-TRT-FAST": "BRACE-TRT-FAST",
    "BRACE-TRT-Partial": "BRACE-TRT-Partial",
    "BRACE-INF": "BRACE-INF",
    "BRACE-INF-Partial": "BRACE-INF-Partial",
    "RECERT": "RECERT",
    "Actual-UCB": "Actual-UCB",
    "Chosen-UCB": "Chosen-UCB",
    "Comply-UCB": "Comply-UCB",
    "HierarchicalBandit": "Hierarchical",
    "ThompsonBounded": "Thompson",
    "2SLS-adaptive": "2SLS-adapt",
    "2SLS-epsilon-decay": "2SLS-eps",
    "2SLS-fixed-schedule": "2SLS-fixed",
    "Naive-Structural-Intervals": "Naive",
}

ALGORITHM_COLORS = {
    "RECERT": "#2a6f97",
    "Chosen-UCB": "#4c956c",
    "Actual-UCB": "#d1495b",
    "BRACE-TRT": "#2a6f97",
    "2SLS-epsilon-decay": "#4c956c",
    "BRACE-INF": "#2a6f97",
    "BRACE-INF-Partial": "#f4a261",
}

METRIC_STYLE = {
    "mean_estimated_primary_value": {"cmap": "YlGnBu", "label": "Higher is better", "range": (0.0, 1.0)},
    "mean_deployed_primary_value": {"cmap": "YlGnBu", "label": "Higher is better", "range": (0.0, 1.0)},
    "mean_rec_deployed_value": {"cmap": "YlGnBu", "label": "Higher is better", "range": (0.0, 1.0)},
    "coverage_rate": {"cmap": "YlGnBu", "label": "Coverage", "range": (0.0, 1.0)},
    "mean_certified_share": {"cmap": "YlGnBu", "label": "Certified share", "range": (0.0, 1.0)},
    "estimated_optimal_rate": {"cmap": "YlGnBu", "label": "Optimal-policy rate", "range": (0.0, 1.0)},
    "deployed_optimal_rate": {"cmap": "YlGnBu", "label": "Optimal deployment rate", "range": (0.0, 1.0)},
    "abstention_rate": {"cmap": "YlOrRd", "label": "Higher is worse", "range": (0.0, 1.0)},
    "trt_abstention_rate": {"cmap": "YlOrRd", "label": "Higher is worse", "range": (0.0, 1.0)},
    "wrong_nonabstain_rate": {"cmap": "YlOrRd", "label": "Higher is worse", "range": (0.0, 1.0)},
}


def _policy_actions(policy) -> list[int] | None:
    if policy is None:
        return None
    return list(policy.actions)


def _policy_key(policy) -> tuple[int, ...] | None:
    if policy is None:
        return None
    return tuple(policy.actions)


def _policy_fits_action_space(policy, *, num_actions: int) -> bool:
    return policy is not None and all(0 <= action < num_actions for action in policy.actions)


def _track_primary_value(env, track_name: str, policy) -> float | None:
    if policy is None:
        return None
    if track_name == "REC":
        return env.exact_rec_value(policy)
    if track_name in {"TRT", "INF"}:
        if not _policy_fits_action_space(policy, num_actions=env.num_treatments):
            return None
        return env.exact_trt_value(policy)
    raise ValueError(f"Unknown track: {track_name}")


def _track_secondary_value(env, track_name: str, policy) -> float | None:
    if policy is None:
        return None
    if track_name == "REC":
        if not _policy_fits_action_space(policy, num_actions=env.num_treatments):
            return None
        return env.exact_trt_value(policy)
    if track_name in {"TRT", "INF"}:
        if not _policy_fits_action_space(policy, num_actions=env.num_recommendations):
            return None
        return env.exact_rec_value(policy)
    raise ValueError(f"Unknown track: {track_name}")


def _mean(values: list[float | None]) -> float | None:
    observed = [value for value in values if value is not None]
    if not observed:
        return None
    return float(np.mean(observed))


def _std(values: list[float | None]) -> float | None:
    observed = [value for value in values if value is not None]
    if not observed:
        return None
    return float(np.std(observed))


def _top_policies(counter: Counter[tuple[int, ...] | None], limit: int = 3) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for policy, count in counter.most_common(limit):
        rows.append({"policy": None if policy is None else list(policy), "count": count})
    return rows


def _evaluate_decision_track(
    *,
    scenario: ScenarioSpec,
    track_name: str,
    seeds: int,
    horizon: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    env = scenario.builder()
    best_primary_policy = (
        env.best_recommendation_policy() if track_name == "REC" else env.best_treatment_policy()
    )
    best_primary_key = tuple(best_primary_policy.actions)
    run_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for algorithm_name, builder in build_track(track_name, env).items():
        estimated_primary_values: list[float | None] = []
        estimated_secondary_values: list[float | None] = []
        deployed_primary_values: list[float | None] = []
        deployed_secondary_values: list[float | None] = []
        operational_regrets: list[float] = []
        stop_times: list[int] = []
        estimated_policy_counter: Counter[tuple[int, ...] | None] = Counter()
        deployed_policy_counter: Counter[tuple[int, ...] | None] = Counter()
        estimated_optimal_count = 0
        deployed_optimal_count = 0
        abstention_count = 0
        wrong_nonabstain_count = 0

        for seed in range(seeds):
            agent = builder()
            result = run_agent(env=env, agent=agent, horizon=horizon, seed=seed)

            estimated_policy = result.final_recommendation_policy or result.final_treatment_policy
            deployed_policy = result.deployed_recommendation_policy or result.deployed_treatment_policy
            estimated_primary_value = _track_primary_value(env, track_name, estimated_policy)
            estimated_secondary_value = _track_secondary_value(env, track_name, estimated_policy)
            deployed_primary_value = _track_primary_value(env, track_name, deployed_policy)
            deployed_secondary_value = _track_secondary_value(env, track_name, deployed_policy)
            stop_time = result.commit_time if track_name == "REC" else result.identification_time
            estimated_policy_key = _policy_key(estimated_policy)
            deployed_policy_key = _policy_key(deployed_policy)

            estimated_primary_values.append(estimated_primary_value)
            estimated_secondary_values.append(estimated_secondary_value)
            deployed_primary_values.append(deployed_primary_value)
            deployed_secondary_values.append(deployed_secondary_value)
            operational_regrets.append(result.operational_regret)
            if stop_time is not None:
                stop_times.append(stop_time)

            estimated_policy_counter[estimated_policy_key] += 1
            deployed_policy_counter[deployed_policy_key] += 1
            estimated_optimal_count += int(estimated_policy_key == best_primary_key)
            if deployed_policy is None:
                abstention_count += 1
            else:
                deployed_optimal = deployed_policy_key == best_primary_key
                deployed_optimal_count += int(deployed_optimal)
                wrong_nonabstain_count += int(not deployed_optimal)

            run_rows.append(
                {
                    "scenario": scenario.name,
                    "track": track_name,
                    "algorithm": algorithm_name,
                    "seed": seed,
                    "horizon": horizon,
                    "estimated_policy": json.dumps(_policy_actions(estimated_policy)),
                    "deployed_policy": json.dumps(_policy_actions(deployed_policy)),
                    "estimated_primary_value": estimated_primary_value,
                    "estimated_secondary_value": estimated_secondary_value,
                    "deployed_primary_value": deployed_primary_value,
                    "deployed_secondary_value": deployed_secondary_value,
                    "operational_regret": result.operational_regret,
                    "stop_time": stop_time,
                    "abstained": int(deployed_policy is None),
                    "estimated_optimal": int(estimated_policy_key == best_primary_key),
                    "deployed_optimal": int(deployed_policy_key == best_primary_key)
                    if deployed_policy is not None
                    else 0,
                    "wrong_nonabstain": int(deployed_policy is not None and deployed_policy_key != best_primary_key),
                }
            )

        summary_rows.append(
            {
                "scenario": scenario.name,
                "track": track_name,
                "algorithm": algorithm_name,
                "description": scenario.description,
                "highlight": scenario.highlight,
                "seeds": seeds,
                "horizon": horizon,
                "mean_estimated_primary_value": _mean(estimated_primary_values),
                "mean_estimated_secondary_value": _mean(estimated_secondary_values),
                "mean_deployed_primary_value": _mean(deployed_primary_values),
                "mean_deployed_secondary_value": _mean(deployed_secondary_values),
                "mean_operational_regret": _mean(operational_regrets),
                "std_operational_regret": _std(operational_regrets),
                "estimated_optimal_rate": estimated_optimal_count / seeds,
                "deployed_optimal_rate": deployed_optimal_count / seeds,
                "abstention_rate": abstention_count / seeds,
                "wrong_nonabstain_rate": wrong_nonabstain_count / seeds,
                "mean_stop_time": _mean(stop_times),
                "top_estimated_policies": json.dumps(_top_policies(estimated_policy_counter)),
                "top_deployed_policies": json.dumps(_top_policies(deployed_policy_counter)),
            }
        )

    return summary_rows, run_rows


def _evaluate_inference_track(
    *,
    scenario: ScenarioSpec,
    seeds: int,
    horizon: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    env = scenario.builder()
    best_policy = env.best_treatment_policy()
    best_value = env.exact_trt_value(best_policy)
    run_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for algorithm_name, builder in build_track("INF", env).items():
        coverage: list[float] = []
        widths: list[float] = []
        certified_shares: list[float] = []
        estimated_values: list[float | None] = []

        for seed in range(seeds):
            agent = builder()
            result = run_agent(env=env, agent=agent, horizon=horizon, seed=seed)
            estimated_policy = result.final_treatment_policy
            estimated_value = env.exact_trt_value(estimated_policy) if estimated_policy is not None else None
            estimated_values.append(estimated_value)

            interval_lower = None
            interval_upper = None
            interval_width = None
            covered = None
            certified_share = None
            if getattr(agent, "last_snapshot", None) is not None and hasattr(agent.last_snapshot, "policy_bounds"):
                interval = agent.last_snapshot.policy_bounds[best_policy]
                interval_lower = interval.lower
                interval_upper = interval.upper
                interval_width = interval.upper - interval.lower
                covered = int(interval.lower <= best_value <= interval.upper)
                certified_share = sum(1 for value in agent.last_snapshot.certified.values() if value) / len(
                    agent.last_snapshot.certified
                )
                coverage.append(float(covered))
                widths.append(interval_width)
                certified_shares.append(certified_share)

            run_rows.append(
                {
                    "scenario": scenario.name,
                    "track": "INF",
                    "algorithm": algorithm_name,
                    "seed": seed,
                    "horizon": horizon,
                    "estimated_policy": json.dumps(_policy_actions(estimated_policy)),
                    "estimated_primary_value": estimated_value,
                    "interval_lower": interval_lower,
                    "interval_upper": interval_upper,
                    "interval_width": interval_width,
                    "covered_best_policy": covered,
                    "certified_share": certified_share,
                }
            )

        summary_rows.append(
            {
                "scenario": scenario.name,
                "track": "INF",
                "algorithm": algorithm_name,
                "description": scenario.description,
                "highlight": scenario.highlight,
                "seeds": seeds,
                "horizon": horizon,
                "mean_estimated_primary_value": _mean(estimated_values),
                "coverage_rate": _mean(coverage),
                "mean_interval_width": _mean(widths),
                "mean_certified_share": _mean(certified_shares),
            }
        )

    return summary_rows, run_rows


def _evaluate_joint_track(
    *,
    scenario: ScenarioSpec,
    seeds: int,
    horizon: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    env = scenario.builder()
    best_rec_policy = env.best_recommendation_policy()
    best_trt_policy = env.best_treatment_policy()
    best_rec_key = tuple(best_rec_policy.actions)
    best_trt_key = tuple(best_trt_policy.actions)
    run_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for algorithm_name, builder in build_track("RECERT", env).items():
        rec_estimated_values: list[float | None] = []
        rec_deployed_values: list[float | None] = []
        trt_estimated_values: list[float | None] = []
        trt_deployed_values: list[float | None] = []
        operational_regrets: list[float] = []
        trt_stop_times: list[int] = []
        trt_interval_widths: list[float] = []
        trt_certified_shares: list[float] = []
        rec_estimated_optimal = 0
        rec_deployed_optimal = 0
        trt_estimated_optimal = 0
        trt_deployed_optimal = 0
        trt_abstentions = 0

        for seed in range(seeds):
            agent = builder()
            result = run_agent(env=env, agent=agent, horizon=horizon, seed=seed)

            estimated_rec_policy = result.final_recommendation_policy
            deployed_rec_policy = result.deployed_recommendation_policy
            estimated_trt_policy = result.final_treatment_policy
            deployed_trt_policy = result.deployed_treatment_policy

            rec_estimated_value = _track_primary_value(env, "REC", estimated_rec_policy)
            rec_deployed_value = _track_primary_value(env, "REC", deployed_rec_policy)
            trt_estimated_value = _track_primary_value(env, "TRT", estimated_trt_policy)
            trt_deployed_value = _track_primary_value(env, "TRT", deployed_trt_policy)

            rec_estimated_values.append(rec_estimated_value)
            rec_deployed_values.append(rec_deployed_value)
            trt_estimated_values.append(trt_estimated_value)
            trt_deployed_values.append(trt_deployed_value)
            operational_regrets.append(result.operational_regret)

            estimated_rec_key = _policy_key(estimated_rec_policy)
            deployed_rec_key = _policy_key(deployed_rec_policy)
            estimated_trt_key = _policy_key(estimated_trt_policy)
            deployed_trt_key = _policy_key(deployed_trt_policy)

            rec_estimated_optimal += int(estimated_rec_key == best_rec_key)
            rec_deployed_optimal += int(deployed_rec_key == best_rec_key)
            trt_estimated_optimal += int(estimated_trt_key == best_trt_key)
            if deployed_trt_policy is None:
                trt_abstentions += 1
            else:
                trt_deployed_optimal += int(deployed_trt_key == best_trt_key)
            if result.identification_time is not None:
                trt_stop_times.append(result.identification_time)

            interval_width = None
            certified_share = None
            snapshot = getattr(agent, "last_snapshot", None)
            if snapshot is not None and hasattr(snapshot, "policy_bounds"):
                interval = snapshot.policy_bounds[best_trt_policy]
                interval_width = interval.upper - interval.lower
                certified_share = sum(1 for value in snapshot.certified.values() if value) / len(snapshot.certified)
                trt_interval_widths.append(interval_width)
                trt_certified_shares.append(certified_share)

            run_rows.append(
                {
                    "scenario": scenario.name,
                    "track": "RECERT",
                    "algorithm": algorithm_name,
                    "seed": seed,
                    "horizon": horizon,
                    "estimated_rec_policy": json.dumps(_policy_actions(estimated_rec_policy)),
                    "deployed_rec_policy": json.dumps(_policy_actions(deployed_rec_policy)),
                    "estimated_trt_policy": json.dumps(_policy_actions(estimated_trt_policy)),
                    "deployed_trt_policy": json.dumps(_policy_actions(deployed_trt_policy)),
                    "rec_estimated_value": rec_estimated_value,
                    "rec_deployed_value": rec_deployed_value,
                    "trt_estimated_value": trt_estimated_value,
                    "trt_deployed_value": trt_deployed_value,
                    "operational_regret": result.operational_regret,
                    "trt_stop_time": result.identification_time,
                    "trt_abstained": int(deployed_trt_policy is None),
                    "trt_interval_width": interval_width,
                    "trt_certified_share": certified_share,
                }
            )

        summary_rows.append(
            {
                "scenario": scenario.name,
                "track": "RECERT",
                "algorithm": algorithm_name,
                "description": scenario.description,
                "highlight": scenario.highlight,
                "seeds": seeds,
                "horizon": horizon,
                "mean_rec_estimated_value": _mean(rec_estimated_values),
                "mean_rec_deployed_value": _mean(rec_deployed_values),
                "mean_trt_estimated_value": _mean(trt_estimated_values),
                "mean_trt_deployed_value": _mean(trt_deployed_values),
                "mean_operational_regret": _mean(operational_regrets),
                "rec_estimated_optimal_rate": rec_estimated_optimal / seeds,
                "rec_deployed_optimal_rate": rec_deployed_optimal / seeds,
                "trt_estimated_optimal_rate": trt_estimated_optimal / seeds,
                "trt_deployed_optimal_rate": trt_deployed_optimal / seeds,
                "trt_abstention_rate": trt_abstentions / seeds,
                "mean_trt_stop_time": _mean(trt_stop_times),
                "mean_trt_interval_width": _mean(trt_interval_widths),
                "mean_trt_certified_share": _mean(trt_certified_shares),
            }
        )

    return summary_rows, run_rows


def evaluate_study(
    *,
    scenario_names: list[str] | None = None,
    seeds_override: int | None = None,
    horizon_override: int | None = None,
) -> dict[str, object]:
    catalog = scenario_catalog()
    selected_names = scenario_names or list(catalog.keys())
    summary_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []
    scenarios_metadata: list[dict[str, object]] = []

    for name in selected_names:
        scenario = catalog[name]
        seeds = seeds_override or scenario.default_seeds
        horizon = horizon_override or scenario.default_horizon
        scenarios_metadata.append(
            {
                "name": scenario.name,
                "description": scenario.description,
                "highlight": scenario.highlight,
                "seeds": seeds,
                "horizon": horizon,
                "tracks": list(scenario.tracks),
            }
        )
        for track_name in scenario.tracks:
            if track_name == "INF":
                track_summary_rows, track_run_rows = _evaluate_inference_track(
                    scenario=scenario,
                    seeds=seeds,
                    horizon=horizon,
                )
            elif track_name == "RECERT":
                track_summary_rows, track_run_rows = _evaluate_joint_track(
                    scenario=scenario,
                    seeds=seeds,
                    horizon=horizon,
                )
            else:
                track_summary_rows, track_run_rows = _evaluate_decision_track(
                    scenario=scenario,
                    track_name=track_name,
                    seeds=seeds,
                    horizon=horizon,
                )
            summary_rows.extend(track_summary_rows)
            run_rows.extend(track_run_rows)

    return {
        "scenarios": scenarios_metadata,
        "summary_rows": summary_rows,
        "run_rows": run_rows,
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _ordered_unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _display_scenario(name: str) -> str:
    return SCENARIO_LABELS.get(name, name.replace("_", " "))


def _display_algorithm(name: str) -> str:
    return ALGORITHM_LABELS.get(name, name)


def _metric_style(metric: str, values: np.ndarray) -> tuple[str, str, float, float]:
    style = METRIC_STYLE.get(metric, {})
    cmap = style.get("cmap", "YlGnBu")
    label = style.get("label", "Value")
    value_range = style.get("range")
    if value_range is not None:
        return cmap, label, float(value_range[0]), float(value_range[1])

    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return cmap, label, 0.0, 1.0
    vmax = float(np.max(finite))
    return cmap, label, 0.0, max(vmax * 1.05, 1e-9)


def _plot_single_algorithm_bar(
    *,
    data: pd.DataFrame,
    title: str,
    output_path: Path,
) -> None:
    if data.empty:
        return
    algorithm = data.index[0]
    series = data.iloc[0]
    x = np.arange(len(series))
    values = series.to_numpy(dtype=float)
    cmap, _, vmin, vmax = _metric_style("", values)
    colors = plt.get_cmap(cmap)(np.clip((values - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0))

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x, values, color=colors, edgecolor="#274c77", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([_display_scenario(name) for name in series.index], rotation=35, ha="right")
    ax.set_ylim(vmin, vmax if vmax > vmin else vmin + 1.0)
    ax.set_title(f"{title}\n{_display_algorithm(algorithm)}", loc="left", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#d8dee9", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_metric_heatmap(
    *,
    data: pd.DataFrame,
    metric: str,
    title: str,
    output_path: Path,
) -> None:
    if data.empty:
        return

    matrix = data.to_numpy(dtype=float)
    cmap_name, colorbar_label, vmin, vmax = _metric_style(metric, matrix)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color="#f1f3f5")

    fig_width = max(9.0, data.shape[1] * 0.82)
    fig_height = max(3.6, data.shape[0] * 0.62 + 1.4)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    image = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(data.shape[1]))
    ax.set_yticks(np.arange(data.shape[0]))
    ax.set_xticklabels([_display_scenario(name) for name in data.columns], rotation=35, ha="right")
    ax.set_yticklabels([_display_algorithm(name) for name in data.index])
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold")

    ax.set_xticks(np.arange(-0.5, data.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, data.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    missing = np.argwhere(~np.isfinite(matrix))
    for row_index, column_index in missing:
        ax.text(column_index, row_index, "NA", ha="center", va="center", color="#6c757d", fontsize=8)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    colorbar.set_label(colorbar_label)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_metric(
    *,
    data: pd.DataFrame,
    metric: str,
    title: str,
    output_path: Path,
) -> None:
    if data.empty:
        return
    if data.shape[0] == 1:
        _plot_single_algorithm_bar(data=data, title=title, output_path=output_path)
        return
    _plot_metric_heatmap(data=data, metric=metric, title=title, output_path=output_path)


def _algorithm_color(name: str) -> str:
    return ALGORITHM_COLORS.get(name, "#5b6575")


def _selected_metric_rows(
    *,
    summary_df: pd.DataFrame,
    selections: list[tuple[str, str, str]],
    scenarios: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    available_scenarios = set(summary_df["scenario"])
    for track_name, algorithm_name, metric_name in selections:
        subset = summary_df[
            (summary_df["track"] == track_name)
            & (summary_df["algorithm"] == algorithm_name)
            & (summary_df["scenario"].isin(scenarios))
        ]
        if subset.empty or metric_name not in subset:
            continue
        for scenario_name in scenarios:
            if scenario_name not in available_scenarios:
                continue
            row = subset[subset["scenario"] == scenario_name]
            if row.empty:
                continue
            value = row.iloc[0][metric_name]
            if pd.isna(value):
                continue
            rows.append(
                {
                    "scenario": scenario_name,
                    "algorithm": algorithm_name,
                    "value": float(value),
                }
            )
    return pd.DataFrame(rows)


def _plot_selected_grouped_bars(
    *,
    data: pd.DataFrame,
    scenarios: list[str],
    algorithms: list[str],
    title: str,
    ylabel: str,
    output_path: Path,
    ylim: tuple[float, float],
) -> None:
    if data.empty:
        return

    scenario_order = [name for name in scenarios if name in set(data["scenario"])]
    algorithm_order = [name for name in algorithms if name in set(data["algorithm"])]
    if not scenario_order or not algorithm_order:
        return

    pivot = data.pivot(index="algorithm", columns="scenario", values="value")
    pivot = pivot.reindex(index=algorithm_order, columns=scenario_order)

    x = np.arange(len(scenario_order))
    width = 0.82 / max(len(algorithm_order), 1)

    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    for index, algorithm_name in enumerate(algorithm_order):
        values = pivot.loc[algorithm_name].to_numpy(dtype=float)
        positions = x - 0.41 + width / 2 + index * width
        ax.bar(
            positions,
            values,
            width=width,
            label=_display_algorithm(algorithm_name),
            color=_algorithm_color(algorithm_name),
            edgecolor="white",
            linewidth=0.8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([_display_scenario(name) for name in scenario_order], rotation=25, ha="right")
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#d8dee9", linewidth=0.8)
    ax.legend(frameon=False, ncol=min(len(algorithm_order), 3), loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_paper_trt_outcomes(
    *,
    summary_df: pd.DataFrame,
    output_path: Path,
) -> None:
    scenarios = [
        "strong_iv_easy",
        "weak_iv_small_gap",
        "harmful_actual_trap",
        "homogeneity_violation",
    ]
    algorithms = ["BRACE-TRT", "2SLS-epsilon-decay", "Actual-UCB"]
    rows: list[dict[str, object]] = []

    subset = summary_df[
        (summary_df["track"] == "TRT")
        & (summary_df["algorithm"].isin(algorithms))
        & (summary_df["scenario"].isin(scenarios))
    ]
    if subset.empty:
        return

    for scenario_name in scenarios:
        for algorithm_name in algorithms:
            row = subset[(subset["scenario"] == scenario_name) & (subset["algorithm"] == algorithm_name)]
            if row.empty:
                continue
            abstain = float(row.iloc[0]["abstention_rate"])
            wrong = float(row.iloc[0]["wrong_nonabstain_rate"])
            correct = max(0.0, 1.0 - abstain - wrong)
            rows.append(
                {
                    "scenario": scenario_name,
                    "algorithm": algorithm_name,
                    "correct": correct,
                    "abstain": abstain,
                    "wrong": wrong,
                }
            )

    if not rows:
        return

    data = pd.DataFrame(rows)
    scenario_order = [name for name in scenarios if name in set(data["scenario"])]
    if not scenario_order:
        return

    fig, axes = plt.subplots(1, len(scenario_order), figsize=(11.4, 4.0), sharey=True)
    if len(scenario_order) == 1:
        axes = [axes]

    segment_specs = [
        ("correct", "#4c956c", "Correct deploy"),
        ("abstain", "#adb5bd", "Abstain"),
        ("wrong", "#d1495b", "Wrong deploy"),
    ]

    for axis, scenario_name in zip(axes, scenario_order):
        scenario_rows = data[data["scenario"] == scenario_name]
        algorithm_order = [name for name in algorithms if name in set(scenario_rows["algorithm"])]
        positions = np.arange(len(algorithm_order))
        bottoms = np.zeros(len(algorithm_order))

        for column_name, color, label in segment_specs:
            values = np.array(
                [
                    float(
                        scenario_rows[scenario_rows["algorithm"] == algorithm_name].iloc[0][column_name]
                    )
                    for algorithm_name in algorithm_order
                ]
            )
            axis.bar(
                positions,
                values,
                bottom=bottoms,
                color=color,
                edgecolor="white",
                linewidth=0.8,
                label=label if scenario_name == scenario_order[0] else None,
            )
            bottoms += values

        axis.set_xticks(positions)
        axis.set_xticklabels([_display_algorithm(name) for name in algorithm_order], rotation=25, ha="right")
        axis.set_title(_display_scenario(scenario_name), fontsize=11, fontweight="bold")
        axis.set_ylim(0.0, 1.0)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", color="#d8dee9", linewidth=0.8)

    axes[0].set_ylabel("Rate")
    fig.suptitle(
        "Structural Deployment Outcomes in Representative TRT Settings",
        x=0.06,
        y=1.08,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _write_paper_figures(
    *,
    summary_df: pd.DataFrame,
    plots_path: Path,
) -> None:
    rec_scenarios = [
        "direct_control_equivalence",
        "private_signal_operational",
        "workflow_redesign_future_control",
        "homogeneity_violation",
    ]
    rec_algorithms = ["RECERT", "Chosen-UCB", "Actual-UCB"]
    rec_rows = _selected_metric_rows(
        summary_df=summary_df,
        selections=[
            ("RECERT", "RECERT", "mean_rec_deployed_value"),
            ("REC", "Chosen-UCB", "mean_deployed_primary_value"),
            ("REC", "Actual-UCB", "mean_deployed_primary_value"),
        ],
        scenarios=rec_scenarios,
    )
    _plot_selected_grouped_bars(
        data=rec_rows,
        scenarios=rec_scenarios,
        algorithms=rec_algorithms,
        title="Recommendation Welfare in the Core Objective-Choice Cases",
        ylabel="Mean deployed REC value",
        output_path=plots_path / "paper_rec_objective_choice.png",
        ylim=(0.0, 1.05),
    )

    _plot_paper_trt_outcomes(summary_df=summary_df, output_path=plots_path / "paper_trt_deployment_outcomes.png")

    inf_scenarios = [
        "strong_iv_easy",
        "weak_iv_small_gap",
        "rectangular_overidentified",
        "weak_iv_rescued_by_extra_instrument",
    ]
    inf_algorithms = ["BRACE-INF", "BRACE-INF-Partial"]
    inf_rows = _selected_metric_rows(
        summary_df=summary_df,
        selections=[
            ("INF", "BRACE-INF", "mean_interval_width"),
            ("INF", "BRACE-INF-Partial", "mean_interval_width"),
        ],
        scenarios=inf_scenarios,
    )
    _plot_selected_grouped_bars(
        data=inf_rows,
        scenarios=inf_scenarios,
        algorithms=inf_algorithms,
        title="Structural Uncertainty in Square and Rectangular Designs",
        ylabel="Mean TRT interval width",
        output_path=plots_path / "paper_inf_interval_width.png",
        ylim=(0.0, 1.15),
    )


def write_report(
    *,
    output_dir: str | Path,
    scenario_names: list[str] | None = None,
    seeds_override: int | None = None,
    horizon_override: int | None = None,
) -> dict[str, object]:
    output_path = Path(output_dir)
    plots_path = output_path / "plots"
    output_path.mkdir(parents=True, exist_ok=True)
    plots_path.mkdir(parents=True, exist_ok=True)

    report = evaluate_study(
        scenario_names=scenario_names,
        seeds_override=seeds_override,
        horizon_override=horizon_override,
    )
    summary_rows = report["summary_rows"]
    run_rows = report["run_rows"]

    (output_path / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_csv(output_path / "summary.csv", summary_rows)
    _write_csv(output_path / "runs.csv", run_rows)

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        catalog_order = list(scenario_catalog().keys())
        for track_name, metrics in {
            "REC": [
                ("mean_estimated_primary_value", "REC Estimated Value"),
                ("mean_operational_regret", "REC Operational Regret"),
                ("abstention_rate", "REC Abstention Rate"),
            ],
            "TRT": [
                ("mean_estimated_primary_value", "TRT Estimated Value"),
                ("wrong_nonabstain_rate", "TRT Wrong Non-Abstain Rate"),
                ("abstention_rate", "TRT Abstention Rate"),
            ],
            "INF": [
                ("coverage_rate", "INF Coverage"),
                ("mean_interval_width", "INF Interval Width"),
                ("mean_certified_share", "INF Certified Share"),
            ],
            "RECERT": [
                ("mean_rec_deployed_value", "RECERT Deployed REC Value"),
                ("trt_abstention_rate", "RECERT TRT Abstention Rate"),
                ("mean_trt_interval_width", "RECERT TRT Interval Width"),
            ],
        }.items():
            track_df = summary_df[summary_df["track"] == track_name]
            if track_df.empty:
                continue
            scenario_order = [name for name in catalog_order if name in set(track_df["scenario"])]
            algorithm_order = _ordered_unique(track_df["algorithm"].tolist())
            for metric_name, title in metrics:
                if metric_name not in track_df:
                    continue
                metric_df = track_df.pivot(index="algorithm", columns="scenario", values=metric_name)
                metric_df = metric_df.reindex(index=algorithm_order, columns=scenario_order)
                _plot_metric(
                    data=metric_df,
                    metric=metric_name,
                    title=title,
                    output_path=plots_path / f"{track_name.lower()}_{metric_name}.png",
                )

        _write_paper_figures(summary_df=summary_df, plots_path=plots_path)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BRACE/RECERT empirical study and write report artifacts.")
    parser.add_argument("--output-dir", required=True, help="Directory where JSON, CSV, and plot artifacts will be written.")
    parser.add_argument(
        "--scenarios",
        default=None,
        help="Comma-separated list of scenario names. Defaults to the full catalog.",
    )
    parser.add_argument("--seeds", type=int, default=None, help="Override the number of seeds for every scenario.")
    parser.add_argument("--horizon", type=int, default=None, help="Override the horizon for every scenario.")
    args = parser.parse_args()

    scenario_names = None if args.scenarios is None else [name.strip() for name in args.scenarios.split(",") if name.strip()]
    write_report(
        output_dir=args.output_dir,
        scenario_names=scenario_names,
        seeds_override=args.seeds,
        horizon_override=args.horizon,
    )


if __name__ == "__main__":
    main()
