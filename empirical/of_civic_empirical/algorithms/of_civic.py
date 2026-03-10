from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import log2

import numpy as np
from scipy.optimize import linprog

from of_civic_empirical.algorithms.common import Interval
from of_civic_empirical.env import Observation, TabularPolicy


def _is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def _resolve_action_dimensions(
    *,
    num_actions: int | None = None,
    num_recommendations: int | None = None,
    num_treatments: int | None = None,
) -> tuple[int, int]:
    if num_actions is not None:
        if num_recommendations is None:
            num_recommendations = num_actions
        if num_treatments is None:
            num_treatments = num_actions
    if num_recommendations is None or num_treatments is None:
        raise ValueError("Specify square num_actions or both num_recommendations and num_treatments.")
    return num_recommendations, num_treatments


@lru_cache(maxsize=None)
def _compliance_maps(num_recommendations: int, num_treatments: int) -> tuple[tuple[int, ...], ...]:
    return tuple(product(range(num_treatments), repeat=num_recommendations))


def _left_inverse(p_hat: np.ndarray, ridge_lambda: float) -> tuple[np.ndarray, np.ndarray]:
    gram = p_hat.T @ p_hat + ridge_lambda * np.eye(p_hat.shape[1], dtype=float)
    gram_inverse = np.linalg.inv(gram)
    return gram_inverse @ p_hat.T, gram_inverse


def _point_structural_summary(
    *,
    p_hat: np.ndarray,
    g_hat: np.ndarray,
    transition_radius: np.ndarray,
    reward_radius: np.ndarray,
    ridge_lambda: float,
    min_singular_value: float,
) -> tuple[bool, np.ndarray | None, dict[int, tuple[float, float]]]:
    num_recommendations, num_treatments = p_hat.shape
    vacuous = {action: (0.0, 1.0) for action in range(num_treatments)}
    if num_recommendations < num_treatments:
        return False, None, vacuous

    singular_values = np.linalg.svd(p_hat, compute_uv=False)
    if singular_values[-1] <= min_singular_value:
        return False, None, vacuous

    try:
        left_inverse, gram_inverse = _left_inverse(p_hat, ridge_lambda)
    except np.linalg.LinAlgError:
        return False, None, vacuous

    mu_hat = left_inverse @ g_hat
    operator_norm = np.linalg.norm(left_inverse, ord=np.inf)
    bias_bound = ridge_lambda * np.linalg.norm(gram_inverse, ord=np.inf)
    radius = operator_norm * (float(np.max(transition_radius)) + float(np.max(reward_radius))) + bias_bound
    certified = radius <= 0.5
    if not certified:
        return False, mu_hat, vacuous

    intervals = {
        action: (
            max(0.0, float(mu_hat[action] - radius)),
            min(1.0, float(mu_hat[action] + radius)),
        )
        for action in range(num_treatments)
    }
    return True, mu_hat, intervals


def _partial_lp_bounds(
    *,
    lower_p: np.ndarray,
    upper_p: np.ndarray,
    lower_g: np.ndarray,
    upper_g: np.ndarray,
) -> tuple[np.ndarray | None, dict[int, tuple[float, float]]]:
    num_recommendations, num_treatments = lower_p.shape
    maps = _compliance_maps(num_recommendations, num_treatments)
    num_maps = len(maps)
    num_variables = num_maps * (1 + num_treatments)

    def q_index(map_index: int) -> int:
        return map_index

    def h_index(map_index: int, treatment: int) -> int:
        return num_maps + map_index * num_treatments + treatment

    bounds = [(0.0, None)] * num_variables
    a_eq = np.zeros((1, num_variables), dtype=float)
    a_eq[0, :num_maps] = 1.0
    b_eq = np.array([1.0], dtype=float)

    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []

    for map_index in range(num_maps):
        for treatment in range(num_treatments):
            row = np.zeros(num_variables, dtype=float)
            row[h_index(map_index, treatment)] = 1.0
            row[q_index(map_index)] = -1.0
            a_ub.append(row)
            b_ub.append(0.0)

    for recommendation in range(num_recommendations):
        for treatment in range(num_treatments):
            upper_row = np.zeros(num_variables, dtype=float)
            lower_row = np.zeros(num_variables, dtype=float)
            for map_index, compliance_map in enumerate(maps):
                if compliance_map[recommendation] == treatment:
                    upper_row[q_index(map_index)] = 1.0
                    lower_row[q_index(map_index)] = -1.0
            a_ub.append(upper_row)
            b_ub.append(float(upper_p[recommendation, treatment]))
            a_ub.append(lower_row)
            b_ub.append(float(-lower_p[recommendation, treatment]))

    for recommendation in range(num_recommendations):
        upper_row = np.zeros(num_variables, dtype=float)
        lower_row = np.zeros(num_variables, dtype=float)
        for map_index, compliance_map in enumerate(maps):
            treatment = compliance_map[recommendation]
            upper_row[h_index(map_index, treatment)] = 1.0
            lower_row[h_index(map_index, treatment)] = -1.0
        a_ub.append(upper_row)
        b_ub.append(float(upper_g[recommendation]))
        a_ub.append(lower_row)
        b_ub.append(float(-lower_g[recommendation]))

    matrix_ub = np.vstack(a_ub) if a_ub else None
    vector_ub = np.array(b_ub, dtype=float) if b_ub else None

    objectives = {}
    for treatment in range(num_treatments):
        objective = np.zeros(num_variables, dtype=float)
        for map_index in range(num_maps):
            objective[h_index(map_index, treatment)] = 1.0
        objectives[treatment] = objective

    representative = np.zeros(num_treatments, dtype=float)
    intervals: dict[int, tuple[float, float]] = {}

    for treatment, objective in objectives.items():
        lower_result = linprog(
            c=objective,
            A_ub=matrix_ub,
            b_ub=vector_ub,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
        )
        upper_result = linprog(
            c=-objective,
            A_ub=matrix_ub,
            b_ub=vector_ub,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
        )
        if not lower_result.success or not upper_result.success:
            return None, {action: (0.0, 1.0) for action in range(num_treatments)}

        lower = max(0.0, min(1.0, float(lower_result.fun)))
        upper = max(0.0, min(1.0, float(-upper_result.fun)))
        intervals[treatment] = (lower, upper)
        representative[treatment] = 0.5 * (lower + upper)

    return representative, intervals


@dataclass
class BraceSnapshot:
    phase_time: int
    phase_index: int
    context_frequency: dict
    certified: dict
    recommendation_intervals: dict
    structural_intervals: dict
    policy_bounds: dict[TabularPolicy, Interval]
    transition_estimates: dict
    estimated_structural_means: dict

    @classmethod
    def from_history(
        cls,
        *,
        history: list[Observation],
        contexts: list | tuple,
        num_actions: int | None = None,
        num_recommendations: int | None = None,
        num_treatments: int | None = None,
        policy_class: list[TabularPolicy],
        objective: str,
        delta: float,
        structural_mode: str = "point",
        ridge_lambda: float = 0.0,
        min_singular_value: float = 1e-3,
    ) -> "BraceSnapshot":
        if not history:
            raise ValueError("History must be non-empty.")

        num_recommendations, num_treatments = _resolve_action_dimensions(
            num_actions=num_actions,
            num_recommendations=num_recommendations,
            num_treatments=num_treatments,
        )
        phase_time = len(history)
        phase_index = int(round(log2(phase_time)))
        context_tuple = tuple(contexts)
        context_to_index = {context: index for index, context in enumerate(context_tuple)}
        num_contexts = len(context_tuple)

        context_counts = np.zeros(num_contexts, dtype=int)
        action_counts = np.zeros((num_contexts, num_recommendations), dtype=int)
        reward_sums = np.zeros((num_contexts, num_recommendations), dtype=float)
        treatment_counts = np.zeros((num_contexts, num_recommendations, num_treatments), dtype=int)

        for observation in history:
            context_index = context_to_index[observation.context]
            context_counts[context_index] += 1
            action_counts[context_index, observation.recommendation] += 1
            reward_sums[context_index, observation.recommendation] += observation.reward
            treatment_counts[
                context_index,
                observation.recommendation,
                observation.treatment,
            ] += 1

        nu_hat = context_counts / phase_time
        transition_radius = np.zeros((num_contexts, num_recommendations), dtype=float)
        reward_radius = np.zeros((num_contexts, num_recommendations), dtype=float)
        for context_index in range(num_contexts):
            for recommendation in range(num_recommendations):
                denominator = max(action_counts[context_index, recommendation], 1)
                transition_radius[context_index, recommendation] = np.sqrt(
                    2.0
                    * np.log(
                        (2**num_treatments)
                        * num_contexts
                        * num_recommendations
                        * (phase_index + 1) ** 2
                        / delta
                    )
                    / denominator
                )
                reward_radius[context_index, recommendation] = np.sqrt(
                    np.log(4.0 * num_contexts * num_recommendations * (phase_index + 1) ** 2 / delta)
                    / (2.0 * denominator)
                )
        d = np.sqrt(
            np.log(4.0 * num_contexts * (phase_index + 1) ** 2 / delta) / (2.0 * phase_time)
        )
        eta = float(num_contexts * d)

        context_frequency = {
            context: float(nu_hat[context_to_index[context]]) for context in context_tuple
        }
        certified: dict = {}
        recommendation_intervals: dict = {}
        structural_intervals: dict = {}
        transition_estimates: dict = {}
        estimated_structural_means: dict = {}

        for context in context_tuple:
            context_index = context_to_index[context]
            recommendation_intervals[context] = {}
            structural_intervals[context] = {}

            g_hat = np.divide(
                reward_sums[context_index],
                np.maximum(action_counts[context_index], 1),
                dtype=float,
            )
            p_hat = np.divide(
                treatment_counts[context_index],
                np.maximum(action_counts[context_index][:, None], 1),
                dtype=float,
            )
            transition_estimates[context] = p_hat

            lower_p = np.zeros((num_recommendations, num_treatments), dtype=float)
            upper_p = np.ones((num_recommendations, num_treatments), dtype=float)
            lower_g = np.zeros(num_recommendations, dtype=float)
            upper_g = np.ones(num_recommendations, dtype=float)

            for recommendation in range(num_recommendations):
                if action_counts[context_index, recommendation] > 0:
                    lower_g[recommendation] = max(
                        0.0,
                        float(g_hat[recommendation] - reward_radius[context_index, recommendation]),
                    )
                    upper_g[recommendation] = min(
                        1.0,
                        float(g_hat[recommendation] + reward_radius[context_index, recommendation]),
                    )
                    lower_p[recommendation] = np.clip(
                        p_hat[recommendation] - transition_radius[context_index, recommendation],
                        0.0,
                        1.0,
                    )
                    upper_p[recommendation] = np.clip(
                        p_hat[recommendation] + transition_radius[context_index, recommendation],
                        0.0,
                        1.0,
                    )

            for recommendation in range(num_recommendations):
                if action_counts[context_index, recommendation] > 0:
                    recommendation_intervals[context][recommendation] = (
                        float(lower_g[recommendation]),
                        float(upper_g[recommendation]),
                    )
                else:
                    recommendation_intervals[context][recommendation] = (0.0, 1.0)

            if structural_mode == "partial":
                representative, local_intervals = _partial_lp_bounds(
                    lower_p=lower_p,
                    upper_p=upper_p,
                    lower_g=lower_g,
                    upper_g=upper_g,
                )
                certified_context = representative is not None and bool(
                    np.all(action_counts[context_index] > 0)
                )
                estimated_structural_means[context] = representative
                structural_intervals[context].update(local_intervals)
                certified[context] = certified_context
                continue

            certified_context, mu_hat, local_intervals = _point_structural_summary(
                p_hat=p_hat,
                g_hat=g_hat,
                transition_radius=transition_radius[context_index],
                reward_radius=reward_radius[context_index],
                ridge_lambda=ridge_lambda,
                min_singular_value=min_singular_value,
            )
            certified[context] = certified_context
            estimated_structural_means[context] = mu_hat
            structural_intervals[context].update(local_intervals)

        use_structural = objective in {"TRT", "INF"}
        policy_bounds: dict[TabularPolicy, Interval] = {}
        for policy in policy_class:
            lower = -eta
            upper = eta
            for context in context_tuple:
                action = policy(context)
                intervals = structural_intervals if use_structural else recommendation_intervals
                local_lower, local_upper = intervals[context][action]
                lower += context_frequency[context] * local_lower
                upper += context_frequency[context] * local_upper
            policy_bounds[policy] = Interval(lower=lower, upper=upper)

        return cls(
            phase_time=phase_time,
            phase_index=phase_index,
            context_frequency=context_frequency,
            certified=certified,
            recommendation_intervals=recommendation_intervals,
            structural_intervals=structural_intervals,
            policy_bounds=policy_bounds,
            transition_estimates=transition_estimates,
            estimated_structural_means=estimated_structural_means,
        )


class BraceAgent:
    def __init__(
        self,
        *,
        contexts: list | tuple,
        num_actions: int | None = None,
        num_recommendations: int | None = None,
        num_treatments: int | None = None,
        objective: str,
        delta: float,
        policy_class: list[TabularPolicy],
        structural_mode: str = "point",
        ridge_lambda: float = 0.0,
        min_singular_value: float = 1e-3,
        exploration_strategy: str = "uniform",
        exploration_scale: float = 4.0,
        snapshot_period: int | None = None,
    ) -> None:
        self.contexts = tuple(contexts)
        self.num_recommendations, self.num_treatments = _resolve_action_dimensions(
            num_actions=num_actions,
            num_recommendations=num_recommendations,
            num_treatments=num_treatments,
        )
        self.num_actions = self.num_recommendations
        self.objective = objective
        self.delta = delta
        self.policy_class = policy_class
        self.structural_mode = structural_mode
        self.ridge_lambda = ridge_lambda
        self.min_singular_value = min_singular_value
        self.exploration_strategy = exploration_strategy
        self.exploration_scale = exploration_scale
        self.snapshot_period = snapshot_period
        self.history: list[Observation] = []
        self.last_snapshot: BraceSnapshot | None = None
        self.committed_policy: TabularPolicy | None = None
        self.identified_policy: TabularPolicy | None = None
        self.commit_time: int | None = None
        self.identification_time: int | None = None
        self.is_finished = False
        self.recommendation_counts = {
            context: np.zeros(self.num_recommendations, dtype=int) for context in self.contexts
        }
        self.reward_sums = {
            context: np.zeros(self.num_recommendations, dtype=float) for context in self.contexts
        }

    def _recommendation_for_treatment(self, context, target_treatment: int) -> int:
        if self.last_snapshot is not None:
            p_hat = self.last_snapshot.transition_estimates.get(context)
            if p_hat is not None:
                return int(np.argmax(p_hat[:, target_treatment]))
        if target_treatment < self.num_recommendations:
            return int(target_treatment)
        return int(np.argmin(self.recommendation_counts[context]))

    def _greedy_recommendation_action(self, context) -> int:
        counts = self.recommendation_counts[context]
        unexplored = np.flatnonzero(counts == 0)
        if unexplored.size > 0:
            return int(unexplored[0])

        if self.objective == "REC":
            if self.last_snapshot is not None:
                return int(
                    max(
                        range(self.num_recommendations),
                        key=lambda action: sum(self.last_snapshot.recommendation_intervals[context][action]),
                    )
                )
            means = self.reward_sums[context] / np.maximum(counts, 1)
            return int(np.argmax(means))

        if self.last_snapshot is not None:
            return int(
                max(
                    range(self.num_recommendations),
                    key=lambda action: sum(self.last_snapshot.recommendation_intervals[context][action]),
                )
            )

        means = self.reward_sums[context] / np.maximum(counts, 1)
        return int(np.argmax(means))

    def _explore_or_exploit(self, *, context, rng: np.random.Generator) -> int:
        if self.exploration_strategy == "uniform":
            return int(rng.integers(self.num_recommendations))

        counts = self.recommendation_counts[context]
        unexplored = np.flatnonzero(counts == 0)
        if unexplored.size > 0:
            return int(unexplored[0])

        local_round = int(counts.sum())
        required_samples = int(np.ceil(self.exploration_scale * np.log(local_round + 2.0)))
        if np.any(counts < max(required_samples, 1)):
            return int(np.argmin(counts))

        epsilon = min(1.0, self.exploration_scale / np.sqrt(local_round + 1.0))
        if float(rng.random()) < epsilon:
            return int(np.argmin(counts))
        return self._greedy_recommendation_action(context)

    def select_action(self, *, context, rng: np.random.Generator) -> int:
        if self.committed_policy is not None:
            return self.committed_policy(context)
        if self.identified_policy is not None:
            return self._recommendation_for_treatment(context, self.identified_policy(context))
        return self._explore_or_exploit(context=context, rng=rng)

    def _should_update_snapshot(self) -> bool:
        time = len(self.history)
        if _is_power_of_two(time):
            return True
        if self.snapshot_period is not None and time >= self.snapshot_period and time % self.snapshot_period == 0:
            return True
        return False

    def record_observation(self, *, context, recommendation: int, treatment: int, reward: float) -> None:
        self.history.append(
            Observation(
                context=context,
                recommendation=recommendation,
                treatment=treatment,
                reward=reward,
            )
        )
        self.recommendation_counts[context][recommendation] += 1
        self.reward_sums[context][recommendation] += reward

        if not self._should_update_snapshot():
            return

        self.last_snapshot = BraceSnapshot.from_history(
            history=self.history,
            contexts=self.contexts,
            num_recommendations=self.num_recommendations,
            num_treatments=self.num_treatments,
            policy_class=self.policy_class,
            objective=self.objective,
            delta=self.delta,
            structural_mode=self.structural_mode,
            ridge_lambda=self.ridge_lambda,
            min_singular_value=self.min_singular_value,
        )
        if self.objective == "INF":
            return

        best_policy = max(
            self.policy_class,
            key=lambda policy: self.last_snapshot.policy_bounds[policy].lower,
        )
        best_lower = self.last_snapshot.policy_bounds[best_policy].lower
        runner_up_upper = max(
            (
                bounds.upper
                for policy, bounds in self.last_snapshot.policy_bounds.items()
                if policy != best_policy
            ),
            default=-np.inf,
        )
        if best_lower > runner_up_upper:
            if self.objective == "REC":
                self.committed_policy = best_policy
                self.commit_time = len(self.history)
            else:
                self.identified_policy = best_policy
                self.identification_time = len(self.history)
            self.is_finished = True

    def recommendation_policy(self):
        if self.committed_policy is not None:
            return self.committed_policy
        if self.objective == "REC" and self.last_snapshot is not None:
            return max(
                self.policy_class,
                key=lambda policy: self.last_snapshot.policy_bounds[policy].lower,
            )
        return None

    def treatment_policy(self):
        if self.identified_policy is not None:
            return self.identified_policy
        if self.objective in {"TRT", "INF"} and self.last_snapshot is not None:
            if all(
                self.last_snapshot.estimated_structural_means.get(context) is not None
                for context in self.contexts
            ):
                actions = tuple(
                    int(np.argmax(self.last_snapshot.estimated_structural_means[context]))
                    for context in self.contexts
                )
                return TabularPolicy(contexts=self.contexts, actions=actions)
            return max(
                self.policy_class,
                key=lambda policy: self.last_snapshot.policy_bounds[policy].lower,
            )
        return None


# Backward-compatible aliases for the earlier manuscript/code naming.
OFCivicSnapshot = BraceSnapshot
OFCivicAgent = BraceAgent
