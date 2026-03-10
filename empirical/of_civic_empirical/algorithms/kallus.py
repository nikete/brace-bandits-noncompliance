from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from of_civic_empirical.algorithms.of_civic import _resolve_action_dimensions
from of_civic_empirical.env import TabularPolicy


def _left_inverse(p_hat: np.ndarray, ridge_lambda: float) -> np.ndarray | None:
    if p_hat.shape[0] < p_hat.shape[1]:
        return None
    singular_values = np.linalg.svd(p_hat, compute_uv=False)
    if singular_values[-1] <= 1e-9:
        return None
    gram = p_hat.T @ p_hat + ridge_lambda * np.eye(p_hat.shape[1], dtype=float)
    try:
        return np.linalg.solve(gram, p_hat.T)
    except np.linalg.LinAlgError:
        return None


class TwoSLSPluginEstimator:
    def __init__(
        self,
        *,
        contexts: list | tuple,
        num_actions: int | None = None,
        num_recommendations: int | None = None,
        num_treatments: int | None = None,
        ridge_lambda: float = 0.0,
    ) -> None:
        self.contexts = tuple(contexts)
        self.num_recommendations, self.num_treatments = _resolve_action_dimensions(
            num_actions=num_actions,
            num_recommendations=num_recommendations,
            num_treatments=num_treatments,
        )
        self.num_actions = self.num_recommendations
        self.ridge_lambda = ridge_lambda
        self.counts = {
            context: np.zeros(self.num_recommendations, dtype=int) for context in self.contexts
        }
        self.reward_sums = {
            context: np.zeros(self.num_recommendations, dtype=float) for context in self.contexts
        }
        self.treatment_counts = {
            context: np.zeros((self.num_recommendations, self.num_treatments), dtype=int)
            for context in self.contexts
        }
        self.context_rounds = {context: 0 for context in self.contexts}

    def record_observation(self, context, recommendation: int, treatment: int, reward: float) -> None:
        self.context_rounds[context] += 1
        self.counts[context][recommendation] += 1
        self.reward_sums[context][recommendation] += reward
        self.treatment_counts[context][recommendation, treatment] += 1

    def estimate_transition(self, context) -> np.ndarray | None:
        counts = self.counts[context]
        if np.any(counts == 0):
            return None
        return self.treatment_counts[context] / counts[:, None]

    def estimate_g(self, context) -> np.ndarray | None:
        counts = self.counts[context]
        if np.any(counts == 0):
            return None
        return self.reward_sums[context] / counts

    def estimate_mu(self, context) -> np.ndarray | None:
        p_hat = self.estimate_transition(context)
        g_hat = self.estimate_g(context)
        if p_hat is None or g_hat is None:
            return None
        left_inverse = _left_inverse(p_hat, self.ridge_lambda)
        if left_inverse is None:
            return None
        return left_inverse @ g_hat

    def greedy_treatment(self, context) -> int:
        mu_hat = self.estimate_mu(context)
        if mu_hat is None:
            return 0
        return int(np.argmax(mu_hat))

    def greedy_recommendation(self, context) -> int:
        counts = self.counts[context]
        if np.any(counts == 0):
            return int(np.argmin(counts))
        p_hat = self.estimate_transition(context)
        mu_hat = self.estimate_mu(context)
        if p_hat is None or mu_hat is None:
            return int(np.argmax(self.reward_sums[context] / np.maximum(counts, 1)))
        target_treatment = int(np.argmax(mu_hat))
        return int(np.argmax(p_hat[:, target_treatment]))

    def treatment_policy(self) -> TabularPolicy:
        actions = tuple(self.greedy_treatment(context) for context in self.contexts)
        return TabularPolicy(contexts=self.contexts, actions=actions)


class _TwoSLSAgent(TwoSLSPluginEstimator):
    def select_action(self, *, context, rng: np.random.Generator) -> int:
        raise NotImplementedError


class TwoSLSFixedScheduleAgent(_TwoSLSAgent):
    def __init__(
        self,
        *,
        contexts: list | tuple,
        num_actions: int | None = None,
        num_recommendations: int | None = None,
        num_treatments: int | None = None,
        alpha: float,
        ridge_lambda: float = 0.0,
    ) -> None:
        super().__init__(
            contexts=contexts,
            num_actions=num_actions,
            num_recommendations=num_recommendations,
            num_treatments=num_treatments,
            ridge_lambda=ridge_lambda,
        )
        self.alpha = alpha

    def select_action(self, *, context, rng: np.random.Generator) -> int:
        local_round = max(self.context_rounds[context] + 1, 2)
        least_sampled = int(np.argmin(self.counts[context]))
        threshold = np.log(local_round) / self.alpha
        if self.counts[context][least_sampled] < threshold:
            return least_sampled
        return self.greedy_recommendation(context)


class TwoSLSEpsilonDecayAgent(_TwoSLSAgent):
    def __init__(
        self,
        *,
        contexts: list | tuple,
        num_actions: int | None = None,
        num_recommendations: int | None = None,
        num_treatments: int | None = None,
        alpha: float,
        ridge_lambda: float = 0.0,
    ) -> None:
        super().__init__(
            contexts=contexts,
            num_actions=num_actions,
            num_recommendations=num_recommendations,
            num_treatments=num_treatments,
            ridge_lambda=ridge_lambda,
        )
        self.alpha = alpha

    def select_action(self, *, context, rng: np.random.Generator) -> int:
        local_round = max(self.context_rounds[context] + 1, 1)
        exploration_probability = min(1.0, self.num_recommendations / (self.alpha * local_round))
        if float(rng.random()) < exploration_probability:
            return int(rng.integers(self.num_recommendations))
        return self.greedy_recommendation(context)


class TwoSLSAdaptiveAgent(_TwoSLSAgent):
    def __init__(
        self,
        *,
        contexts: list | tuple,
        num_actions: int | None = None,
        num_recommendations: int | None = None,
        num_treatments: int | None = None,
        gamma: float,
        psi: float = 0.125,
        ridge_lambda: float = 0.0,
    ) -> None:
        super().__init__(
            contexts=contexts,
            num_actions=num_actions,
            num_recommendations=num_recommendations,
            num_treatments=num_treatments,
            ridge_lambda=ridge_lambda,
        )
        self.gamma = gamma
        self.psi = psi

    def _alpha_hat(self, context) -> float:
        p_hat = self.estimate_transition(context)
        mu_hat = self.estimate_mu(context)
        if p_hat is None or mu_hat is None:
            return 0.0
        ordered = np.sort(mu_hat)
        delta_hat = float(ordered[-1] - ordered[-2]) if len(ordered) >= 2 else 0.0
        if delta_hat <= 0.0:
            return 0.0
        sigma_min = float(np.min(np.linalg.svd(p_hat, compute_uv=False)))
        return (
            self.gamma
            * (sigma_min**2)
            * (delta_hat**2)
            / (8.0 * self.num_treatments * (delta_hat + np.sqrt(2.0 * self.psi)))
        )

    def select_action(self, *, context, rng: np.random.Generator) -> int:
        alpha_hat = self._alpha_hat(context)
        if alpha_hat <= 0.0:
            return int(np.argmin(self.counts[context]))
        local_round = max(self.context_rounds[context] + 1, 2)
        least_sampled = int(np.argmin(self.counts[context]))
        threshold = np.log(local_round) / alpha_hat
        if self.counts[context][least_sampled] < threshold:
            return least_sampled
        return self.greedy_recommendation(context)
