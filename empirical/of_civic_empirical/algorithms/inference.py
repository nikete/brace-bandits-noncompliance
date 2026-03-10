from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from of_civic_empirical.algorithms.of_civic import _resolve_action_dimensions
from of_civic_empirical.env import Observation, TabularPolicy


@dataclass
class NaiveStructuralSnapshot:
    phase_time: int
    structural_means: dict


class NaiveStructuralIntervalAgent:
    def __init__(
        self,
        *,
        contexts: list | tuple,
        num_actions: int | None = None,
        num_recommendations: int | None = None,
        num_treatments: int | None = None,
        policy_class: list[TabularPolicy],
    ) -> None:
        self.contexts = tuple(contexts)
        self.num_recommendations, self.num_treatments = _resolve_action_dimensions(
            num_actions=num_actions,
            num_recommendations=num_recommendations,
            num_treatments=num_treatments,
        )
        self.num_actions = self.num_recommendations
        self.policy_class = policy_class
        self.history: list[Observation] = []
        self.last_snapshot: NaiveStructuralSnapshot | None = None

    def select_action(self, *, context, rng: np.random.Generator) -> int:
        return int(rng.integers(self.num_recommendations))

    def record_observation(self, *, context, recommendation: int, treatment: int, reward: float) -> None:
        self.history.append(
            Observation(
                context=context,
                recommendation=recommendation,
                treatment=treatment,
                reward=reward,
            )
        )
        if len(self.history) == 0 or len(self.history) & (len(self.history) - 1):
            return
        self.last_snapshot = self._snapshot_from_history()

    def _snapshot_from_history(self) -> NaiveStructuralSnapshot:
        context_to_index = {context: index for index, context in enumerate(self.contexts)}
        action_counts = np.zeros((len(self.contexts), self.num_recommendations), dtype=int)
        reward_sums = np.zeros((len(self.contexts), self.num_recommendations), dtype=float)
        treatment_counts = np.zeros(
            (len(self.contexts), self.num_recommendations, self.num_treatments),
            dtype=int,
        )

        for observation in self.history:
            context_index = context_to_index[observation.context]
            action_counts[context_index, observation.recommendation] += 1
            reward_sums[context_index, observation.recommendation] += observation.reward
            treatment_counts[
                context_index,
                observation.recommendation,
                observation.treatment,
            ] += 1

        structural_means = {}
        for context in self.contexts:
            context_index = context_to_index[context]
            counts = action_counts[context_index]
            if np.any(counts == 0):
                structural_means[context] = None
                continue
            p_hat = treatment_counts[context_index] / counts[:, None]
            g_hat = reward_sums[context_index] / counts
            if p_hat.shape[0] < p_hat.shape[1]:
                structural_means[context] = None
                continue
            gram = p_hat.T @ p_hat
            try:
                structural_means[context] = np.linalg.solve(gram, p_hat.T @ g_hat)
            except np.linalg.LinAlgError:
                structural_means[context] = None

        return NaiveStructuralSnapshot(
            phase_time=len(self.history),
            structural_means=structural_means,
        )

    def treatment_policy(self):
        actions = []
        for context in self.contexts:
            mu_hat = None if self.last_snapshot is None else self.last_snapshot.structural_means[context]
            if mu_hat is None:
                actions.append(0)
            else:
                actions.append(int(np.argmax(mu_hat)))
        return TabularPolicy(contexts=self.contexts, actions=tuple(actions))
