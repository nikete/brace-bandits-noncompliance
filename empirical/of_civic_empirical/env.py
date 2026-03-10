from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Hashable, Iterable

import numpy as np


Context = Hashable


@dataclass(frozen=True)
class LatentType:
    compliance_map: tuple[int, ...]
    reward_probs: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.compliance_map) == 0:
            raise ValueError("Compliance map must be non-empty.")
        if len(self.reward_probs) == 0:
            raise ValueError("Reward probabilities must be non-empty.")
        if min(self.compliance_map) < 0:
            raise ValueError("Compliance map entries must be non-negative.")
        if max(self.compliance_map) >= len(self.reward_probs):
            raise ValueError("Compliance map entries must index a treatment reward probability.")


@dataclass(frozen=True)
class Observation:
    context: Context
    recommendation: int
    treatment: int
    reward: float


@dataclass(frozen=True)
class TabularPolicy:
    contexts: tuple[Context, ...]
    actions: tuple[int, ...]
    name: str | None = None

    def __call__(self, context: Context) -> int:
        return self.actions[self.contexts.index(context)]


def enumerate_tabular_policies(contexts: Iterable[Context], num_actions: int) -> list[TabularPolicy]:
    context_tuple = tuple(contexts)
    return [
        TabularPolicy(contexts=context_tuple, actions=tuple(actions))
        for actions in product(range(num_actions), repeat=len(context_tuple))
    ]


class FiniteContextNoncomplianceEnv:
    def __init__(
        self,
        *,
        contexts: Iterable[Context],
        context_probabilities: dict[Context, float],
        num_actions: int | None = None,
        num_recommendations: int | None = None,
        num_treatments: int | None = None,
        latent_types: dict[Context, list[tuple[float, LatentType]]],
    ) -> None:
        if num_actions is not None:
            if num_recommendations is None:
                num_recommendations = num_actions
            if num_treatments is None:
                num_treatments = num_actions
        if num_recommendations is None or num_treatments is None:
            raise ValueError("Specify square num_actions or both num_recommendations and num_treatments.")

        self.contexts = tuple(contexts)
        self.num_recommendations = num_recommendations
        self.num_treatments = num_treatments
        self.num_actions = num_recommendations
        self._context_to_index = {context: index for index, context in enumerate(self.contexts)}
        self._context_probabilities = np.array(
            [context_probabilities[context] for context in self.contexts],
            dtype=float,
        )
        if not np.isclose(self._context_probabilities.sum(), 1.0):
            raise ValueError("Context probabilities must sum to one.")

        self._latent_types: dict[Context, tuple[LatentType, ...]] = {}
        self._type_weights: dict[Context, np.ndarray] = {}
        for context in self.contexts:
            entries = latent_types[context]
            weights = np.array([weight for weight, _ in entries], dtype=float)
            if not np.isclose(weights.sum(), 1.0):
                raise ValueError("Latent type weights must sum to one in each context.")
            self._type_weights[context] = weights
            latent_types_for_context = tuple(latent_type for _, latent_type in entries)
            for latent_type in latent_types_for_context:
                if len(latent_type.compliance_map) != self.num_recommendations:
                    raise ValueError("Compliance map length must match num_recommendations.")
                if len(latent_type.reward_probs) != self.num_treatments:
                    raise ValueError("Reward probability length must match num_treatments.")
            self._latent_types[context] = latent_types_for_context

    def enumerate_policies(self) -> list[TabularPolicy]:
        if self.num_recommendations != self.num_treatments:
            raise ValueError(
                "Rectangular environments need explicit recommendation or treatment policy enumeration."
            )
        return self.enumerate_recommendation_policies()

    def enumerate_recommendation_policies(self) -> list[TabularPolicy]:
        return enumerate_tabular_policies(self.contexts, self.num_recommendations)

    def enumerate_treatment_policies(self) -> list[TabularPolicy]:
        return enumerate_tabular_policies(self.contexts, self.num_treatments)

    def sample_context(self, rng: np.random.Generator) -> Context:
        index = int(rng.choice(len(self.contexts), p=self._context_probabilities))
        return self.contexts[index]

    def _sample_latent_type(self, context: Context, rng: np.random.Generator) -> LatentType:
        weights = self._type_weights[context]
        index = int(rng.choice(len(weights), p=weights))
        return self._latent_types[context][index]

    def sample_observation(
        self,
        *,
        recommendation: int,
        rng: np.random.Generator,
        context: Context | None = None,
    ) -> Observation:
        if recommendation < 0 or recommendation >= self.num_recommendations:
            raise ValueError("Recommendation index is out of range.")
        chosen_context = self.sample_context(rng) if context is None else context
        latent_type = self._sample_latent_type(chosen_context, rng)
        treatment = latent_type.compliance_map[recommendation]
        reward = float(rng.binomial(1, latent_type.reward_probs[treatment]))
        return Observation(
            context=chosen_context,
            recommendation=recommendation,
            treatment=treatment,
            reward=reward,
        )

    def context_probability(self, context: Context) -> float:
        return float(self._context_probabilities[self._context_to_index[context]])

    def compliance_matrix(self, context: Context) -> np.ndarray:
        matrix = np.zeros((self.num_recommendations, self.num_treatments), dtype=float)
        for weight, latent_type in zip(self._type_weights[context], self._latent_types[context]):
            for recommendation, treatment in enumerate(latent_type.compliance_map):
                matrix[recommendation, treatment] += weight
        return matrix

    def structural_means(self, context: Context) -> np.ndarray:
        means = np.zeros(self.num_treatments, dtype=float)
        for weight, latent_type in zip(self._type_weights[context], self._latent_types[context]):
            means += weight * np.array(latent_type.reward_probs, dtype=float)
        return means

    def operational_means(self, context: Context) -> np.ndarray:
        means = np.zeros(self.num_recommendations, dtype=float)
        for recommendation in range(self.num_recommendations):
            expected_reward = 0.0
            for weight, latent_type in zip(self._type_weights[context], self._latent_types[context]):
                treatment = latent_type.compliance_map[recommendation]
                expected_reward += weight * latent_type.reward_probs[treatment]
            means[recommendation] = expected_reward
        return means

    def exact_rec_value(self, policy: TabularPolicy) -> float:
        return float(
            sum(
                self.context_probability(context) * self.operational_means(context)[policy(context)]
                for context in self.contexts
            )
        )

    def exact_trt_value(self, policy: TabularPolicy) -> float:
        return float(
            sum(
                self.context_probability(context) * self.structural_means(context)[policy(context)]
                for context in self.contexts
            )
        )

    def best_recommendation_policy(self) -> TabularPolicy:
        return max(self.enumerate_recommendation_policies(), key=self.exact_rec_value)

    def best_treatment_policy(self) -> TabularPolicy:
        return max(self.enumerate_treatment_policies(), key=self.exact_trt_value)

    def best_contextual_operational_value(self, context: Context) -> float:
        return float(np.max(self.operational_means(context)))
