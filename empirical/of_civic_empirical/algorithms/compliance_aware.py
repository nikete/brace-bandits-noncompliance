from __future__ import annotations

import numpy as np

from of_civic_empirical.algorithms.common import (
    ContextualBetaBernoulliState,
    ContextualEXP3State,
    ContextualUCBState,
)


class _ProtocolUCBAgent:
    def __init__(self, *, contexts: list | tuple, num_actions: int) -> None:
        self.contexts = tuple(contexts)
        self.num_actions = num_actions
        self._state = ContextualUCBState(self.contexts, num_actions)
        self.counts = self._state.counts

    def select_action(self, *, context, rng: np.random.Generator) -> int:
        return self._state.select_action(context)

    def recommendation_policy(self):
        return self._state.greedy_policy()

    def _update_arm(self, *, context, arm: int, reward: float) -> None:
        self._state.update(context, arm, reward)


class ChosenUCBAgent(_ProtocolUCBAgent):
    def record_observation(self, *, context, recommendation: int, treatment: int, reward: float) -> None:
        self._update_arm(context=context, arm=recommendation, reward=reward)


class ActualUCBAgent(_ProtocolUCBAgent):
    def record_observation(self, *, context, recommendation: int, treatment: int, reward: float) -> None:
        self._update_arm(context=context, arm=treatment, reward=reward)


class ComplyUCBAgent(_ProtocolUCBAgent):
    def record_observation(self, *, context, recommendation: int, treatment: int, reward: float) -> None:
        if recommendation == treatment:
            self._update_arm(context=context, arm=recommendation, reward=reward)


class HierarchicalBanditAgent:
    def __init__(self, *, contexts: list | tuple, num_actions: int) -> None:
        self.contexts = tuple(contexts)
        self.num_actions = num_actions
        self._top = ContextualEXP3State(self.contexts, num_arms=3)
        self._experts = [
            ChosenUCBAgent(contexts=self.contexts, num_actions=num_actions),
            ActualUCBAgent(contexts=self.contexts, num_actions=num_actions),
            ComplyUCBAgent(contexts=self.contexts, num_actions=num_actions),
        ]
        self._pending_expert: dict = {}
        self._pending_probability: dict = {}

    def select_action(self, *, context, rng: np.random.Generator) -> int:
        expert_index, probabilities = self._top.sample_arm(context, rng)
        self._pending_expert[context] = expert_index
        self._pending_probability[context] = probabilities[expert_index]
        return self._experts[expert_index].select_action(context=context, rng=rng)

    def record_observation(self, *, context, recommendation: int, treatment: int, reward: float) -> None:
        expert_index = self._pending_expert.get(context, 0)
        probability = self._pending_probability.get(context, 1.0 / 3.0)
        self._top.update(context, expert_index, reward, probability)
        for expert in self._experts:
            expert.record_observation(
                context=context,
                recommendation=recommendation,
                treatment=treatment,
                reward=reward,
            )

    def recommendation_policy(self):
        # Use the chosen-protocol expert for deployment because it directly optimizes recommendations.
        return self._experts[0].recommendation_policy()


class ThompsonBoundedAgent:
    def __init__(self, *, contexts: list | tuple, num_actions: int) -> None:
        self.contexts = tuple(contexts)
        self.num_actions = num_actions
        self._thompson = ContextualBetaBernoulliState(self.contexts, num_actions)
        self._fallback = HierarchicalBanditAgent(contexts=self.contexts, num_actions=num_actions)
        self._source: dict = {}

    def select_action(self, *, context, rng: np.random.Generator) -> int:
        first = self._thompson.sample_action(context, rng)
        second = self._thompson.sample_action(context, rng)
        if first == second:
            self._source[context] = "thompson"
            return self._thompson.sample_action(context, rng)
        self._source[context] = "fallback"
        return self._fallback.select_action(context=context, rng=rng)

    def record_observation(self, *, context, recommendation: int, treatment: int, reward: float) -> None:
        source = self._source.get(context, "thompson")
        if source == "thompson":
            self._thompson.update(context, recommendation, reward)
            return
        self._fallback.record_observation(
            context=context,
            recommendation=recommendation,
            treatment=treatment,
            reward=reward,
        )

    def recommendation_policy(self):
        return self._thompson.greedy_policy()
