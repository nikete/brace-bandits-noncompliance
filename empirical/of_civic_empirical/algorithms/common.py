from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from of_civic_empirical.env import Context, TabularPolicy


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float


class ContextualUCBState:
    def __init__(self, contexts: tuple[Context, ...], num_actions: int, bonus_scale: float = 2.0) -> None:
        self.contexts = contexts
        self.num_actions = num_actions
        self.bonus_scale = bonus_scale
        self.counts = {context: np.zeros(num_actions, dtype=int) for context in contexts}
        self.reward_sums = {context: np.zeros(num_actions, dtype=float) for context in contexts}

    def select_action(self, context: Context) -> int:
        counts = self.counts[context]
        reward_sums = self.reward_sums[context]
        unexplored = np.flatnonzero(counts == 0)
        if unexplored.size > 0:
            return int(unexplored[0])
        total = int(counts.sum())
        means = reward_sums / counts
        bonuses = np.sqrt(self.bonus_scale * np.log(max(total, 2)) / counts)
        return int(np.argmax(means + bonuses))

    def update(self, context: Context, arm: int, reward: float) -> None:
        self.counts[context][arm] += 1
        self.reward_sums[context][arm] += reward

    def greedy_policy(self) -> TabularPolicy:
        actions = []
        for context in self.contexts:
            counts = self.counts[context]
            means = np.divide(
                self.reward_sums[context],
                np.maximum(counts, 1),
                dtype=float,
            )
            actions.append(int(np.argmax(means)))
        return TabularPolicy(contexts=self.contexts, actions=tuple(actions))


class ContextualBetaBernoulliState:
    def __init__(self, contexts: tuple[Context, ...], num_actions: int) -> None:
        self.contexts = contexts
        self.num_actions = num_actions
        self.successes = {context: np.ones(num_actions, dtype=float) for context in contexts}
        self.failures = {context: np.ones(num_actions, dtype=float) for context in contexts}

    def sample_action(self, context: Context, rng: np.random.Generator) -> int:
        theta = rng.beta(self.successes[context], self.failures[context])
        return int(np.argmax(theta))

    def update(self, context: Context, arm: int, reward: float) -> None:
        self.successes[context][arm] += reward
        self.failures[context][arm] += 1.0 - reward

    def greedy_policy(self) -> TabularPolicy:
        actions = []
        for context in self.contexts:
            posterior_means = self.successes[context] / (
                self.successes[context] + self.failures[context]
            )
            actions.append(int(np.argmax(posterior_means)))
        return TabularPolicy(contexts=self.contexts, actions=tuple(actions))


class ContextualEXP3State:
    def __init__(self, contexts: tuple[Context, ...], num_arms: int, gamma: float = 0.07) -> None:
        self.contexts = contexts
        self.num_arms = num_arms
        self.gamma = gamma
        self.weights = {context: np.ones(num_arms, dtype=float) for context in contexts}

    def probabilities(self, context: Context) -> np.ndarray:
        weights = self.weights[context]
        normalized = weights / weights.sum()
        return (1.0 - self.gamma) * normalized + self.gamma / self.num_arms

    def sample_arm(self, context: Context, rng: np.random.Generator) -> tuple[int, np.ndarray]:
        probabilities = self.probabilities(context)
        arm = int(rng.choice(self.num_arms, p=probabilities))
        return arm, probabilities

    def update(self, context: Context, arm: int, reward: float, probability: float) -> None:
        estimated_reward = reward / max(probability, 1e-12)
        growth = np.exp(self.gamma * estimated_reward / self.num_arms)
        self.weights[context][arm] *= growth
