import numpy as np

from of_civic_empirical.algorithms.compliance_aware import (
    ActualUCBAgent,
    ChosenUCBAgent,
    ComplyUCBAgent,
    HierarchicalBanditAgent,
    ThompsonBoundedAgent,
)
from of_civic_empirical.algorithms.kallus import TwoSLSFixedScheduleAgent, TwoSLSPluginEstimator
from of_civic_empirical.runner import run_agent
from of_civic_empirical.scenarios import strong_iv_binary_env


def test_protocol_ucb_updates_expected_arm() -> None:
    chosen = ChosenUCBAgent(contexts=[0], num_actions=2)
    actual = ActualUCBAgent(contexts=[0], num_actions=2)
    comply = ComplyUCBAgent(contexts=[0], num_actions=2)

    for agent in [chosen, actual, comply]:
        agent.record_observation(context=0, recommendation=0, treatment=1, reward=1.0)

    assert chosen.counts[0].tolist() == [1, 0]
    assert actual.counts[0].tolist() == [0, 1]
    assert comply.counts[0].tolist() == [0, 0]


def test_two_sls_plugin_matches_matrix_inverse_estimate() -> None:
    estimator = TwoSLSPluginEstimator(contexts=[0], num_actions=2)
    block = [
        (0, 0, 0, 0.0),
        (0, 0, 0, 0.0),
        (0, 0, 0, 0.0),
        (0, 0, 1, 1.0),
        (0, 1, 0, 0.0),
        (0, 1, 1, 1.0),
        (0, 1, 1, 1.0),
        (0, 1, 1, 1.0),
    ]
    for _ in range(64):
        for obs in block:
            estimator.record_observation(*obs)

    mu_hat = estimator.estimate_mu(0)
    assert mu_hat is not None
    assert np.allclose(mu_hat, np.array([0.0, 1.0]), atol=0.05)


def test_two_sls_fixed_schedule_prefers_under_sampled_arm() -> None:
    agent = TwoSLSFixedScheduleAgent(contexts=[0], num_actions=2, alpha=1.0)

    for _ in range(3):
        agent.record_observation(context=0, recommendation=0, treatment=0, reward=0.0)
    agent.record_observation(context=0, recommendation=1, treatment=1, reward=1.0)

    assert agent.select_action(context=0, rng=np.random.default_rng(0)) == 1


def test_hybrid_agents_run_on_toy_environment() -> None:
    env = strong_iv_binary_env()

    hb = HierarchicalBanditAgent(contexts=env.contexts, num_actions=env.num_actions)
    tb = ThompsonBoundedAgent(contexts=env.contexts, num_actions=env.num_actions)

    hb_result = run_agent(env=env, agent=hb, horizon=64, seed=3)
    tb_result = run_agent(env=env, agent=tb, horizon=64, seed=5)

    assert hb_result.history
    assert tb_result.history
    assert all(0 <= obs.recommendation < env.num_actions for obs in hb_result.history)
    assert all(0 <= obs.recommendation < env.num_actions for obs in tb_result.history)
