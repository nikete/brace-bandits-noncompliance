from of_civic_empirical.algorithms.of_civic import BraceAgent
from of_civic_empirical.runner import run_agent
from of_civic_empirical.scenarios import strong_iv_binary_env


def test_runner_returns_core_metrics() -> None:
    env = strong_iv_binary_env()
    agent = BraceAgent(
        contexts=env.contexts,
        num_actions=env.num_actions,
        objective="REC",
        delta=0.1,
        policy_class=env.enumerate_policies(),
    )

    result = run_agent(env=env, agent=agent, horizon=128, seed=13)

    assert len(result.history) == 128
    assert result.operational_regret >= 0.0
    assert result.best_rec_value == 0.75
    assert result.best_trt_value == 1.0
