from of_civic_empirical.algorithms.joint import RecertAgent
from of_civic_empirical.runner import run_agent
from of_civic_empirical.scenarios import homogeneity_violation_env, strong_iv_binary_env


def test_joint_agent_keeps_rec_policy_and_abstains_on_trt_under_homogeneity_failure() -> None:
    env = homogeneity_violation_env()
    agent = RecertAgent(
        contexts=env.contexts,
        num_recommendations=env.num_recommendations,
        num_treatments=env.num_treatments,
        recommendation_policy_class=env.enumerate_recommendation_policies(),
        treatment_policy_class=env.enumerate_treatment_policies(),
    )

    result = run_agent(env=env, agent=agent, horizon=2048, seed=23)

    assert result.final_recommendation_policy is not None
    assert result.final_recommendation_policy(0) == env.best_recommendation_policy()(0)
    assert result.deployed_recommendation_policy is not None
    assert result.deployed_recommendation_policy(0) == env.best_recommendation_policy()(0)
    assert result.deployed_treatment_policy is None


def test_joint_agent_can_certificate_trt_on_easy_strong_iv() -> None:
    env = strong_iv_binary_env()
    agent = RecertAgent(
        contexts=env.contexts,
        num_recommendations=env.num_recommendations,
        num_treatments=env.num_treatments,
        recommendation_policy_class=env.enumerate_recommendation_policies(),
        treatment_policy_class=env.enumerate_treatment_policies(),
    )

    result = run_agent(env=env, agent=agent, horizon=4096, seed=29)

    assert result.final_recommendation_policy is not None
    assert result.final_treatment_policy is not None
    assert result.deployed_recommendation_policy is not None
    assert result.final_recommendation_policy(0) == 1
    assert result.final_treatment_policy(0) == 1
