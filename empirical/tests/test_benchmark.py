from of_civic_empirical.benchmark import build_track, run_track
from of_civic_empirical.scenarios import rectangular_overidentified_env, strong_iv_binary_env


def test_benchmark_track_builds_and_runs() -> None:
    env = strong_iv_binary_env()
    track = build_track("REC", env)

    assert "BRACE-REC" in track
    assert "Chosen-UCB" in track
    assert "HierarchicalBandit" in track

    results = run_track(env=env, track=track, horizon=32, seed=17)

    assert set(results) == set(track)
    assert all(result.history for result in results.values())


def test_inference_track_builds() -> None:
    env = strong_iv_binary_env()
    track = build_track("INF", env)

    assert "BRACE-INF" in track
    assert "Naive-Structural-Intervals" in track


def test_joint_track_builds() -> None:
    env = strong_iv_binary_env()
    track = build_track("RECERT", env)

    assert "RECERT" in track


def test_rectangular_track_omits_square_only_baselines_and_includes_generalized_variants() -> None:
    env = rectangular_overidentified_env()
    trt_track = build_track("TRT", env)
    rec_track = build_track("REC", env)

    assert "BRACE-TRT-Partial" in trt_track
    assert "BRACE-TRT-FAST" in trt_track
    assert "Chosen-UCB" not in trt_track
    assert "Actual-UCB" not in trt_track
    assert "BRACE-REC-FAST" in rec_track
    assert "HierarchicalBandit" not in rec_track
