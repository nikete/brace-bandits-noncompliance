from of_civic_empirical.report import write_report


def test_report_writer_emits_core_artifacts(tmp_path) -> None:
    write_report(
        output_dir=tmp_path,
        scenario_names=["direct_control_equivalence", "workflow_redesign_future_control"],
        seeds_override=1,
        horizon_override=32,
    )

    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "runs.csv").exists()
    assert (tmp_path / "plots" / "rec_mean_estimated_primary_value.png").exists()
    assert (tmp_path / "plots" / "trt_mean_estimated_primary_value.png").exists()
    assert (tmp_path / "plots" / "inf_coverage_rate.png").exists()
    assert (tmp_path / "plots" / "recert_mean_rec_deployed_value.png").exists()
    assert (tmp_path / "plots" / "paper_rec_objective_choice.png").exists()


def test_report_writer_emits_curated_paper_figures(tmp_path) -> None:
    write_report(
        output_dir=tmp_path,
        scenario_names=[
            "strong_iv_easy",
            "weak_iv_small_gap",
            "harmful_actual_trap",
            "homogeneity_violation",
            "rectangular_overidentified",
            "weak_iv_rescued_by_extra_instrument",
        ],
        seeds_override=1,
        horizon_override=32,
    )

    assert (tmp_path / "plots" / "paper_trt_deployment_outcomes.png").exists()
    assert (tmp_path / "plots" / "paper_inf_interval_width.png").exists()
