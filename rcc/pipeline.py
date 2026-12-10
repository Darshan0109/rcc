"""Run every step in order, as the notebook does."""
from rcc.steps import (benchmark, cohort, hypotheses, kits23, reverse, sensitivity,
                       setup)


def mount_drive():
    """Mount Google Drive when running in Colab (the KiTS23 table is read from it)."""
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except ImportError:
        pass


STEPS = [
    setup.setup,
    cohort.locate_mpuh_csvs,
    cohort.load_mpuh,
    cohort.audit_shared_scans,
    cohort.build_feature_matrix,
    benchmark.near_zero_variance_audit,
    benchmark.run_benchmark,
    benchmark.benchmark_figures,
    benchmark.cache_folds,
    benchmark.selection_stability,
    benchmark.confidence_intervals,
    benchmark.nested_cv,
    benchmark.permutation_test,
    benchmark.define_baselines,
    benchmark.baselines,
    benchmark.matched_classifier,
    benchmark.operating_points,
    benchmark.decision_curves,
    benchmark.shap_and_learning_curve,
    benchmark.imbalance_arms,
    benchmark.imbalance_audit,
    benchmark.cohort_description,
    hypotheses.define_feature_sets,
    hypotheses.h1_within_mpuh,
    hypotheses.h2_within_mpuh,
    mount_drive,
    kits23.validate_on_kits23,
    kits23.kits23_cross_validation,
    kits23.penalty_rule_sensitivity,
    kits23.phase_from_provenance,
    kits23.export_kits23_predictions,
    reverse.reverse_direction,
    reverse.by_subtype,
    sensitivity.comparator_and_reextraction,
    sensitivity.kits23_feature_variants,
]


def run_all():
    for run_step in STEPS:
        run_step()


if __name__ == "__main__":
    run_all()
