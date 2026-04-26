from responsible_credit_ai.training import train_model_package


def test_training_package_contains_required_reports(tmp_path):
    package = train_model_package(artifact_dir=tmp_path, persist=False)
    assert package["model_name"] in package["model_results"]
    assert package["best_metrics"]["roc_auc"] >= 0.5
    assert "fairness" in package
    assert "age_group" in package["fairness"]["sensitive_features"]
    assert len(package["threshold_table"]) >= 3
