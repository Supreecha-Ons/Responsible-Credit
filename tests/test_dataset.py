from responsible_credit_ai.dataset import FEATURE_COLUMNS, get_feature_schema, load_credit_data, sample_applicants


def test_dataset_loads_and_maps_target():
    data, metadata = load_credit_data()
    assert len(data) == 1000
    assert metadata["target"] == "bad_credit"
    assert set(data["bad_credit"].unique()) == {0, 1}
    assert all(column in data.columns for column in FEATURE_COLUMNS)


def test_feature_schema_matches_sample_applicant():
    schema = get_feature_schema()
    sample = sample_applicants()["manual_review"]
    assert set(schema) == set(sample)
    assert schema["age"]["type"] == "number"
    assert schema["checking_status"]["type"] == "category"
