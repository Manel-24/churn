"""Data layer: validation rules, cleaning, ingestion of new batches."""

from __future__ import annotations

import pandas as pd
import pytest

from churn.data.ingest import ingest_batches
from churn.data.preprocess import clean, feature_columns
from churn.data.validate import validate_dataframe


class TestValidation:
    def test_valid_dataset_passes(self, raw_df, params):
        report = validate_dataframe(raw_df, params)
        assert report["success"], report["errors"]

    def test_missing_column_is_blocking(self, raw_df, params):
        report = validate_dataframe(raw_df.drop(columns=["Contract"]), params)
        assert not report["success"]
        assert any("missing columns" in e for e in report["errors"])

    def test_out_of_range_values_are_blocking(self, raw_df, params):
        raw_df.loc[0, "tenure"] = 999
        report = validate_dataframe(raw_df, params)
        assert any("tenure" in e for e in report["errors"])

    def test_unseen_category_is_only_a_warning(self, raw_df, params):
        raw_df.loc[0, "PaymentMethod"] = "Crypto"
        report = validate_dataframe(raw_df, params)
        assert report["success"]
        assert any("PaymentMethod" in w for w in report["warnings"])

    def test_too_few_rows(self, raw_df, params):
        assert not validate_dataframe(raw_df.head(10), params)["success"]

    def test_degenerate_target(self, raw_df, params):
        raw_df["Churn"] = "No"
        report = validate_dataframe(raw_df, params)
        assert any("imbalanced" in e for e in report["errors"])


class TestCleaning:
    def test_target_is_binary_int(self, clean_df):
        assert set(clean_df["Churn"].unique()) <= {0, 1}
        assert clean_df["Churn"].dtype.kind == "i"

    def test_blank_total_charges_for_new_customers(self, clean_df):
        assert clean_df["TotalCharges"].dtype.kind == "f"
        assert (clean_df.loc[clean_df["tenure"] == 0, "TotalCharges"] == 0).all()

    def test_duplicates_are_dropped(self, raw_df, params):
        dup = pd.concat([raw_df, raw_df.head(5)])
        assert len(clean(dup, params)) == len(raw_df)

    def test_feature_columns_exist(self, clean_df, params):
        assert set(feature_columns(params)) <= set(clean_df.columns)


class TestIngestion:
    def test_batches_are_merged_deduplicated_and_archived(self, tmp_path, raw_df):
        raw = tmp_path / "raw.csv"
        incoming, archive = tmp_path / "incoming", tmp_path / "archive"
        incoming.mkdir()
        raw_df.to_csv(raw, index=False)
        new = raw_df.head(20).copy()
        new["customerID"] = [f"NEW{i}" for i in range(20)]
        new.to_csv(incoming / "b1.csv", index=False)
        raw_df.head(5).to_csv(incoming / "b2.csv", index=False)  # already known ids

        result = ingest_batches(incoming, raw, archive)

        assert result["batches"] == 2
        assert result["total_rows"] == len(raw_df) + 20
        assert not list(incoming.glob("*.csv"))
        assert len(list(archive.glob("*.csv"))) == 2

    def test_batch_with_missing_columns_is_rejected(self, tmp_path, raw_df):
        raw = tmp_path / "raw.csv"
        incoming = tmp_path / "incoming"
        incoming.mkdir()
        raw_df.to_csv(raw, index=False)
        raw_df.drop(columns=["tenure"]).head(3).to_csv(incoming / "bad.csv", index=False)
        with pytest.raises(ValueError, match="missing columns"):
            ingest_batches(incoming, raw, tmp_path / "archive")


class TestSplit:
    def test_hash_split_is_stable_when_data_grows(self):
        from churn.data.preprocess import hash_split

        ids = pd.Series([f"C{i}" for i in range(5000)])
        small = hash_split(ids[:3000], 0.2)
        big = hash_split(ids, 0.2)
        # a customer never changes side when new customers arrive
        assert (small.values == big[:3000].values).all()
        assert 0.17 < big.mean() < 0.23
