"""Unit tests for CSV parsing and built-in dataset loading."""

from __future__ import annotations

import pytest

from core.data_loader import load_builtin_dataset, parse_uploaded_csv


def test_parse_uploaded_csv_never_guesses_target() -> None:
    csv_bytes = b"feature_a,feature_b,label\n1,10,yes\n2,20,no\n3,30,yes\n"
    ds, errs = parse_uploaded_csv(csv_bytes, "test.csv")
    assert errs == []
    assert ds is not None
    assert ds.suggested_target is None
    assert ds.df.shape == (3, 3)


def test_parse_uploaded_csv_semicolon_delimiter() -> None:
    csv_bytes = b"a;b;c\n1;2;3\n4;5;6\n"
    ds, errs = parse_uploaded_csv(csv_bytes, "semi.csv", delimiter=";")
    assert errs == []
    assert ds is not None
    assert list(ds.df.columns) == ["a", "b", "c"]


def test_parse_uploaded_csv_deduplicates_columns() -> None:
    csv_bytes = b"x,x,y\n1,2,3\n4,5,6\n"
    ds, errs = parse_uploaded_csv(csv_bytes, "dups.csv")
    assert errs == []
    assert ds is not None
    assert len(set(ds.df.columns)) == 3
    assert any("deduplicated" in w.lower() for w in ds.warnings)


def test_parse_uploaded_csv_bom_and_latin1_and_tsv() -> None:
    bom_csv = "\ufeffid,score,label\n1,10.5,yes\n2,20.1,no\n".encode("utf-8")
    ds_bom, errs_bom = parse_uploaded_csv(bom_csv, "bom.csv")
    assert errs_bom == []
    assert ds_bom is not None
    assert list(ds_bom.df.columns) == ["id", "score", "label"]

    lat_csv = "city,temp,label\nM\xfcnchen,12.5,cold\nSevilla,28.0,hot\n".encode("latin-1")
    ds_lat, errs_lat = parse_uploaded_csv(lat_csv, "latin.csv")
    assert errs_lat == []
    assert ds_lat is not None
    assert any("latin-1" in w.lower() for w in ds_lat.warnings)

    tsv_bytes = b"col1\tcol2\tcol3\n1\t2\t3\n4\t5\t6\n"
    ds_tsv, errs_tsv = parse_uploaded_csv(tsv_bytes, "tabs.csv", delimiter="\t")
    assert errs_tsv == []
    assert ds_tsv is not None
    assert list(ds_tsv.df.columns) == ["col1", "col2", "col3"]

    one_col = b"only_col\n1\n2\n3\n"
    ds_one, errs_one = parse_uploaded_csv(one_col, "one.csv")
    assert errs_one == []
    assert ds_one is not None
    assert list(ds_one.df.columns) == ["only_col"]
    assert any("1 column" in w.lower() for w in ds_one.warnings)

    spaced_dups = b" feat , feat , target \n1,2,0\n3,4,1\n5,6,0\n"
    ds_sp, errs_sp = parse_uploaded_csv(spaced_dups, "spaced.csv")
    assert errs_sp == []
    assert ds_sp is not None
    assert list(ds_sp.df.columns) == ["feat", "feat_1", "target"]
    assert any("deduplicated" in w.lower() for w in ds_sp.warnings)


def test_parse_uploaded_csv_rejects_empty_and_header_only() -> None:
    ds_empty, errs_empty = parse_uploaded_csv(b"", "empty.csv")
    assert ds_empty is None
    assert errs_empty

    ds_hdr, errs_hdr = parse_uploaded_csv(b"a,b,c\n", "header_only.csv")
    assert ds_hdr is None
    assert errs_hdr


@pytest.mark.parametrize(
    "dataset_id",
    [
        "iris",
        "breast_cancer",
        "wine",
        "digits",
        "synthetic_clf",
        "diabetes",
        "synthetic_reg",
        "make_blobs",
        "make_moons",
        "make_circles",
        "sample_customers",
    ],
)
def test_load_builtin_datasets(dataset_id: str) -> None:
    ds, errs = load_builtin_dataset(dataset_id, n_samples=100, n_features=4, n_classes=3)
    assert errs == []
    assert ds is not None
    assert ds.df.shape[0] > 0
    assert ds.df.shape[1] >= 2
