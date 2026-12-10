"""Normalizing published dataset files, and the assertions that guard it."""

from __future__ import annotations

import numpy as np
import pytest

from admetus.data import loader
from admetus.data.registry import Endpoint
from admetus.errors import InputDataError


def make_endpoint(**overrides) -> Endpoint:
    """A minimal endpoint for exercising the loader."""
    base = {
        "key": "fixture",
        "tdc_name": "Fixture",
        "dataverse_id": 1,
        "task": "classification",
        "metric": "auroc",
        "unit": "binary",
        "in_official_group": False,
        "description": "test fixture",
    }
    base.update(overrides)
    return Endpoint(**base)


def write_tab(tmp_path, rows: list[str], key: str = "fixture"):
    path = tmp_path / f"{key}.tab"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return tmp_path


def test_modern_header(tmp_path):
    directory = write_tab(tmp_path, ["Drug_ID\tDrug\tY", "a\tCCO\t1", "b\tCCN\t0"])
    dataset = loader.load(make_endpoint(), directory)
    assert dataset.smiles == ["CCO", "CCN"]
    assert dataset.ids == ["a", "b"]
    assert dataset.y.tolist() == [1.0, 0.0]


def test_legacy_header_is_accepted(tmp_path):
    """Older published files use ID / X / Y instead of Drug_ID / Drug / Y."""
    directory = write_tab(tmp_path, ["ID\tX\tY", "a\tCCO\t1", "b\tCCN\t0"])
    dataset = loader.load(make_endpoint(), directory)
    assert dataset.smiles == ["CCO", "CCN"]


def test_quoted_fields_are_unquoted(tmp_path):
    directory = write_tab(tmp_path, ["Drug_ID\tDrug\tY", '"a"\t"CCO"\t1', '"b"\t"CCN"\t0'])
    dataset = loader.load(make_endpoint(), directory)
    assert dataset.smiles == ["CCO", "CCN"]
    assert dataset.ids == ["a", "b"]


def test_species_filter_keeps_only_the_named_species(tmp_path):
    directory = write_tab(
        tmp_path,
        [
            "Drug_ID\tDrug\tY\tSpecies",
            "a\tCCO\t10.0\tHomo sapiens",
            "b\tCCN\t20.0\tCanis lupus familiaris",
            "c\tCCC\t30.0\tHomo sapiens",
        ],
    )
    endpoint = make_endpoint(task="regression", metric="mae", species_filter="Homo sapiens")
    dataset = loader.load(endpoint, directory)
    assert dataset.smiles == ["CCO", "CCC"]
    assert dataset.provenance["n_wrong_species"] == 1


def test_species_filter_without_the_column_is_refused(tmp_path):
    directory = write_tab(tmp_path, ["Drug_ID\tDrug\tY", "a\tCCO\t1"])
    endpoint = make_endpoint(species_filter="Homo sapiens")
    with pytest.raises(InputDataError, match="no Species column"):
        loader.load(endpoint, directory)


def test_wide_file_selects_one_label_column_and_drops_its_blanks(tmp_path):
    directory = write_tab(
        tmp_path,
        [
            "NR-AR\tSR-MMP\tID\tX",
            "1\t0\ta\tCCO",
            "\t1\tb\tCCN",
            "0\t1\tc\tCCC",
        ],
    )
    endpoint = make_endpoint(label_name="NR-AR")
    dataset = loader.load(endpoint, directory)
    assert dataset.smiles == ["CCO", "CCC"]
    assert dataset.y.tolist() == [1.0, 0.0]
    assert dataset.provenance["n_missing_label"] == 1


def test_missing_label_column_lists_what_is_available(tmp_path):
    directory = write_tab(tmp_path, ["NR-AR\tID\tX", "1\ta\tCCO"])
    with pytest.raises(InputDataError, match="SR-MMP|no label column"):
        loader.load(make_endpoint(label_name="SR-MMP"), directory)


def test_non_binary_label_in_a_classification_file_is_dropped(tmp_path):
    directory = write_tab(tmp_path, ["Drug_ID\tDrug\tY", "a\tCCO\t1", "b\tCCN\t0.5", "c\tCCC\t0"])
    dataset = loader.load(make_endpoint(), directory)
    assert dataset.y.tolist() == [1.0, 0.0]


def test_single_class_labels_are_refused(tmp_path):
    directory = write_tab(tmp_path, ["Drug_ID\tDrug\tY", "a\tCCO\t1", "b\tCCN\t1"])
    with pytest.raises(InputDataError, match="all one class"):
        loader.load(make_endpoint(), directory)


def test_negative_labels_contradict_a_log_transform(tmp_path):
    directory = write_tab(tmp_path, ["Drug_ID\tDrug\tY", "a\tCCO\t-1.0", "b\tCCN\t2.0"])
    endpoint = make_endpoint(task="regression", metric="mae", transform="log10_safe")
    with pytest.raises(InputDataError, match="negative labels"):
        loader.load(endpoint, directory)


def test_short_rows_are_skipped_not_padded(tmp_path):
    directory = write_tab(tmp_path, ["Drug_ID\tDrug\tY", "a\tCCO\t1", "b\tCCN", "c\tCCC\t0"])
    dataset = loader.load(make_endpoint(), directory)
    assert dataset.smiles == ["CCO", "CCC"]
    assert dataset.provenance["n_short_row"] == 1


def test_missing_file_names_the_remedy(tmp_path):
    with pytest.raises(InputDataError, match="admetus data fetch"):
        loader.load(make_endpoint(), tmp_path)


def test_empty_file_is_refused(tmp_path):
    (tmp_path / "fixture.tab").write_text("", encoding="utf-8")
    with pytest.raises(InputDataError, match="empty"):
        loader.load(make_endpoint(), tmp_path)


def test_unrecognizable_header_is_refused(tmp_path):
    directory = write_tab(tmp_path, ["alpha\tbeta", "1\t2"])
    with pytest.raises(InputDataError, match="structure column"):
        loader.load(make_endpoint(), directory)


def test_summary_and_rates(tmp_path):
    directory = write_tab(
        tmp_path, ["Drug_ID\tDrug\tY", "a\tCCO\t1", "b\tCCN\t0", "c\tCCC\t0", "d\tCCCC\t0"]
    )
    dataset = loader.load(make_endpoint(), directory)
    assert dataset.n_positive == 1
    assert dataset.pos_rate == pytest.approx(0.25)
    assert "25.0%" in dataset.summary()


def test_regression_summary_reports_the_range(tmp_path):
    directory = write_tab(tmp_path, ["Drug_ID\tDrug\tY", "a\tCCO\t1.5", "b\tCCN\t9.5"])
    dataset = loader.load(make_endpoint(task="regression", metric="mae"), directory)
    assert "1.5" in dataset.summary()
    assert np.isnan(dataset.pos_rate)


def test_rows_are_kept_as_published_including_duplicates(tmp_path):
    """Collapsing duplicate structures was an addition, and it is gone.

    The reference implementation builds its library row by row from what the source
    returns and splits whatever that gives. Two rows with the same structure now land
    wherever the random split puts them.
    """
    directory = write_tab(
        tmp_path,
        ["Drug_ID\tDrug\tY", "1\tCCO\t1.0", "2\tCCO\t3.0", "3\tCCN\t2.0"],
    )
    dataset = loader.load(make_endpoint(task="regression", metric="mae"), directory)

    assert len(dataset) == 3
    assert dataset.smiles == ["CCO", "CCO", "CCN"]
    assert dataset.y.tolist() == [1.0, 3.0, 2.0]
    assert "n_duplicate_removed" not in dataset.provenance


# --------------------------------------------------------------------------
# The parquet path.
#
# The OpenADMET depositions are parquet and name their columns in ways no TDC file
# does, so the registry entry declares the shape rather than the loader guessing it.
# --------------------------------------------------------------------------

# Not `importorskip` at module scope: that raises at collection and skips the WHOLE
# module, including the TSV contract above. pyarrow is deliberately absent from the
# inference install, which is exactly where losing those tests would go unnoticed.
pytest.importorskip  # noqa: B018 - referenced so the intent above is searchable
try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    HAVE_PYARROW = True
except ImportError:  # pragma: no cover - the inference install
    pa = pq = None
    HAVE_PYARROW = False

needs_pyarrow = pytest.mark.skipif(not HAVE_PYARROW, reason="pyarrow is not installed")


def make_parquet_endpoint(tmp_path, **overrides):
    """An endpoint reading a parquet deposition, with the OpenADMET column names."""
    from admetus.data.registry import DatasetFile

    datafile = DatasetFile(
        name="fixture",
        url="https://example.invalid/fixture.parquet",
        filename="fixture.parquet",
        fmt="parquet",
        smiles_column="OPENADMET_CANONICAL_SMILES",
        id_column="OPENADMET_INCHIKEY",
    )
    base = {
        "key": "fixture_parquet",
        "tdc_name": "Fixture",
        "source": "openadmet",
        "datafile": datafile,
        "task": "regression",
        "metric": "mae",
        "unit": "logD",
        "in_official_group": False,
        "description": "parquet test fixture",
        "label_name": "standard_value_mean",
    }
    base.update(overrides)
    return Endpoint(**base)


def write_parquet(tmp_path, columns, name="fixture.parquet"):
    path = tmp_path / name
    pq.write_table(pa.table(columns), path)
    return tmp_path


@needs_pyarrow
def test_a_parquet_deposition_reads_through_the_declared_columns(tmp_path):
    directory = write_parquet(tmp_path, {
        "OPENADMET_CANONICAL_SMILES": ["CCO", "CCN", "CCC"],
        "OPENADMET_INCHIKEY": ["AAA-N", "BBB-N", "CCC-N"],
        "standard_value_mean": [1.5, 2.5, 3.5],
    })
    dataset = loader.load(make_parquet_endpoint(tmp_path), directory)
    assert dataset.smiles == ["CCO", "CCN", "CCC"]
    assert dataset.ids == ["AAA-N", "BBB-N", "CCC-N"]
    assert dataset.y.tolist() == [1.5, 2.5, 3.5]


@needs_pyarrow
def test_the_identifier_is_kept_rather_than_falling_back_to_the_row_index(tmp_path):
    """Positional ids would make every tuning study name depend on file order.

    `splits.fold_signature` hashes row identities and the study name is built from
    that signature, so an identifier that silently became the row number would tie a
    measured decision to how the file happens to be sorted.
    """
    directory = write_parquet(tmp_path, {
        "OPENADMET_CANONICAL_SMILES": ["CCO", "CCN"],
        "OPENADMET_INCHIKEY": ["ZZZ-N", "YYY-N"],
        "standard_value_mean": [1.0, 2.0],
    })
    dataset = loader.load(make_parquet_endpoint(tmp_path), directory)
    assert dataset.ids == ["ZZZ-N", "YYY-N"]


@needs_pyarrow
def test_a_null_label_drops_its_row_and_is_counted(tmp_path):
    """The depositions are sparse: a column is measured on a fraction of the rows."""
    directory = write_parquet(tmp_path, {
        "OPENADMET_CANONICAL_SMILES": ["CCO", "CCN", "CCC"],
        "OPENADMET_INCHIKEY": ["AAA-N", "BBB-N", "CCC-N"],
        "standard_value_mean": [1.5, None, 3.5],
    })
    dataset = loader.load(make_parquet_endpoint(tmp_path), directory)
    assert len(dataset) == 2
    assert dataset.provenance["n_missing_label"] == 1


@needs_pyarrow
def test_a_declared_column_that_is_absent_is_named_rather_than_guessed_around(tmp_path):
    directory = write_parquet(tmp_path, {
        "OPENADMET_CANONICAL_SMILES": ["CCO"],
        "standard_value_mean": [1.0],
    })
    with pytest.raises(InputDataError, match="OPENADMET_INCHIKEY"):
        loader.load(make_parquet_endpoint(tmp_path), directory)


@needs_pyarrow
def test_a_missing_parquet_names_the_command_for_its_own_source(tmp_path):
    """'admetus data fetch' would not fetch an OpenADMET deposition."""
    with pytest.raises(InputDataError, match="admetus openadmet data fetch"):
        loader.load(make_parquet_endpoint(tmp_path), tmp_path)


@needs_pyarrow
def test_without_pyarrow_the_remedy_is_named(tmp_path, monkeypatch):
    """The inference install has no pyarrow on purpose, so the message has to say so."""
    import builtins

    from admetus.errors import DependencyError

    directory = write_parquet(tmp_path, {
        "OPENADMET_CANONICAL_SMILES": ["CCO"],
        "OPENADMET_INCHIKEY": ["AAA-N"],
        "standard_value_mean": [1.0],
    })
    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name.startswith("pyarrow"):
            raise ImportError("no pyarrow here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(DependencyError, match=r"admetus\[train\]"):
        loader.load(make_parquet_endpoint(tmp_path), directory)
