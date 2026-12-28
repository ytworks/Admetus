"""Prediction contracts shared by the CLI, CSV runner and process pool."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from click.testing import CliRunner

from admetus.bundle.load import LoadedModel
from admetus.chem import parallel
from admetus.chem.spec import FeaturizerSpec
from admetus.cli import cmd_predict
from admetus.cli.main import cli
from admetus.errors import SpecMismatchError
from admetus.predict import runner
from admetus.train.prune import identity_basis
from admetus.train.transforms import IDENTITY


class _Booster:
    def predict(self, matrix):
        return np.full(matrix.shape[0], 0.25)


def _model(key: str) -> LoadedModel:
    spec = FeaturizerSpec("test", morgan_radius=2, morgan_bits=128, pharm_max_points=None)
    return LoadedModel(
        key=key, task="classification", spec=spec, basis=identity_basis(spec.n_features),
        boosters=[_Booster()], transform=IDENTITY, unit="binary", metadata={},
    )


@pytest.fixture
def predict(monkeypatch, tmp_path):
    for key in ("dili", "pampa"):
        (tmp_path / key).mkdir()
        (tmp_path / key / "bundle.json").write_text("{}")
    monkeypatch.setattr(cmd_predict, "load", lambda path: _model(Path(path).name))
    monkeypatch.delenv("ADMETUS_JOBS", raising=False)

    def invoke(*args):
        return CliRunner().invoke(cli, ["predict", "--models-dir", str(tmp_path), "--json", *args])

    return invoke


def test_all_uses_installed_models_in_registry_order(predict):
    result = predict("--all", "--smiles", "CCO")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["endpoints"] == ["pampa", "dili"]
    assert payload["added_columns"] == ["pampa", "pampa_ens_sd", "dili", "dili_ens_sd", "admetus_error"]
    assert payload["predictions"][0]["dili"] == 0.25


def test_missing_explicit_selection_and_corrupt_installed_models_fail(predict, monkeypatch):
    assert predict("--endpoint", "caco2", "--smiles", "CCO").exit_code == 3
    monkeypatch.setattr(cmd_predict, "load", Mock(side_effect=SpecMismatchError("wrong width")))
    result = predict("--all", "--smiles", "CCO")
    assert result.exit_code == 3
    assert "wrong width" in json.loads(result.stdout)["error"]


def test_all_requires_an_installed_registry_key(predict, monkeypatch):
    monkeypatch.setattr(cmd_predict, "available", lambda _: ["unregistered"])
    result = predict("--all", "--smiles", "CCO")
    assert result.exit_code == 3
    assert json.loads(result.stdout)["ok"] is False


def test_empty_models_list_and_predict_all_are_consistent(tmp_path):
    args = ["models", "list", "--models-dir", str(tmp_path)]
    assert CliRunner().invoke(cli, args).exit_code == 3
    result = CliRunner().invoke(cli, [*args, "--json"])
    assert result.exit_code == 3
    payload = json.loads(result.stdout)
    assert payload["ok"] is False and payload["n_models"] == 0 and payload["models"] == []
    result = CliRunner().invoke(cli, ["predict", "--all", "--smiles", "CCO", "--models-dir", str(tmp_path)])
    assert result.exit_code == 3


@pytest.mark.parametrize("memo_size,computed", [(0, 8), (1, 7), (100, 4)])
def test_unique_counts_survive_eviction_and_undecodable_cells(tmp_path, memo_size, computed):
    source, out = tmp_path / "in.csv", tmp_path / "out.csv"
    source.write_bytes(b"smiles\nCCO\nCCO\nCCO\nOCC\nC(O)C\nCCN\nCCO\n\xff\nCCN\n\xfe\n\xff\nCCO\n")
    report = runner.run(
        source, out, [_model("pampa"), _model("dili")], runner.Options(chunk_size=2, memo_size=memo_size)
    )
    assert report.n_rows == 12
    assert report.n_unique_raw == 6
    assert report.n_unique_canonical == 2
    assert report.n_featurized == computed
    assert report.n_failed == 3
    assert report.endpoints == [{"key": "pampa", "n_predicted": 9}, {"key": "dili", "n_predicted": 9}]
    assert [line.split(b",")[0] for line in out.read_bytes().splitlines()] == source.read_bytes().splitlines()


@pytest.mark.parametrize("args,code", [
    ([], 0),
    (["--strict", "--smiles", "invalid"], 4),
    (["--max-failures", "0", "--smiles", "invalid"], 2),
])
def test_inline_paths_stay_private_and_report_is_written_once(predict, tmp_path, monkeypatch, args, code):
    path = tmp_path / "report.json"
    writer = Mock(wraps=cmd_predict.write_report)
    monkeypatch.setattr(cmd_predict, "write_report", writer)
    result = predict("--endpoint", "dili", "--smiles", "CCO", "--report", str(path), *args)
    assert result.exit_code == code, result.output
    writer.assert_called_once()
    report, payload = json.loads(path.read_text()), json.loads(result.stdout)
    assert report["input"] is None and payload.get("input") is None
    assert report["endpoints"] == ["dili"]
    assert report["ok"] == payload["ok"] == (code == 0)
    assert "predictions" not in report
    if code != 2:
        assert "predictions" in payload


@pytest.mark.parametrize("header,extra", [
    ("smiles,note,note", []),
    ("smiles,dili", ["--on-collision", "replace"]),
    ("smiles,x_dili_ens_sd", ["--column-prefix", "x_", "--on-collision", "replace"]),
    ("smiles,admetus_error", ["--on-collision", "replace"]),
])
def test_duplicate_json_keys_refused_before_inference(predict, tmp_path, monkeypatch, header, extra):
    source, report = tmp_path / "in.csv", tmp_path / "report.json"
    source.write_text(header + "\nCCO,value\n")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    before = set(tmp_path.iterdir())
    run = Mock(side_effect=AssertionError("unexpected inference"))
    writer = Mock(wraps=cmd_predict.write_report)
    monkeypatch.setattr(runner, "run", run)
    monkeypatch.setattr(cmd_predict, "write_report", writer)
    result = predict("--endpoint", "dili", "-i", str(source), "--report", str(report), *extra)
    assert result.exit_code == 2, result.output
    run.assert_not_called()
    writer.assert_called_once()
    payload = json.loads(report.read_text())
    assert payload["ok"] is False and payload["endpoints"] == ["dili"]
    assert payload["input"] == str(source)
    assert set(tmp_path.iterdir()) == before | {report}


def test_suffix_and_csv_output_preserve_existing_values(predict, tmp_path):
    source, out = tmp_path / "in.csv", tmp_path / "out.csv"
    source.write_text("smiles,dili\nCCO,original\n")
    args = ["--endpoint", "dili", "-i", str(source)]
    result = predict(*args)
    assert result.exit_code == 0
    row = json.loads(result.stdout)["predictions"][0]
    assert row["dili"] == "original" and row["dili_admetus"] == 0.25
    result = predict(*args, "--on-collision", "replace", "-o", str(out))
    assert result.exit_code == 0
    assert "predictions" not in json.loads(result.stdout)
    assert out.read_text() == "smiles,dili,dili,dili_ens_sd,admetus_error\nCCO,original,0.25,0,\n"


@pytest.mark.parametrize("setting", [None, "7"])
def test_small_input_leaves_parent_thread_settings_alone(predict, monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", setting)
    monkeypatch.setattr(parallel.multiprocessing, "get_context", Mock(side_effect=AssertionError("pool started")))
    result = predict("--all", "--smiles", "CCO")
    assert result.exit_code == 0, result.output
    assert os.environ.get("OMP_NUM_THREADS") == setting


def test_job_threshold_and_positive_override(monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 12, raising=False)
    assert parallel.resolve_jobs(None, 1999) == 1
    assert parallel.resolve_jobs(None, 2000) == 8
    assert parallel.resolve_jobs(4, 1) == 4
    assert parallel.resolve_jobs(1, 2000) == 1


@pytest.fixture
def job_requests(monkeypatch):
    """Observe requested pool sizes, keeping tests in-process."""
    sizes = []

    def observe(spec, jobs, batch_size):
        sizes.append(jobs)
        return parallel.Featurizer(spec, jobs=1, batch_size=batch_size)

    monkeypatch.setattr(runner, "Featurizer", observe)
    return sizes


def test_cli_overrides_environment_even_for_small_inputs(predict, job_requests, monkeypatch):
    monkeypatch.setenv("ADMETUS_JOBS", "3")
    assert predict("--all", "--smiles", "C").exit_code == 0
    assert predict("--all", "--smiles", "C", "--jobs", "4").exit_code == 0
    assert job_requests == [3, 4]


def test_jobs_follow_uncached_work_and_reuse_pool(predict, job_requests, tmp_path, monkeypatch):
    monkeypatch.setattr(parallel, "IN_PROCESS_THRESHOLD", 2)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 5, raising=False)
    source = tmp_path / "input.csv"
    source.write_text("smiles\nC\nC\nC\nN\nO\nS\nC\nN\nCC\nCN\n")
    result = predict("--all", "-i", str(source), "--chunksize", "2")
    assert result.exit_code == 0, result.output
    assert job_requests == [1, 4]
    assert json.loads(result.stdout)["molecules"]["n_memo_hits"] == 3
