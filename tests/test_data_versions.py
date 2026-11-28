"""Checks for named training data versions and their link to models."""

import pandas as pd
import pytest

from app import data_versions
from app.config import DATA_DIR
from app.model_registry import load_registry
from scripts.train import check_no_holdout_leak


def test_every_version_is_unchanged_and_clean():
    messages = pd.read_csv(DATA_DIR / "messages.csv")
    for name in data_versions.load_index():
        rows = data_versions.load_version(name)  # raises if the file changed since creation
        check_no_holdout_leak(rows, messages)    # raises if golden or test data is inside


def test_every_model_links_to_its_data_version():
    index = data_versions.load_index()
    for version, entry in load_registry()["models"].items():
        assert entry["data_version"] in index, version
        assert entry["data_fingerprint"] == index[entry["data_version"]]["fingerprint"], version


def test_changed_version_file_is_detected(tmp_path, monkeypatch):
    monkeypatch.setattr(data_versions, "VERSIONS_DIR", tmp_path)
    monkeypatch.setattr(data_versions, "INDEX_FILE", tmp_path / "index.json")
    rows = pd.DataFrame({"text": ["a", "b"], "true_sentiment": ["positive", "negative"]})
    rows.to_csv(tmp_path / "data_x.csv", index=False)
    (tmp_path / "index.json").write_text(f'{{"data_x": {{"fingerprint": "{data_versions.fingerprint(rows)}"}}}}')
    data_versions.load_version("data_x")  # unchanged: OK

    rows.assign(true_sentiment=["positive", "positive"]).to_csv(tmp_path / "data_x.csv", index=False)
    with pytest.raises(ValueError):
        data_versions.load_version("data_x")
