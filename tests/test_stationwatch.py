import json
from dataclasses import replace

import pytest

from stationwatch.config import Config, load_config
from stationwatch.data import fingerprint, split_data
from stationwatch.registry import load_version, save_version
from stationwatch.serve import predict
from stationwatch.tracking import best_run, log_run
from stationwatch.train import fit_model, score


@pytest.fixture(scope="module")
def sample():
    config = Config()
    train, validation, test = split_data(config.seed)
    model = fit_model(train, config)
    return config, train, validation, test, model


@pytest.fixture
def saved_metadata(sample):
    config, train, validation, _, model = sample
    return {
        "settings": {"model_type": config.model_type, "threshold": config.threshold},
        "fingerprint": fingerprint(train),
        "validation": score(model, validation, config.threshold),
        "baseline": score(fit_model(train, config, True), validation, config.threshold),
    }


@pytest.mark.parametrize(
    ("environment", "override", "expected"),
    [(None, None, 10), ("20", None, 20), ("20", 30, 30)],
)
def test_configuration_precedence(
    tmp_path, monkeypatch, environment, override, expected
):
    path = tmp_path / "config.yaml"
    path.write_text("seed: 10\n", encoding="utf-8")
    monkeypatch.delenv("STATIONWATCH_SEED", raising=False)
    if environment:
        monkeypatch.setenv("STATIONWATCH_SEED", environment)
    overrides = {"seed": override} if override else {}
    assert load_config(path, overrides).seed == expected


def test_invalid_configuration(monkeypatch):
    with pytest.raises(ValueError, match="threshold must be"):
        load_config(overrides={"threshold": 1.2})
    monkeypatch.setenv("STATIONWATCH_THRESOLD", "0.5")
    with pytest.raises(ValueError, match="Unknown setting.*thresold"):
        load_config()


def test_stratified_disjoint_split(sample):
    _, train, validation, test, _ = sample
    assert [len(train), len(validation), len(test)] == [3600, 1200, 1200]
    partitions = [set(part.index) for part in (train, validation, test)]
    assert len(set.union(*partitions)) == 6000
    for part in (train, validation, test):
        assert part["runs_empty"].mean() == pytest.approx(0.2515, abs=0.001)


def test_repeatability_and_fingerprint(sample):
    config, train, validation, _, model = sample
    second_train, second_validation, _ = split_data(config.seed)
    second_model = fit_model(second_train, config)
    assert score(model, validation, config.threshold) == score(
        second_model, second_validation, config.threshold
    )
    assert fingerprint(train) == fingerprint(second_train)
    assert fingerprint(train) != fingerprint(split_data(config.seed + 1)[0])


def test_both_model_families_beat_baseline(sample, saved_metadata):
    config, train, validation, _, _ = sample
    forest = fit_model(train, replace(config, model_type="forest"))
    baseline = saved_metadata["baseline"]["average_precision"]
    assert saved_metadata["validation"]["average_precision"] > baseline
    assert score(forest, validation, config.threshold)["average_precision"] > baseline


def test_log_tracks_and_ranks_runs(tmp_path):
    path = tmp_path / "runs.jsonl"
    better = {"average_precision": 0.75, "seed": 42, "fingerprint": "example"}
    log_run(path, better)
    log_run(path, {"average_precision": 0.25})
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 2
    assert best_run(records) == better


def test_version_saves_and_loads(tmp_path, sample, saved_metadata):
    first = save_version(tmp_path, sample[-1], saved_metadata)
    before = (first / "metadata.json").read_bytes()
    second = save_version(tmp_path, sample[-1], saved_metadata)
    assert (first.name, second.name) == ("v0001", "v0002")
    assert (first / "metadata.json").read_bytes() == before
    assert load_version(tmp_path, "v0001")[1]["version"] == "v0001"
    assert load_version(tmp_path, "latest")[1]["version"] == "v0002"
    with pytest.raises(ValueError, match="v9999.*v0001, v0002"):
        load_version(tmp_path, "v9999")


def test_hash_rejects_still_loadable_model(tmp_path, sample, saved_metadata):
    saved = save_version(tmp_path, sample[-1], saved_metadata)
    with (saved / "model.joblib").open("ab") as stream:
        stream.write(b"extra bytes")
    with pytest.raises(ValueError, match="Model hash mismatch"):
        load_version(tmp_path, saved.name)


def test_generated_card(tmp_path, sample, saved_metadata):
    saved = save_version(tmp_path, sample[-1], saved_metadata)
    card = (saved / "MODEL_CARD.md").read_text(encoding="utf-8")
    for heading in ("Intended use", "Model", "Data", "Results", "Limits"):
        assert f"## {heading}\n" in card
    assert "| Average precision | 0.252 |" in card


def test_app_prediction_and_validation(sample):
    model = sample[-1]
    conditions = (8, 1, 14, 0, 19, 3, 0, 360)
    result = predict(model, 0.5, *conditions)
    assert 0 <= float(result.split("%")[0]) <= 100
    assert "chance of running empty" in result
    assert predict(model, 0.5, None, *conditions[1:]) == "Enter a value for Hour."
    assert predict(model, 0.5, 30, *conditions[1:]) == "Hour must be between 5 and 22."
