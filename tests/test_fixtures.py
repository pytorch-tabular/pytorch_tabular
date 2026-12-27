import runpy
from pathlib import Path

import pandas as pd
import pytest

from tests.conftest import (
    load_classification_data,
    load_regression_data,
    load_timeseries_data,
)


@pytest.mark.parametrize(
    "loader,n_train,n_test,target",
    [
        (load_regression_data, 4000, 1000, "MedHouseVal"),
        (load_classification_data, 8000, 2000, "target"),
        (load_timeseries_data, 10808, 9752, "Occupancy"),
    ],
)
def test_fixture_is_reproducible(loader, n_train, n_test, target):
    train, test, targets = loader()
    other_train, other_test, other_targets = loader()
    assert targets == other_targets == [target]
    assert len(train) == n_train
    assert len(test) == n_test
    assert train.index.intersection(test.index).empty
    assert target in train
    assert not train.isna().any().any()
    assert not test.isna().any().any()
    pd.testing.assert_frame_equal(train, other_train)
    pd.testing.assert_frame_equal(test, other_test)


def test_classification_fixture_targets():
    train, test, _ = load_classification_data()
    for data in (train, test):
        assert set(data["target"]) == set(range(1, 8))
        assert set(data["feature_53"]) == {0, 1}
        assert data["feature_0_cat"].nunique() == 4


def test_timeseries_fixture_frequency():
    train, test, _ = load_timeseries_data()
    dates = pd.to_datetime(pd.concat([train, test])["date"])
    assert (dates.diff().dropna() == pd.Timedelta(minutes=1)).all()


def test_fixture_loaders_do_not_fetch_datasets(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Dataset fixtures must not use network downloads")

    monkeypatch.setattr("urllib.request.urlretrieve", fail)
    monkeypatch.setattr("urllib.request.urlopen", fail)
    monkeypatch.setattr("sklearn.datasets.fetch_california_housing", fail)
    monkeypatch.setattr("sklearn.datasets.fetch_covtype", fail)
    namespace = runpy.run_path(str(Path(__file__).with_name("conftest.py")))
    for name in (
        "load_regression_data",
        "load_classification_data",
        "load_timeseries_data",
    ):
        namespace[name]()
