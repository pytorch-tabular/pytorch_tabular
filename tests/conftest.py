import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification


def load_regression_data():
    rng = np.random.default_rng(42)
    columns = {
        "MedInc": (0.5, 15),
        "HouseAge": (1, 52),
        "AveRooms": (2, 9),
        "AveBedrms": (0.5, 3),
        "Population": (100, 5000),
        "AveOccup": (1, 6),
        "Latitude": (32, 42),
        "Longitude": (-124, -114),
    }
    df = pd.DataFrame(
        {name: rng.uniform(low, high, 5000) for name, (low, high) in columns.items()}
    )
    df["MedHouseVal"] = 0.5 + 0.2 * df["MedInc"] + 0.1 * df["AveRooms"]
    df["MedHouseVal"] += rng.uniform(0, 0.5, len(df))
    df["HouseAgeBin"] = pd.qcut(df["HouseAge"], q=4)
    df["HouseAgeBin"] = "age_" + df.HouseAgeBin.cat.codes.astype(str)
    test_idx = df.sample(int(0.2 * len(df)), random_state=42).index
    test = df[df.index.isin(test_idx)]
    train = df[~df.index.isin(test_idx)]
    return (train, test, ["MedHouseVal"])


def load_classification_data():
    features, target = make_classification(
        n_samples=10000,
        n_features=10,
        n_informative=7,
        n_redundant=0,
        n_classes=7,
        n_clusters_per_class=1,
        random_state=42,
    )
    rng = np.random.default_rng(42)
    wilderness = np.eye(4)[rng.integers(4, size=len(features))]
    soil = np.eye(40)[rng.integers(40, size=len(features))]
    values = np.hstack([features, wilderness, soil])
    data = pd.DataFrame(values, columns=[f"feature_{i}" for i in range(54)])
    data["target"] = target + 1
    data["feature_0_cat"] = pd.qcut(data["feature_0"], q=4)
    data["feature_0_cat"] = "feature_0_" + data.feature_0_cat.cat.codes.astype(str)
    test_idx = data.sample(int(0.2 * len(data)), random_state=42).index
    test = data[data.index.isin(test_idx)]
    train = data[~data.index.isin(test_idx)]
    return (train, test, ["target"])


def load_timeseries_data():
    rng = np.random.default_rng(42)
    size = 20560
    dates = pd.date_range("2015-02-02", periods=size, freq="min")
    data = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d %H:%M:%S"),
            "Temperature": rng.uniform(19, 24, size),
            "Humidity": rng.uniform(20, 40, size),
            "Light": rng.uniform(0, 1000, size),
            "CO2": rng.uniform(400, 2000, size),
            "HumidityRatio": rng.uniform(0.002, 0.006, size),
        }
    )
    data["Occupancy"] = (data["Light"] > 500).astype(int)
    return (data.iloc[:10808].copy(), data.iloc[10808:].copy(), ["Occupancy"])


@pytest.fixture(scope="session", autouse=True)
def regression_data():
    return load_regression_data()


@pytest.fixture(scope="session", autouse=True)
def classification_data():
    return load_classification_data()


@pytest.fixture(scope="session", autouse=True)
def timeseries_data():
    return load_timeseries_data()
