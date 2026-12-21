from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from pytorch_tabular import tabular_model_sweep as sweep


@pytest.mark.parametrize(
    "metric,direction,scores,expected",
    [
        ("loss", "lower_is_better", [float("nan"), 0.8, 0.2], "C"),
        ("accuracy", "higher_is_better", [float("nan"), 0.2, 0.8], "C"),
        ("loss", "lower_is_better", [float("nan")] * 3, "A"),
    ],
)
def test_best_model_with_nan(monkeypatch, metric, direction, scores, expected):
    configs = []
    for name, score in zip("ABC", scores):
        config = Mock(spec=sweep.ModelConfig, task="classification")
        config.name = name
        config.score = score
        configs.append(config)

    def make_candidate(model_config, **kwargs):
        candidate = Mock(num_params=1)
        candidate.name = model_config.name
        candidate.trainer = SimpleNamespace(early_stopping_callback=None, max_epochs=1)
        candidate.evaluate.return_value = [{f"test_{metric}": model_config.score}]
        return candidate

    monkeypatch.setattr(sweep, "TabularModel", make_candidate)
    data = pd.DataFrame({"x": [0, 1]})
    results, best = sweep.model_sweep(
        task="classification",
        train=data,
        test=data,
        data_config=None,
        optimizer_config=None,
        trainer_config=None,
        model_list=configs,
        rank_metric=(metric, direction),
        progress_bar=False,
        suppress_lightning_logger=False,
    )

    assert results.iloc[0]["model"] == expected
    assert best.name == expected
