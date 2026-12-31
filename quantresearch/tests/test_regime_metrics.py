import pytest

from quantresearch.evaluation.regime_metrics import regime_accuracy


def test_regime_accuracy():

    actual = [0, 1, 2, 0]

    probabilities = [
        [0.8, 0.1, 0.1],
        [0.1, 0.7, 0.2],
        [0.1, 0.2, 0.7],
        [0.2, 0.6, 0.2],
    ]

    result = regime_accuracy(actual, probabilities)

    assert result == pytest.approx(0.75)
