import pytest
import numpy as np

from quantresearch.evaluation.regime_metrics import (
    regime_accuracy,
    confusion_matrix,
    brier_score,
)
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
    
def test_confusion_matrix():

    actual = [0, 1, 2, 0, 2]
    predicted = [0, 1, 1, 0, 2]

    result = confusion_matrix(actual, predicted)

    expected = [
        [2, 0, 0],
        [0, 1, 0],
        [0, 1, 1],
    ]

    np.testing.assert_array_equal(result, expected)


def test_brier_score():

    actual = [0, 1]

    probabilities = [
        [0.8, 0.1, 0.1],
        [0.2, 0.7, 0.1],
    ]

    result = brier_score(actual, probabilities)

    expected = 0.1

    assert result == pytest.approx(expected)
