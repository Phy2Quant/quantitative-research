import numpy as np
import pytest

from quantresearch.models.markov import (
    validate_transition_matrix,
    predict_next_state,
)


def test_transition_matrix_valid():
    matrix = np.array([
        [0.85, 0.05, 0.10],
        [0.05, 0.85, 0.10],
        [0.15, 0.15, 0.70],
    ])

    result = validate_transition_matrix(matrix)

    np.testing.assert_allclose(result.sum(axis=1), 1.0)


def test_transition_matrix_invalid():
    matrix = np.array([
        [0.80, 0.10, 0.10],
        [0.20, 0.20, 0.20],
        [0.15, 0.15, 0.70],
    ])

    with pytest.raises(ValueError):
        validate_transition_matrix(matrix)


def test_predict_next_state():
    prior = np.array([0.60, 0.25, 0.15])

    matrix = np.array([
        [0.85, 0.05, 0.10],
        [0.05, 0.85, 0.10],
        [0.15, 0.15, 0.70],
    ])

    result = predict_next_state(prior, matrix)

    #expected = np.array([0.535, 0.2625, 0.2025])
    expected = np.array([0.545, 0.265, 0.19])

    np.testing.assert_allclose(result, expected)


def test_invalid_prior():
    prior = np.array([0.60, 0.25, 0.25])

    matrix = np.eye(3)

    with pytest.raises(ValueError):
        predict_next_state(prior, matrix)
