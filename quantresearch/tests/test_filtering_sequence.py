import numpy as np

from quantresearch.bayesian.filtering import (
    bayesian_filter_sequence,
)


def test_bayesian_filter_sequence():

    observations = np.array([
        0.012,
        -0.020,
        -0.015,
        0.008,
        0.004,
    ])

    initial_prior = np.array([0.60, 0.25, 0.15])

    transition_matrix = np.array([
        [0.85, 0.05, 0.10],
        [0.05, 0.85, 0.10],
        [0.15, 0.15, 0.70],
    ])

    emission_parameters = {
        "Bullish": {
            "mean": 0.001,
            "variance": 0.008**2,
        },
        "Bearish": {
            "mean": -0.001,
            "variance": 0.012**2,
        },
        "Neutral": {
            "mean": 0.000,
            "variance": 0.004**2,
        },
    }

    results = bayesian_filter_sequence(
        observations,
        initial_prior,
        transition_matrix,
        emission_parameters,
    )

    assert results.shape == (5, 3)

    np.testing.assert_allclose(
        results.sum(axis=1),
        np.ones(5),
    )

    assert np.all(results >= 0)
