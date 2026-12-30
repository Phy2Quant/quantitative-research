import numpy as np

from quantresearch.bayesian.filtering import bayesian_filter_step


def test_bayesian_filter_step():

    previous_posterior = np.array([0.60, 0.25, 0.15])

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

    posterior = bayesian_filter_step(
        previous_posterior,
        transition_matrix,
        observation=-0.02,
        emission_parameters=emission_parameters,
    )

    assert abs(sum(posterior.values()) - 1.0) < 1e-10

    assert set(posterior.keys()) == {
        "Bullish",
        "Bearish",
        "Neutral",
    }
