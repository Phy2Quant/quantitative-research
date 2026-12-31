import numpy as np

from quantresearch.data.synthetic import simulate_gaussian_hmm


def test_simulate_gaussian_hmm():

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

    states, observations = simulate_gaussian_hmm(
        n_observations=1000,
        initial_prior=initial_prior,
        transition_matrix=transition_matrix,
        emission_parameters=emission_parameters,
        random_state=42,
    )

    assert len(states) == 1000
    assert len(observations) == 1000

    assert np.all(states >= 0)
    assert np.all(states < 3)

    assert np.all(np.isfinite(observations))


def test_reproducibility():

    initial_prior = np.array([0.60, 0.25, 0.15])

    transition_matrix = np.array([
        [0.85, 0.05, 0.10],
        [0.05, 0.85, 0.10],
        [0.15, 0.15, 0.70],
    ])

    emission_parameters = {
        "Bullish": {"mean": 0.001, "variance": 0.008**2},
        "Bearish": {"mean": -0.001, "variance": 0.012**2},
        "Neutral": {"mean": 0.000, "variance": 0.004**2},
    }

    result1 = simulate_gaussian_hmm(
        100, initial_prior, transition_matrix,
        emission_parameters, random_state=42
    )

    result2 = simulate_gaussian_hmm(
        100, initial_prior, transition_matrix,
        emission_parameters, random_state=42
    )

    np.testing.assert_array_equal(result1[0], result2[0])
    np.testing.assert_array_equal(result1[1], result2[1])
