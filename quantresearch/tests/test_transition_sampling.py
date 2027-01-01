import numpy as np

from quantresearch.bayesian.transition_sampling import (
    sample_transition_matrix,
)


def test_sample_transition_matrix():

    states = np.array([0, 0, 1, 0, 2, 2, 0])

    transition_prior = np.array([
        [8.5, 0.5, 1.0],
        [0.5, 8.5, 1.0],
        [1.5, 1.5, 7.0],
    ])

    rng = np.random.default_rng(42)

    matrix = sample_transition_matrix(
        states,
        transition_prior,
        rng,
    )

    assert matrix.shape == (3, 3)

    assert np.all(matrix >= 0)

    np.testing.assert_allclose(
        matrix.sum(axis=1),
        np.ones(3),
    )
