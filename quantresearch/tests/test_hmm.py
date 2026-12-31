import numpy as np

from quantresearch.models.hmm import forward_algorithm


def test_forward_algorithm():

    prior = np.array([0.6, 0.4])

    transition = np.array([
        [0.8, 0.2],
        [0.3, 0.7],
    ])

    likelihoods = np.array([
        [0.5, 0.1],
        [0.2, 0.7],
        [0.8, 0.3],
    ])

    alpha, log_likelihood = forward_algorithm(
        prior, transition, likelihoods
    )

    assert alpha.shape == (3, 2)

    np.testing.assert_allclose(
        alpha.sum(axis=1),
        np.ones(3),
    )

    assert np.isfinite(log_likelihood)
