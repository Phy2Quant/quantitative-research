import numpy as np

from quantresearch.bayesian.transition_posterior import (
    transition_dirichlet_posterior,
)


def test_transition_dirichlet_posterior():

    prior = np.array([6, 2, 2])

    counts = np.array([40, 10, 20])

    posterior = transition_dirichlet_posterior(
        prior,
        counts,
    )

    expected = np.array([46, 12, 22])

    np.testing.assert_allclose(posterior, expected)
