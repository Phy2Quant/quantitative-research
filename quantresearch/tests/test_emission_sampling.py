import numpy as np

from quantresearch.bayesian.emission_sampling import (
    sample_emission_parameters,
)


def test_sample_emission_parameters():

    observations = np.array([
        0.001, 0.002, -0.001,
        -0.002, 0.000, 0.003
    ])

    states = np.array([
        0, 0, 1, 1, 2, 2
    ])

    mu0 = np.array([0.001, -0.001, 0.0])
    kappa0 = np.array([1.0, 1.0, 1.0])
    a0 = np.array([2.0, 2.0, 2.0])
    b0 = np.array([0.0001, 0.0001, 0.0001])

    rng = np.random.default_rng(42)

    means, variances = sample_emission_parameters(
        observations,
        states,
        mu0,
        kappa0,
        a0,
        b0,
        rng,
    )

    assert means.shape == (3,)
    assert variances.shape == (3,)

    assert np.all(np.isfinite(means))
    assert np.all(np.isfinite(variances))
    assert np.all(variances > 0)
