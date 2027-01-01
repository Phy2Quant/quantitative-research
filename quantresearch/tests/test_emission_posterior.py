import numpy as np

from quantresearch.bayesian.emission_posterior import (
    normal_inverse_gamma_posterior,
)


def test_normal_inverse_gamma_posterior():

    observations = np.array([
        0.001,
        0.002,
        -0.001,
        0.003,
        0.000,
    ])

    result = normal_inverse_gamma_posterior(
        observations=observations,
        mu0=0.0,
        kappa0=1.0,
        a0=2.0,
        b0=0.0001,
    )

    assert result["kappa"] == 6.0
    assert result["a"] == 4.5

    assert np.isfinite(result["mu"])
    assert np.isfinite(result["b"])

    assert result["b"] > 0
