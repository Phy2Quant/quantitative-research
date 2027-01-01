import numpy as np

from quantresearch.models.bayesian_hmm import (
    fit_bayesian_gaussian_hmm,
)


def test_fit_bayesian_gaussian_hmm():

    rng = np.random.default_rng(42)

    observations = np.concatenate([
        rng.normal(0.001, 0.008, 100),
        rng.normal(-0.001, 0.012, 100),
        rng.normal(0.0, 0.004, 100),
    ])

    result = fit_bayesian_gaussian_hmm(
        observations=observations,

        initial_prior=np.array([0.60, 0.25, 0.15]),

        transition_matrix=np.array([
            [0.85, 0.05, 0.10],
            [0.05, 0.85, 0.10],
            [0.15, 0.15, 0.70],
        ]),

        means=np.array([0.001, -0.001, 0.0]),

        variances=np.array([
            0.008**2,
            0.012**2,
            0.004**2,
        ]),

        initial_prior_alpha=np.array([6, 2.5, 1.5]),

        transition_prior=np.array([
            [8.5, 0.5, 1.0],
            [0.5, 8.5, 1.0],
            [1.5, 1.5, 7.0],
        ]),

        emission_mu0=np.array([0.001, -0.001, 0.0]),

        emission_kappa0=np.array([1.0, 1.0, 1.0]),

        emission_a0=np.array([3.0, 3.0, 3.0]),

        emission_b0=np.array([
            0.0001, 0.0001, 0.0001
        ]),

        n_iter=50,
        burn_in=10,
        thin=2,
        random_state=42,
    )

    assert result["initial_prior_samples"].shape == (20, 3)

    assert result["transition_samples"].shape == (20, 3, 3)

    assert result["mean_samples"].shape == (20, 3)

    assert result["variance_samples"].shape == (20, 3)

    assert result["state_samples"].shape == (20, 300)

    assert np.all(result["variance_samples"] > 0)

    np.testing.assert_allclose(
        result["transition_samples"].sum(axis=2),
        1.0,
    )

    np.testing.assert_allclose(
        result["initial_prior_samples"].sum(axis=1),
        1.0,
    )
