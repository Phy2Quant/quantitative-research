import numpy as np

from quantresearch.bayesian.emission_posterior import (
    normal_inverse_gamma_posterior,
)


def sample_emission_parameters(
    observations,
    states,
    mu0,
    kappa0,
    a0,
    b0,
    rng=None,
):
    """
    Sample Gaussian emission means and variances
    for all hidden states using NIG posteriors.
    """

    observations = np.asarray(observations, dtype=float)
    states = np.asarray(states)

    mu0 = np.asarray(mu0, dtype=float)
    kappa0 = np.asarray(kappa0, dtype=float)
    a0 = np.asarray(a0, dtype=float)
    b0 = np.asarray(b0, dtype=float)

    if observations.ndim != 1 or states.shape != observations.shape:
        raise ValueError("Observations and states must be matching 1D arrays")

    if not np.all(np.isfinite(observations)):
        raise ValueError("Observations must be finite")

    if not np.issubdtype(states.dtype, np.integer):
        raise ValueError("States must contain integers")

    k = len(mu0)

    if k == 0 or any(
        x.shape != (k,) for x in [kappa0, a0, b0]
    ):
        raise ValueError("Prior parameters must have matching dimensions")

    if not all(np.all(np.isfinite(x)) for x in [mu0, kappa0, a0, b0]):
        raise ValueError("Prior parameters must be finite")

    if np.any(kappa0 <= 0) or np.any(a0 <= 0) or np.any(b0 <= 0):
        raise ValueError("Prior scale and shape parameters must be positive")

    if np.any(states < 0) or np.any(states >= k):
        raise ValueError("Invalid state labels")

    if rng is None:
        rng = np.random.default_rng()

    means = np.zeros(k)
    variances = np.zeros(k)

    for i in range(k):

        # Select observations belonging to state i
        state_observations = observations[states == i]

        # Calculate NIG posterior parameters
        posterior = normal_inverse_gamma_posterior(
            observations=state_observations,
            mu0=mu0[i],
            kappa0=kappa0[i],
            a0=a0[i],
            b0=b0[i],
        ) if len(state_observations) > 0 else {
            "mu": mu0[i],
            "kappa": kappa0[i],
            "a": a0[i],
            "b": b0[i],
        }

        # Sample variance from Inverse-Gamma
        gamma_sample = rng.gamma(
            shape=posterior["a"],
            scale=1.0 / posterior["b"],
        )

        variances[i] = 1.0 / gamma_sample

        # Sample mean conditional on sampled variance
        means[i] = rng.normal(
            loc=posterior["mu"],
            scale=np.sqrt(
                variances[i] / posterior["kappa"]
            ),
        )

    return means, variances
