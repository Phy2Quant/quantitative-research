import numpy as np


def normal_inverse_gamma_posterior(
    observations,
    mu0,
    kappa0,
    a0,
    b0,
):
    """
    Calculate Normal-Inverse-Gamma posterior parameters.
    """

    x = np.asarray(observations, dtype=float)

    if x.ndim != 1:
        raise ValueError("Observations must be 1D")

    if not np.all(np.isfinite(x)):
        raise ValueError("Observations must be finite")

    if kappa0 <= 0 or a0 <= 0 or b0 <= 0:
        raise ValueError("Prior parameters must be positive")

    n = len(x)

    if n == 0:
        raise ValueError("At least one observation is required")

    x_mean = np.mean(x)

    kappa_n = kappa0 + n

    mu_n = (
        kappa0 * mu0 + n * x_mean
    ) / kappa_n

    a_n = a0 + n / 2

    b_n = (
        b0
        + 0.5 * np.sum((x - x_mean) ** 2)
        + (kappa0 * n * (x_mean - mu0) ** 2)
        / (2 * kappa_n)
    )

    return {
        "mu": mu_n,
        "kappa": kappa_n,
        "a": a_n,
        "b": b_n,
    }
