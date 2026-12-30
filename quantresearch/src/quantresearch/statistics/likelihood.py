import numpy as np


def gaussian_pdf(x, mean: float, variance: float):
    """Evaluate a Gaussian probability density.

    Parameters
    ----------
    x:
        Scalar or array-like observation(s).
    mean:
        Distribution mean.
    variance:
        Strictly positive distribution variance.

    Returns
    -------
    float or numpy.ndarray
        Density value(s). A density is not itself a probability and may
        exceed one.
    """
    if variance <= 0:
        raise ValueError("variance must be positive")

    x_array = np.asarray(x)
    density = np.exp(
        -0.5 * (x_array - mean) ** 2 / variance
    ) / np.sqrt(2.0 * np.pi * variance)

    return float(density) if density.ndim == 0 else density


def gaussian_log_likelihood(data, mean: float, variance: float) -> float:
    """Return the Gaussian log-likelihood for conditionally independent data.

    This function assumes every observation is generated from the same
    Gaussian distribution with the supplied mean and variance.
    """
    if variance <= 0:
        raise ValueError("variance must be positive")

    values = np.asarray(data, dtype=float)
    if values.size == 0:
        raise ValueError("data must contain at least one observation")
    if not np.all(np.isfinite(values)):
        raise ValueError("data must contain only finite values")

    n = values.size
    return float(
        -0.5 * n * np.log(2.0 * np.pi)
        -0.5 * n * np.log(variance)
        -np.sum((values - mean) ** 2) / (2.0 * variance)
    )
