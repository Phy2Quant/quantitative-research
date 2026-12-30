"""
Reusable prior distributions for Bayesian inference.

Currently implemented:
1. BetaPrior
2. DirichletPrior
"""

import numpy as np


class BetaPrior:
    """
    Beta distribution for an unknown probability parameter.

    Parameters
    ----------
    alpha : float
        First shape parameter (must be positive).
    beta : float
        Second shape parameter (must be positive).
    """

    def __init__(self, alpha: float, beta: float):

        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")

        if not np.isfinite(beta) or beta <= 0:
            raise ValueError("beta must be finite and positive")

        self.alpha = float(alpha)
        self.beta = float(beta)

    def mean(self) -> float:
        """Return the expected value of the Beta distribution."""

        return self.alpha / (self.alpha + self.beta)

    def variance(self) -> float:
        """Return the variance of the Beta distribution."""

        a = self.alpha
        b = self.beta

        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    def sample(self, size=None, random_state=None):
        """Generate random samples from the Beta distribution."""

        if isinstance(random_state, np.random.Generator):
            rng = random_state
        else:
            rng = np.random.default_rng(random_state)

        return rng.beta(
            self.alpha,
            self.beta,
            size=size
        )


class DirichletPrior:
    """
    Dirichlet distribution for a vector of probabilities.

    Parameters
    ----------
    alpha : array-like
        Concentration parameters. Every element must be positive.
    """

    def __init__(self, alpha):

        values = np.asarray(alpha, dtype=float)

        if values.ndim != 1:
            raise ValueError("alpha must be a one-dimensional array")

        if values.size < 2:
            raise ValueError("alpha must contain at least two elements")

        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("All alpha values must be finite and positive")

        self.alpha = values.copy()

    def mean(self):
        """Return the expected probability vector."""

        return self.alpha / np.sum(self.alpha)

    def covariance(self):
        """Return the covariance matrix."""

        alpha = self.alpha
        total = np.sum(alpha)

        covariance = -np.outer(alpha, alpha) / (
            total**2 * (total + 1)
        )

        diagonal = alpha * (total - alpha) / (
            total**2 * (total + 1)
        )

        np.fill_diagonal(covariance, diagonal)

        return covariance

    def sample(self, size=None, random_state=None):
        """Generate random probability vectors."""

        if isinstance(random_state, np.random.Generator):
            rng = random_state
        else:
            rng = np.random.default_rng(random_state)

        return rng.dirichlet(self.alpha, size=size)
