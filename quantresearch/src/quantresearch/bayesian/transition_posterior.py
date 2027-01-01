import numpy as np


def transition_dirichlet_posterior(prior, transition_counts):
    """
    Calculate Dirichlet posterior parameters for one
    row of an HMM transition matrix.
    """

    prior = np.asarray(prior, dtype=float)
    counts = np.asarray(transition_counts, dtype=float)

    if prior.ndim != 1 or counts.shape != prior.shape:
        raise ValueError("Prior and counts must be matching 1D arrays")

    if not np.all(np.isfinite(prior)) or not np.all(np.isfinite(counts)):
        raise ValueError("Inputs must be finite")

    if np.any(prior <= 0):
        raise ValueError("Prior parameters must be positive")

    if np.any(counts < 0):
        raise ValueError("Transition counts cannot be negative")

    posterior = prior + counts

    return posterior
