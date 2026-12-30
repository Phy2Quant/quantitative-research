import numpy as np


def validate_transition_matrix(matrix):
    """Validate a row-stochastic transition matrix."""

    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Transition matrix must be square")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix must contain finite values")

    if np.any(matrix < 0):
        raise ValueError("Transition probabilities cannot be negative")

    if not np.allclose(matrix.sum(axis=1), 1.0):
        raise ValueError("Each row must sum to one")

    return matrix


def predict_next_state(prior, transition_matrix):
    """Calculate next-period state probabilities."""

    prior = np.asarray(prior, dtype=float)
    matrix = validate_transition_matrix(transition_matrix)

    if prior.ndim != 1 or len(prior) != matrix.shape[0]:
        raise ValueError("Prior must match the number of states")

    if not np.all(np.isfinite(prior)) or np.any(prior < 0):
        raise ValueError("Prior must contain finite non-negative values")

    if not np.isclose(prior.sum(), 1.0):
        raise ValueError("Prior probabilities must sum to one")

    return prior @ matrix
