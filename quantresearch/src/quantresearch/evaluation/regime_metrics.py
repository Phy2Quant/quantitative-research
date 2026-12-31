import numpy as np


def regime_accuracy(actual_states, posterior_probabilities):
    """
    Calculate regime classification accuracy.

    Rows of posterior_probabilities represent observations.
    Columns represent market states.
    """

    actual_states = np.asarray(actual_states)
    probabilities = np.asarray(posterior_probabilities)

    if probabilities.ndim != 2:
        raise ValueError("Posterior probabilities must be a 2D array")

    if len(actual_states) != len(probabilities):
        raise ValueError("Input lengths must match")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Probabilities must be finite")

    if np.any(probabilities < 0):
        raise ValueError("Probabilities cannot be negative")

    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("Each probability row must sum to one")

    predicted_states = np.argmax(probabilities, axis=1)

    return np.mean(predicted_states == actual_states)
