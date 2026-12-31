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

    predicted_states = np.argmax(probabilities, axis=1) #finds the index of the highest probability across each row of a 2D array
    #actual_states    = np.array([0, 0, 1, 2, 1])
    #predicted_states = np.array([0, 1, 1, 2, 0])
    # mean(predicted_states == actual_states) is 0.6 because 3 out of 5 is correct in array([ True, False,  True,  True, False])
    return np.mean(predicted_states == actual_states)
    
def confusion_matrix(actual_states, predicted_states, n_states=3):
    """Calculate a confusion matrix."""

    actual = np.asarray(actual_states, dtype=int)
    predicted = np.asarray(predicted_states, dtype=int)

    if actual.shape != predicted.shape or actual.ndim != 1:
        raise ValueError("State arrays must be matching 1D arrays")

    if actual.size == 0:
        raise ValueError("State arrays cannot be empty")

    if (
        np.any(actual < 0)
        or np.any(actual >= n_states)
        or np.any(predicted < 0)
        or np.any(predicted >= n_states)
    ):
        raise ValueError("State labels outside valid range")

    matrix = np.zeros((n_states, n_states), dtype=int)

    np.add.at(matrix, (actual, predicted), 1)

    return matrix
    
def brier_score(actual_states, probabilities):
    """Calculate multiclass Brier score."""

    actual = np.asarray(actual_states, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    if probabilities.ndim != 2:
        raise ValueError("Probabilities must be a 2D array")

    if len(actual) != len(probabilities):
        raise ValueError("Input lengths must match")

    if actual.size == 0:
        raise ValueError("Inputs cannot be empty")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Probabilities must be finite")

    if np.any(probabilities < 0):
        raise ValueError("Probabilities cannot be negative")

    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("Probability rows must sum to one")

    n_states = probabilities.shape[1]

    if np.any(actual < 0) or np.any(actual >= n_states):
        raise ValueError("Invalid actual state labels")

    actual_one_hot = np.eye(n_states)[actual]

    return np.mean(np.sum(
        (probabilities - actual_one_hot) ** 2,
        axis=1
    ))
