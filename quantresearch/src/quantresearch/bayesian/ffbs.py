import numpy as np


def sample_hidden_states(forward, transition_matrix, rng=None):
    """
    Sample a complete hidden-state sequence using FFBS.

    Parameters
    ----------
    forward : ndarray, shape (T, K)
        Filtered state probabilities.
    transition_matrix : ndarray, shape (K, K)
        HMM transition matrix.
    rng : numpy.random.Generator, optional
        Random number generator.

    Returns
    -------
    states : ndarray, shape (T,)
        Sampled hidden-state sequence.
    """

    alpha = np.asarray(forward, dtype=float)
    matrix = np.asarray(transition_matrix, dtype=float)

    if alpha.ndim != 2 or alpha.shape[0] == 0:
        raise ValueError("Forward probabilities must be non-empty 2D")

    n, k = alpha.shape

    if matrix.shape != (k, k):
        raise ValueError("Invalid transition matrix dimensions")

    if not np.all(np.isfinite(alpha)) or not np.all(np.isfinite(matrix)):
        raise ValueError("Inputs must be finite")

    if np.any(alpha < 0):
        raise ValueError("Forward probabilities cannot be negative")

    if not np.allclose(alpha.sum(axis=1), 1.0):
        raise ValueError("Forward probabilities must sum to one")

    if np.any(matrix < 0) or not np.allclose(
        matrix.sum(axis=1), 1.0
    ):
        raise ValueError("Invalid transition matrix")

    if rng is None:
        rng = np.random.default_rng()

    states = np.zeros(n, dtype=int)

    # Step 1: Sample the final hidden state
    states[-1] = rng.choice(k, p=alpha[-1])

    # Step 2: Sample preceding states backwards
    for t in range(n - 2, -1, -1):

        next_state = states[t + 1]

        probabilities = (
            alpha[t] * matrix[:, next_state]
        )

        total = probabilities.sum()

        if total <= 0:
            raise ValueError("Invalid backward sampling probabilities")

        probabilities /= total

        states[t] = rng.choice(k, p=probabilities)

    return states
