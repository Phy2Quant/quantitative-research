import numpy as np


def sample_transition_matrix(
    states,
    transition_prior,
    rng=None,
):
    """
    Sample an HMM transition matrix from its
    Dirichlet posterior.
    """

    states = np.asarray(states)
    prior = np.asarray(transition_prior, dtype=float)

    if states.ndim != 1 or len(states) < 2:
        raise ValueError("States must be a 1D sequence of length >= 2")

    if not np.issubdtype(states.dtype, np.integer):
        raise ValueError("States must contain integers")

    if prior.ndim != 2 or prior.shape[0] != prior.shape[1]:
        raise ValueError("Transition prior must be a square matrix")

    k = prior.shape[0]

    if np.any(states < 0) or np.any(states >= k):
        raise ValueError("Invalid state labels")

    if not np.all(np.isfinite(prior)) or np.any(prior <= 0):
        raise ValueError("Dirichlet prior parameters must be positive and finite")

    if rng is None:
        rng = np.random.default_rng()

    # Count transitions between states
    counts = np.zeros((k, k), dtype=int)

    for t in range(len(states) - 1):
        current_state = states[t]
        next_state = states[t + 1]

        counts[current_state, next_state] += 1

    # Sample each transition-matrix row
    transition_matrix = np.zeros((k, k))

    for i in range(k):

        posterior_parameters = prior[i] + counts[i]

        transition_matrix[i] = rng.dirichlet(
            posterior_parameters
        )

    return transition_matrix
