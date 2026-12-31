import numpy as np

from quantresearch.models.markov import validate_transition_matrix


def simulate_gaussian_hmm(
    n_observations,
    initial_prior,
    transition_matrix,
    emission_parameters,
    random_state=None,
):
    """Generate synthetic observations and hidden states."""

    rng = np.random.default_rng(random_state)

    matrix = validate_transition_matrix(transition_matrix)
    initial_prior = np.asarray(initial_prior, dtype=float)

    if n_observations <= 0:
        raise ValueError("n_observations must be positive")

    n_states = matrix.shape[0]

    if initial_prior.shape != (n_states,):
        raise ValueError("Initial prior has incorrect dimensions")

    if np.any(initial_prior < 0) or not np.isclose(
        initial_prior.sum(), 1.0
    ):
        raise ValueError("Initial prior must sum to one")

    if len(emission_parameters) != n_states:
        raise ValueError("Emission parameters must match states")

    states = np.zeros(n_observations, dtype=int)
    observations = np.zeros(n_observations)

    states[0] = rng.choice(n_states, p=initial_prior)

    for t in range(1, n_observations):
        states[t] = rng.choice(
            n_states,
            p=matrix[states[t - 1]],
        )

    for t, state in enumerate(states):
        parameters = list(emission_parameters.values())[state]

        observations[t] = rng.normal(
            parameters["mean"],
            np.sqrt(parameters["variance"]),
        )

    return states, observations
