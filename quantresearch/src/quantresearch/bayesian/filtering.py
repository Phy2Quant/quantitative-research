import numpy as np

from quantresearch.bayesian.posterior import (
    posterior_from_log_likelihoods,
)

from quantresearch.models.markov import (
    predict_next_state,
)

from quantresearch.statistics.likelihood import (
    gaussian_log_likelihood,
)


def bayesian_filter_step(
    previous_posterior,
    transition_matrix,
    observation,
    emission_parameters,
):
    """
    Perform one Bayesian filtering step.

    emission_parameters:
        Dictionary containing mean and variance for each state.
    """

    predicted = predict_next_state(
        previous_posterior,
        transition_matrix,
    )

    states = list(emission_parameters.keys())

    if len(states) != len(predicted):
        raise ValueError("Emission parameters must match the states")

    log_likelihoods = {}

    for i, state in enumerate(states):

        mean = emission_parameters[state]["mean"]
        variance = emission_parameters[state]["variance"]

        log_likelihoods[state] = gaussian_log_likelihood(
            [observation],
            mean,
            variance,
        )

    priors = dict(zip(states, predicted))

    posterior = posterior_from_log_likelihoods(
        log_likelihoods,
        priors,
    )

    return posterior
   
def bayesian_filter_sequence(
    observations,
    initial_prior,
    transition_matrix,
    emission_parameters,
):
    """
    Estimate hidden-state probabilities for a sequence
    of observations using recursive Bayesian filtering.
    """

    observations = np.asarray(observations, dtype=float)

    if observations.ndim != 1:
        raise ValueError("Observations must be one-dimensional")

    if not np.all(np.isfinite(observations)):
        raise ValueError("Observations must be finite")

    posterior = np.asarray(initial_prior, dtype=float)

    results = []

    for observation in observations:

        posterior_dict = bayesian_filter_step(
            previous_posterior=posterior,
            transition_matrix=transition_matrix,
            observation=observation,
            emission_parameters=emission_parameters,
        )

        posterior = np.array(
            list(posterior_dict.values())
        )

        results.append(posterior.copy())

    return np.asarray(results)
