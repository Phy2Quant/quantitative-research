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
