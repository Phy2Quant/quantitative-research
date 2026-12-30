import numpy as np


def posterior_from_log_likelihoods(
    log_likelihoods: dict[str, float],
    priors: dict[str, float],
) -> dict[str, float]:
    """Compute discrete posterior state probabilities from log-likelihoods.

    The keys in both dictionaries must match. Prior probabilities must be
    non-negative and sum to one. Log-likelihoods may be any finite values.

    This is a general Bayes update utility; it does not assume a particular
    market or define bullish/bearish labels.
    """
    if not log_likelihoods:
        raise ValueError("at least one state is required")
    if set(log_likelihoods) != set(priors):
        raise ValueError("log_likelihoods and priors must have identical keys")

    prior_values = np.asarray(list(priors.values()), dtype=float)
    if not np.all(np.isfinite(prior_values)):
        raise ValueError("prior probabilities must be finite")
    if np.any(prior_values < 0):
        raise ValueError("prior probabilities cannot be negative")
    if not np.isclose(prior_values.sum(), 1.0):
        raise ValueError("prior probabilities must sum to one")
    if np.any(prior_values == 0):
        # A zero prior assigns zero posterior probability to that state.
        pass

    log_weights = []
    states = list(log_likelihoods)

    for state in states:
        likelihood_value = float(log_likelihoods[state])
        if not np.isfinite(likelihood_value):
            raise ValueError("log-likelihoods must be finite")
        prior = float(priors[state])
        log_weights.append(
            -np.inf if prior == 0 else np.log(prior) + likelihood_value
        )

    log_weights = np.asarray(log_weights)
    max_log_weight = np.max(log_weights)
    if not np.isfinite(max_log_weight):
        raise ValueError("all states have zero prior probability")

    weights = np.exp(log_weights - max_log_weight)
    probabilities = weights / weights.sum()

    return {
        state: float(probability)
        for state, probability in zip(states, probabilities)
    }
