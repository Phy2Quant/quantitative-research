import numpy as np
from quantresearch.statistics.likelihood import gaussian_pdf

def forward_algorithm_0ld(observations, initial_prior, transition_matrix,
                      emission_likelihoods):

    observations = np.asarray(observations, dtype=float)
    prior = np.asarray(initial_prior, dtype=float)
    matrix = np.asarray(transition_matrix, dtype=float)
    likelihoods = np.asarray(emission_likelihoods, dtype=float)
    #emission_likelihoods[t, s] represents the likelihood of observation \(X_t\) under state \(s\).
    n = len(observations)
    k = len(prior)

    alpha = np.zeros((n, k))

    alpha[0] = prior * likelihoods[0]
    alpha[0] /= alpha[0].sum()

    for t in range(1, n):
        alpha[t] = (alpha[t - 1] @ matrix) * likelihoods[t]
        alpha[t] /= alpha[t].sum()

    return alpha
    
    



def forward_algorithm(initial_prior, transition_matrix,
                      emission_likelihoods):

    prior = np.asarray(initial_prior, dtype=float)
    matrix = np.asarray(transition_matrix, dtype=float)
    likelihoods = np.asarray(emission_likelihoods, dtype=float)

    if likelihoods.ndim != 2 or likelihoods.shape[0] == 0:
        raise ValueError("Emission likelihoods must be a non-empty 2D array")

    n, k = likelihoods.shape

    if prior.shape != (k,) or matrix.shape != (k, k):
        raise ValueError("Incompatible dimensions")

    if (not np.all(np.isfinite(prior))
            or not np.all(np.isfinite(matrix))
            or not np.all(np.isfinite(likelihoods))):
        raise ValueError("Inputs must be finite")

    if np.any(prior < 0) or not np.isclose(prior.sum(), 1):
        raise ValueError("Invalid initial probabilities")

    if np.any(matrix < 0) or not np.allclose(matrix.sum(axis=1), 1):
        raise ValueError("Invalid transition matrix")

    if np.any(likelihoods < 0):
        raise ValueError("Likelihoods cannot be negative")

    alpha = np.zeros((n, k))
    scales = np.zeros(n)

    # Initialisation
    alpha[0] = prior * likelihoods[0]
    scales[0] = alpha[0].sum()

    if scales[0] <= 0:
        raise ValueError("Zero observation likelihood")

    alpha[0] /= scales[0]

    # Recursion
    for t in range(1, n):

        alpha[t] = (alpha[t - 1] @ matrix) * likelihoods[t]

        scales[t] = alpha[t].sum()

        if scales[t] <= 0:
            raise ValueError("Zero observation likelihood")

        alpha[t] /= scales[t]

    log_likelihood = np.sum(np.log(scales))

    return alpha, log_likelihood, scales
    
def backward_algorithm(transition_matrix, emission_likelihoods, scales):

    matrix = np.asarray(transition_matrix, dtype=float)
    likelihoods = np.asarray(emission_likelihoods, dtype=float)
    scales = np.asarray(scales, dtype=float)

    n, k = likelihoods.shape

    if matrix.shape != (k, k):
        raise ValueError("Invalid transition matrix dimensions")

    if scales.shape != (n,):
        raise ValueError("Invalid scaling factor dimensions")

    if (not np.all(np.isfinite(matrix))
            or not np.all(np.isfinite(likelihoods))
            or not np.all(np.isfinite(scales))):
        raise ValueError("Inputs must be finite")

    if (np.any(matrix < 0)
            or not np.allclose(matrix.sum(axis=1), 1)):
        raise ValueError("Invalid transition matrix")

    if np.any(likelihoods < 0) or np.any(scales <= 0):
        raise ValueError("Invalid likelihoods or scaling factors")

    beta = np.zeros((n, k))

    # Initialisation
    beta[-1] = 1.0

    # Backward recursion
    for t in range(n - 2, -1, -1):

        beta[t] = matrix @ (
            likelihoods[t + 1] * beta[t + 1]
        )

        beta[t] /= scales[t + 1]

    return beta
    
def state_posterior(forward, backward):

    forward = np.asarray(forward, dtype=float)
    backward = np.asarray(backward, dtype=float)

    if forward.shape != backward.shape or forward.ndim != 2:
        raise ValueError("Forward and backward arrays must have matching 2D shapes")

    if not np.all(np.isfinite(forward)) or not np.all(np.isfinite(backward)):
        raise ValueError("Inputs must be finite")

    if np.any(forward < 0) or np.any(backward < 0):
        raise ValueError("Inputs cannot be negative")

    posterior = forward * backward
    normalisation = posterior.sum(axis=1, keepdims=True)

    if np.any(normalisation <= 0):
        raise ValueError("Cannot normalise zero probabilities")

    return posterior / normalisation
    
def transition_posterior(
    forward,
    backward,
    transition_matrix,
    emission_likelihoods,
    scales,
):
    """Calculate posterior probabilities of state transitions."""

    n, k = forward.shape
    xi = np.zeros((n - 1, k, k))

    for t in range(n - 1):

        xi[t] = (
            forward[t, :, None]
            * transition_matrix
            * (emission_likelihoods[t + 1] * backward[t + 1])[None, :]
        ) / scales[t + 1]

    return xi
    
def maximization_step(observations, gamma, xi):

    observations = np.asarray(observations, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    xi = np.asarray(xi, dtype=float)

    n, k = gamma.shape

    if observations.shape != (n,):
        raise ValueError("Invalid observation dimensions")

    if xi.shape != (n - 1, k, k):
        raise ValueError("Invalid transition posterior dimensions")

    weights = gamma.sum(axis=0)

    if np.any(weights <= 0):
        raise ValueError("A state has zero expected occupancy")

    initial_prior = gamma[0].copy()

    transition_matrix = xi.sum(axis=0) / gamma[:-1].sum(axis=0)[:, None]

    means = (gamma * observations[:, None]).sum(axis=0) / weights

    variances = (
        gamma * (observations[:, None] - means) ** 2
    ).sum(axis=0) / weights

    return initial_prior, transition_matrix, means, variances
    
def fit_gaussian_hmm(
    observations,
    initial_prior,
    transition_matrix,
    means,
    variances,
    max_iter=100,
    tol=1e-5,
    variance_floor=1e-8,
):
    """Estimate Gaussian HMM parameters using Baum-Welch."""

    observations = np.asarray(observations, dtype=float)
    prior = np.asarray(initial_prior, dtype=float).copy()
    matrix = np.asarray(transition_matrix, dtype=float).copy()
    means = np.asarray(means, dtype=float).copy()
    variances = np.asarray(variances, dtype=float).copy()

    if observations.ndim != 1 or observations.size == 0:
        raise ValueError("Observations must be a non-empty 1D array")

    if not np.all(np.isfinite(observations)):
        raise ValueError("Observations must be finite")

    if max_iter <= 0 or tol <= 0 or variance_floor <= 0:
        raise ValueError("Invalid training parameters")

    k = len(prior)

    if matrix.shape != (k, k):
        raise ValueError("Invalid transition matrix")

    if means.shape != (k,) or variances.shape != (k,):
        raise ValueError("Invalid emission parameter dimensions")

    if np.any(variances <= 0):
        raise ValueError("Variances must be positive")

    log_likelihood_history = []

    for _ in range(max_iter):

        # Calculate Gaussian emission likelihoods
        likelihoods = np.column_stack([
            gaussian_pdf(observations, means[i], variances[i])
            for i in range(k)
        ])

        # E-step: Forward and backward algorithms
        alpha, log_likelihood, scales = forward_algorithm(
            prior, matrix, likelihoods
        )

        beta = backward_algorithm(matrix, likelihoods, scales)

        gamma = state_posterior(alpha, beta)

        xi = transition_posterior(
            alpha, beta, matrix, likelihoods, scales
        )

        # M-step: Update parameters
        prior, matrix, means, variances = maximization_step(
            observations, gamma, xi
        )

        variances = np.maximum(variances, variance_floor)

        log_likelihood_history.append(log_likelihood)

        if len(log_likelihood_history) > 1:
            change = abs(
                log_likelihood_history[-1]
                - log_likelihood_history[-2]
            )

            if change < tol:
                break

    return {
        "initial_prior": prior,
        "transition_matrix": matrix,
        "means": means,
        "variances": variances,
        "log_likelihood_history": log_likelihood_history,
    }
