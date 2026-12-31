import numpy as np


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
    
    
import numpy as np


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

    return alpha, log_likelihood
