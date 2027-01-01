import numpy as np
from itertools import permutations

from quantresearch.models.hmm import (
    fit_gaussian_hmm,
    forward_algorithm,
    backward_algorithm,
    state_posterior,
)
from quantresearch.statistics.likelihood import gaussian_pdf


# --------------------------------------------------
# 1. Generate synthetic HMM data
# --------------------------------------------------

rng = np.random.default_rng(42)

n = 5000
k = 3

true_prior = np.array([0.60, 0.25, 0.15])

true_transition = np.array([
    [0.85, 0.05, 0.10],
    [0.05, 0.85, 0.10],
    [0.15, 0.15, 0.70],
])

true_means = np.array([0.001, -0.001, 0.0])

true_variances = np.array([
    0.008**2,
    0.012**2,
    0.004**2,
])

# Generate hidden states
states = np.zeros(n, dtype=int)

states[0] = rng.choice(k, p=true_prior)

for t in range(1, n):
    states[t] = rng.choice(
        k,
        p=true_transition[states[t - 1]],
    )

# Generate observations conditional on hidden states
observations = rng.normal(
    loc=true_means[states],
    scale=np.sqrt(true_variances[states]),
)


# --------------------------------------------------
# 2. Fit Gaussian HMM using Baum-Welch
# --------------------------------------------------

result = fit_gaussian_hmm(
    observations,
    initial_prior=np.array([0.5, 0.3, 0.2]),
    transition_matrix=np.array([
        [0.60, 0.20, 0.20],
        [0.20, 0.60, 0.20],
        [0.20, 0.20, 0.60],
    ]),
    means=np.array([0.0005, -0.0005, 0.0]),
    variances=np.array([
        0.008**2,
        0.012**2,
        0.004**2,
    ]),
    max_iter=100,
)

estimated_prior = result["initial_prior"]
estimated_transition = result["transition_matrix"]
estimated_means = result["means"]
estimated_variances = result["variances"]

print("\nEstimated means:")
print(estimated_means)

print("\nEstimated transition matrix:")
print(estimated_transition)


# --------------------------------------------------
# 3. Calculate hidden-state probabilities
#    using estimated parameters
# --------------------------------------------------

likelihoods = np.column_stack([
    gaussian_pdf(
        observations,
        estimated_means[i],
        estimated_variances[i],
    )
    for i in range(k)
])

forward, log_likelihood, scales = forward_algorithm(
    estimated_prior,
    estimated_transition,
    likelihoods,
)

backward = backward_algorithm(
    estimated_transition,
    likelihoods,
    scales,
)

# Smoothed posterior probabilities
probabilities = state_posterior(forward, backward)


# --------------------------------------------------
# 4. Align estimated state labels
# --------------------------------------------------

# Hidden-state labels can switch during HMM estimation.
# Match estimated states to true states by their means.
# This alignment is only for synthetic-data evaluation.

best_permutation = min(
    permutations(range(k)),
    key=lambda p: np.sum(
        (estimated_means[list(p)] - true_means) ** 2
    ),
)

probabilities = probabilities[:, best_permutation]


# --------------------------------------------------
# 5. Classification accuracy
# --------------------------------------------------

predicted_states = np.argmax(probabilities, axis=1)

accuracy = np.mean(predicted_states == states)

print("\nClassification accuracy:")
print(accuracy)


# --------------------------------------------------
# 6. Confusion matrix
# --------------------------------------------------

confusion = np.zeros((k, k), dtype=int)

np.add.at(
    confusion,
    (states, predicted_states),
    1,
)

print("\nConfusion matrix:")
print(confusion)

print("\nRows = Actual states")
print("Columns = Predicted states")


# --------------------------------------------------
# 7. Multiclass Brier score
# --------------------------------------------------

one_hot = np.eye(k)[states]

brier = np.mean(
    np.sum((probabilities - one_hot) ** 2, axis=1)
)

print("\nBrier score:")
print(brier)


# --------------------------------------------------
# 8. Summary
# --------------------------------------------------

print("\nEvaluation summary")
print("------------------")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Brier score: {brier:.6f}")
print(f"Log-likelihood: {log_likelihood:.4f}")
