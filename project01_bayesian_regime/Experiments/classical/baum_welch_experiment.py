import numpy as np

from quantresearch.data.synthetic import simulate_gaussian_hmm
from quantresearch.models.hmm import fit_gaussian_hmm


# True parameters
initial_prior = np.array([0.60, 0.25, 0.15])

transition_matrix = np.array([
    [0.85, 0.05, 0.10],
    [0.05, 0.85, 0.10],
    [0.15, 0.15, 0.70],
])

emission_parameters = {
    "Bullish": {"mean": 0.001, "variance": 0.008**2},
    "Bearish": {"mean": -0.001, "variance": 0.012**2},
    "Neutral": {"mean": 0.000, "variance": 0.004**2},
}

# Generate data
states, returns = simulate_gaussian_hmm(
    5000,
    initial_prior,
    transition_matrix,
    emission_parameters,
    random_state=42,
)

# Estimate parameters
result = fit_gaussian_hmm(
    returns,
    initial_prior=np.array([0.5, 0.3, 0.2]),
    transition_matrix=transition_matrix,
    means=np.array([0.0008, -0.0008, 0.0001]),
    variances=np.array([0.009**2, 0.011**2, 0.005**2]),
    max_iter=200,
    tol=1e-6,
)

print("True transition matrix:")
print(transition_matrix)

print("\nEstimated transition matrix:")
print(result["transition_matrix"])

print("\nTrue means:")
print([0.001, -0.001, 0.000])

print("\nEstimated means:")
print(result["means"])

print("\nTrue variances:")
print([0.008**2, 0.012**2, 0.004**2])

print("\nEstimated variances:")
print(result["variances"])

print("\nFinal log-likelihood:")
print(result["log_likelihood_history"][-1])
