import numpy as np

from quantresearch.data.synthetic import simulate_gaussian_hmm
from quantresearch.models.hmm import fit_gaussian_hmm


true_prior = np.array([0.60, 0.25, 0.15])

true_transition = np.array([
    [0.85, 0.05, 0.10],
    [0.05, 0.85, 0.10],
    [0.15, 0.15, 0.70],
])

emissions = {
    "Bullish": {"mean": 0.001, "variance": 0.008**2},
    "Bearish": {"mean": -0.001, "variance": 0.012**2},
    "Neutral": {"mean": 0.000, "variance": 0.004**2},
}

initial_transition = np.array([
    [0.60, 0.20, 0.20],
    [0.20, 0.60, 0.20],
    [0.20, 0.20, 0.60],
])

results = []

for seed in range(20):

    states, returns = simulate_gaussian_hmm(
        5000,
        true_prior,
        true_transition,
        emissions,
        random_state=seed,
    )

    result = fit_gaussian_hmm(
        returns,
        initial_prior=true_prior,
        transition_matrix=initial_transition,
        means=np.array([0.0005, -0.0005, 0.0002]),
        variances=np.array([0.009**2, 0.011**2, 0.005**2]),
        max_iter=200,
        tol=1e-6,
    )

    results.append(result)

estimated_means = np.array([r["means"] for r in results])
estimated_variances = np.array([r["variances"] for r in results])
estimated_transitions = np.array([
    r["transition_matrix"] for r in results
])

print("Mean estimated Gaussian means:")
print(estimated_means.mean(axis=0))

print("\nStandard deviation of estimated means:")
print(estimated_means.std(axis=0))

print("\nMean estimated variances:")
print(estimated_variances.mean(axis=0))

print("\nMean estimated transition matrix:")
print(estimated_transitions.mean(axis=0))

print("\nStandard deviation of transition estimates:")
print(estimated_transitions.std(axis=0))
