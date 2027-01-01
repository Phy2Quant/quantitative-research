import numpy as np

from quantresearch.data.synthetic import simulate_gaussian_hmm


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

states, returns = simulate_gaussian_hmm(
    1000,
    initial_prior,
    transition_matrix,
    emission_parameters,
    random_state=42,
)

print("First 10 hidden states:", states[:10])
print("First 10 returns:", returns[:10])

print("\nState frequencies:")

for state, name in enumerate(["Bullish", "Bearish", "Neutral"]):
    print(name, np.mean(states == state))
