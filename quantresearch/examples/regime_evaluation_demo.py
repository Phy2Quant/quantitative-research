import numpy as np

from quantresearch.data.synthetic import simulate_gaussian_hmm
from quantresearch.bayesian.filtering import bayesian_filter_sequence
from quantresearch.evaluation.regime_metrics import (
    regime_accuracy,
    confusion_matrix,
    brier_score,
)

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

# Generate synthetic market data
actual_states, returns = simulate_gaussian_hmm(
    2000,
    initial_prior,
    transition_matrix,
    emission_parameters,
    random_state=42,
)

# Estimate hidden market regimes
posterior = bayesian_filter_sequence(
    returns,
    initial_prior,
    transition_matrix,
    emission_parameters,
)

# Evaluate classification accuracy
accuracy = regime_accuracy(actual_states, posterior)

print("Classification accuracy:", accuracy)

predicted_states = np.argmax(posterior, axis=1)

cm = confusion_matrix(
    actual_states,
    predicted_states,
)

score = brier_score(
    actual_states,
    posterior,
)

print("\nConfusion Matrix:")
print(cm)

print("\nBrier Score:", score)

print("\nFirst 10 observations:")

for t in range(10):
    print(
        f"Day {t+1}: "
        f"Actual={actual_states[t]}, "
        f"Estimated={np.argmax(posterior[t])}, "
        f"Posterior={np.round(posterior[t], 3)}"
    )
