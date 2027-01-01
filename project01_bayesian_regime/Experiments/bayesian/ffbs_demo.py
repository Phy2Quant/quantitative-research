import numpy as np

from quantresearch.statistics.likelihood import gaussian_pdf
from quantresearch.models.hmm import forward_algorithm
from quantresearch.bayesian.ffbs import sample_hidden_states


# --------------------------------------------------
# 1. Initial state probabilities
# --------------------------------------------------

initial_prior = np.array([
    0.60,  # Bullish
    0.25,  # Bearish
    0.15   # Neutral
])


# --------------------------------------------------
# 2. Transition matrix
# --------------------------------------------------

transition_matrix = np.array([
    [0.85, 0.05, 0.10],  # Bullish
    [0.05, 0.85, 0.10],  # Bearish
    [0.15, 0.15, 0.70]   # Neutral
])


# --------------------------------------------------
# 3. Gaussian emission parameters
# --------------------------------------------------

means = np.array([
    0.001,    # Bullish
   -0.001,    # Bearish
    0.000     # Neutral
])

variances = np.array([
    0.008**2,
    0.012**2,
    0.004**2
])


# --------------------------------------------------
# 4. Observed daily returns
# --------------------------------------------------

observations = np.array([
    0.005,
   -0.008,
    0.002,
    0.000,
    0.006,
   -0.004,
    0.001,
   -0.009,
    0.003,
    0.002
])


# --------------------------------------------------
# 5. Calculate emission likelihoods
# --------------------------------------------------

emission_likelihoods = np.column_stack([
    gaussian_pdf(
        observations,
        means[i],
        variances[i]
    )
    for i in range(3)
])

print("\nEmission likelihoods:")
print(emission_likelihoods)


# --------------------------------------------------
# 6. Forward filtering
# --------------------------------------------------

forward, log_likelihood, scales = forward_algorithm(
    initial_prior,
    transition_matrix,
    emission_likelihoods
)

print("\nFiltered state probabilities:")
print(forward)

print("\nLog likelihood:")
print(log_likelihood)


# --------------------------------------------------
# 7. Sample hidden states using FFBS
# --------------------------------------------------

rng = np.random.default_rng(42)

sampled_states = sample_hidden_states(
    forward,
    transition_matrix,
    rng
)


# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

state_names = {
    0: "Bullish",
    1: "Bearish",
    2: "Neutral"
}

print("\nSampled hidden states:")

for t, state in enumerate(sampled_states):

    print(
        f"Day {t + 1}: "
        f"Return = {observations[t]:.4f}, "
        f"State = {state_names[state]}"
    )
