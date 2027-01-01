import numpy as np

from quantresearch.models.bayesian_hmm import (
    fit_bayesian_gaussian_hmm,
)


def simulate_gaussian_hmm(
    n_observations,
    initial_prior,
    transition_matrix,
    means,
    variances,
    rng,
):
    """
    Generate a chronological sequence from a Gaussian HMM.

    State labels:
        0 = Bearish
        1 = Neutral
        2 = Bullish
    """

    n_states = len(means)

    states = np.zeros(n_observations, dtype=int)
    observations = np.zeros(n_observations)

    # Initial hidden state
    states[0] = rng.choice(n_states, p=initial_prior)

    # Initial observation
    observations[0] = rng.normal(
        loc=means[states[0]],
        scale=np.sqrt(variances[states[0]]),
    )

    # Subsequent hidden states and observations
    for t in range(1, n_observations):

        states[t] = rng.choice(
            n_states,
            p=transition_matrix[states[t - 1]],
        )

        observations[t] = rng.normal(
            loc=means[states[t]],
            scale=np.sqrt(variances[states[t]]),
        )

    return observations, states


def align_posterior_samples(results):
    """
    Align state labels by sorting emission means:
        Bearish < Neutral < Bullish
    """

    mean_samples = results["mean_samples"]
    variance_samples = results["variance_samples"]
    transition_samples = results["transition_samples"]
    initial_samples = results["initial_prior_samples"]
    state_samples = results["state_samples"]

    n_samples, n_states = mean_samples.shape

    aligned_means = np.zeros_like(mean_samples)
    aligned_variances = np.zeros_like(variance_samples)
    aligned_transitions = np.zeros_like(transition_samples)
    aligned_initial = np.zeros_like(initial_samples)
    aligned_states = np.zeros_like(state_samples)

    for s in range(n_samples):

        # Original state indices, sorted by emission mean
        order = np.argsort(mean_samples[s])

        aligned_means[s] = mean_samples[s, order]
        aligned_variances[s] = variance_samples[s, order]

        # Reorder both rows and columns of transition matrix
        aligned_transitions[s] = transition_samples[s][
            np.ix_(order, order)
        ]

        aligned_initial[s] = initial_samples[s, order]

        # Convert original state labels to aligned labels
        old_to_new = np.zeros(n_states, dtype=int)

        for new_label, old_label in enumerate(order):
            old_to_new[old_label] = new_label

        aligned_states[s] = old_to_new[state_samples[s]]

    return {
        "means": aligned_means,
        "variances": aligned_variances,
        "transitions": aligned_transitions,
        "initial_prior": aligned_initial,
        "states": aligned_states,
    }


def summarize_samples(samples, parameter_name):

    posterior_mean = np.mean(samples, axis=0)
    posterior_sd = np.std(samples, axis=0)

    lower = np.percentile(samples, 2.5, axis=0)
    upper = np.percentile(samples, 97.5, axis=0)

    print(f"\n{parameter_name}")
    print("-" * 65)

    print("Posterior mean:")
    print(posterior_mean)

    print("\nPosterior standard deviation:")
    print(posterior_sd)

    print("\n95% credible interval:")
    print("Lower:", lower)
    print("Upper:", upper)


def main():

    rng = np.random.default_rng(42)

    # --------------------------------------------------
    # 1. True parameters used to generate synthetic data
    # --------------------------------------------------

    true_initial_prior = np.array([
        0.25,   # Bearish
        0.15,   # Neutral
        0.60,   # Bullish
    ])

    true_transition_matrix = np.array([
        [0.85, 0.10, 0.05],
        [0.15, 0.70, 0.15],
        [0.05, 0.10, 0.85],
    ])

    true_means = np.array([
        -0.001,   # Bearish
         0.000,   # Neutral
         0.001,   # Bullish
    ])

    true_variances = np.array([
        0.012**2,
        0.004**2,
        0.008**2,
    ])

    n_observations = 3000

    # --------------------------------------------------
    # 2. Generate chronological synthetic observations
    # --------------------------------------------------

    observations, true_states = simulate_gaussian_hmm(
        n_observations=n_observations,
        initial_prior=true_initial_prior,
        transition_matrix=true_transition_matrix,
        means=true_means,
        variances=true_variances,
        rng=rng,
    )

    print("Synthetic data generated.")
    print("Number of observations:", len(observations))

    print("\nTrue state occupancy:")
    for i, name in enumerate(["Bearish", "Neutral", "Bullish"]):
        occupancy = np.mean(true_states == i)
        print(f"{name}: {occupancy:.4f}")

    # --------------------------------------------------
    # 3. Specify Bayesian priors
    # --------------------------------------------------

    initial_prior_alpha = np.array([
        2.5, 1.5, 6.0
    ])

    transition_prior = np.array([
        [8.5, 1.0, 0.5],
        [1.5, 7.0, 1.5],
        [0.5, 1.0, 8.5],
    ])

    emission_mu0 = np.array([
        -0.001, 0.0, 0.001
    ])

    emission_kappa0 = np.array([
        1.0, 1.0, 1.0
    ])

    emission_a0 = np.array([
        3.0, 3.0, 3.0
    ])

    emission_b0 = np.array([
        0.0001, 0.0001, 0.0001
    ])

    # --------------------------------------------------
    # 4. Run Bayesian Gaussian HMM
    # --------------------------------------------------

    results = fit_bayesian_gaussian_hmm(
        observations=observations,

        initial_prior=true_initial_prior,
        transition_matrix=true_transition_matrix,
        means=true_means,
        variances=true_variances,

        initial_prior_alpha=initial_prior_alpha,
        transition_prior=transition_prior,

        emission_mu0=emission_mu0,
        emission_kappa0=emission_kappa0,
        emission_a0=emission_a0,
        emission_b0=emission_b0,

        n_iter=3000,
        burn_in=1000,
        thin=4,

        random_state=123,
    )

    # --------------------------------------------------
    # 5. Align state labels
    # --------------------------------------------------

    aligned = align_posterior_samples(results)

    # --------------------------------------------------
    # 6. Compare true and estimated emission parameters
    # --------------------------------------------------

    print("\nTRUE EMISSION PARAMETERS")
    print("-" * 65)

    print("Means:", true_means)
    print("Variances:", true_variances)

    summarize_samples(
        aligned["means"],
        "POSTERIOR EMISSION MEANS",
    )

    summarize_samples(
        aligned["variances"],
        "POSTERIOR EMISSION VARIANCES",
    )

    # --------------------------------------------------
    # 7. Compare transition matrices
    # --------------------------------------------------

    posterior_transition_mean = np.mean(
        aligned["transitions"],
        axis=0,
    )

    print("\nTRUE TRANSITION MATRIX")
    print(true_transition_matrix)

    print("\nPOSTERIOR MEAN TRANSITION MATRIX")
    print(posterior_transition_mean)
    
    summarize_samples( aligned["transitions"], "POSTERIOR TRANSITION PROBABILITIES")

    # --------------------------------------------------
    # 8. Posterior regime occupancy
    # --------------------------------------------------

    posterior_occupancy = np.array([ np.mean(aligned["states"] == i) for i in range(3)])

    print("\nPOSTERIOR MEAN REGIME OCCUPANCY")

    for i, name in enumerate(["Bearish", "Neutral", "Bullish"]):
        print(f"{name}: {posterior_occupancy[i]:.4f}")

if __name__ == "__main__":
    main()
