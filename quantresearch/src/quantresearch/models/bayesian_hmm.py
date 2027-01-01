import numpy as np

from quantresearch.statistics.likelihood import gaussian_pdf

from quantresearch.models.hmm import forward_algorithm

from quantresearch.bayesian.ffbs import sample_hidden_states

from quantresearch.bayesian.transition_sampling import (
    sample_transition_matrix,
)

from quantresearch.bayesian.emission_sampling import (
    sample_emission_parameters,
)


def fit_bayesian_gaussian_hmm(
    observations,
    initial_prior,
    transition_matrix,
    means,
    variances,
    initial_prior_alpha,
    transition_prior,
    emission_mu0,
    emission_kappa0,
    emission_a0,
    emission_b0,
    n_iter=5000,
    burn_in=1000,
    thin=1,
    random_state=None,
):
    """
    Estimate a Gaussian HMM using Gibbs sampling.

    Returns posterior samples of:
    initial probabilities, transition matrix,
    emission means, emission variances and hidden states.
    """

    observations = np.asarray(observations, dtype=float)

    prior = np.asarray(initial_prior, dtype=float).copy()
    matrix = np.asarray(transition_matrix, dtype=float).copy()
    means = np.asarray(means, dtype=float).copy()
    variances = np.asarray(variances, dtype=float).copy()

    initial_prior_alpha = np.asarray(
        initial_prior_alpha, dtype=float
    )

    transition_prior = np.asarray(
        transition_prior, dtype=float
    )

    emission_mu0 = np.asarray(emission_mu0, dtype=float)
    emission_kappa0 = np.asarray(emission_kappa0, dtype=float)
    emission_a0 = np.asarray(emission_a0, dtype=float)
    emission_b0 = np.asarray(emission_b0, dtype=float)

    if observations.ndim != 1 or len(observations) == 0:
        raise ValueError("Observations must be a non-empty 1D array")

    if not np.all(np.isfinite(observations)):
        raise ValueError("Observations must be finite")

    if n_iter <= 0 or burn_in < 0 or thin <= 0:
        raise ValueError("Invalid sampling settings")

    if burn_in >= n_iter:
        raise ValueError("Burn-in must be smaller than n_iter")

    k = len(prior)

    if k == 0:
        raise ValueError("At least one state is required")

    if matrix.shape != (k, k):
        raise ValueError("Invalid transition matrix dimensions")

    if means.shape != (k,) or variances.shape != (k,):
        raise ValueError("Invalid emission parameter dimensions")

    if initial_prior_alpha.shape != (k,):
        raise ValueError("Invalid initial prior dimensions")

    if transition_prior.shape != (k, k):
        raise ValueError("Invalid transition prior dimensions")

    for name, values in [
        ("initial prior", prior),
        ("transition matrix", matrix),
    ]:
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"Invalid {name}")

    if not np.isclose(prior.sum(), 1):
        raise ValueError("Initial probabilities must sum to one")

    if not np.allclose(matrix.sum(axis=1), 1):
        raise ValueError("Transition matrix rows must sum to one")

    if not np.all(np.isfinite(means)):
        raise ValueError("Means must be finite")

    if not np.all(np.isfinite(variances)) or np.any(variances <= 0):
        raise ValueError("Variances must be positive and finite")

    if (
        np.any(initial_prior_alpha <= 0)
        or np.any(transition_prior <= 0)
    ):
        raise ValueError("Dirichlet prior parameters must be positive")

    if not all(
        np.all(np.isfinite(x))
        for x in [
            initial_prior_alpha,
            transition_prior,
            emission_mu0,
            emission_kappa0,
            emission_a0,
            emission_b0,
        ]
    ):
        raise ValueError("Prior parameters must be finite")

    if (
        emission_mu0.shape != (k,)
        or emission_kappa0.shape != (k,)
        or emission_a0.shape != (k,)
        or emission_b0.shape != (k,)
    ):
        raise ValueError("Emission prior dimensions must match state count")

    if (
        np.any(emission_kappa0 <= 0)
        or np.any(emission_a0 <= 0)
        or np.any(emission_b0 <= 0)
    ):
        raise ValueError("NIG prior parameters must be positive")

    rng = np.random.default_rng(random_state)

    initial_samples = []
    transition_samples = []
    mean_samples = []
    variance_samples = []
    state_samples = []

    for iteration in range(n_iter):

        # --------------------------------------
        # Step 1: Calculate emission likelihoods
        # --------------------------------------

        likelihoods = np.column_stack([
            gaussian_pdf(
                observations,
                means[i],
                variances[i],
            )
            for i in range(k)
        ])

        # --------------------------------------
        # Step 2: Forward filtering
        # --------------------------------------

        forward, _, _ = forward_algorithm(
            prior,
            matrix,
            likelihoods,
        )

        # --------------------------------------
        # Step 3: Sample hidden states using FFBS
        # --------------------------------------

        states = sample_hidden_states(
            forward,
            matrix,
            rng,
        )

        # --------------------------------------
        # Step 4: Sample initial probabilities
        # --------------------------------------

        initial_counts = np.zeros(k)
        initial_counts[states[0]] = 1

        prior = rng.dirichlet(
            initial_prior_alpha + initial_counts
        )

        # --------------------------------------
        # Step 5: Sample transition matrix
        # --------------------------------------

        matrix = sample_transition_matrix(
            states,
            transition_prior,
            rng,
        )

        # --------------------------------------
        # Step 6: Sample emission parameters
        # --------------------------------------

        means, variances = sample_emission_parameters(
            observations,
            states,
            emission_mu0,
            emission_kappa0,
            emission_a0,
            emission_b0,
            rng,
        )

        # --------------------------------------
        # Step 7: Store posterior samples
        # --------------------------------------

        if iteration >= burn_in and (
            iteration - burn_in
        ) % thin == 0:

            initial_samples.append(prior.copy())
            transition_samples.append(matrix.copy())
            mean_samples.append(means.copy())
            variance_samples.append(variances.copy())
            state_samples.append(states.copy())

    return {
        "initial_prior_samples": np.array(initial_samples),
        "transition_samples": np.array(transition_samples),
        "mean_samples": np.array(mean_samples),
        "variance_samples": np.array(variance_samples),
        "state_samples": np.array(state_samples),
    }
