import numpy as np

from quantresearch.models.hmm import forward_algorithm


def test_forward_algorithm():

    prior = np.array([0.6, 0.4])

    transition = np.array([
        [0.8, 0.2],
        [0.3, 0.7],
    ])

    likelihoods = np.array([
        [0.5, 0.1],
        [0.2, 0.7],
        [0.8, 0.3],
    ])

    alpha, log_likelihood, scalee = forward_algorithm(
        prior, transition, likelihoods
    )

    assert alpha.shape == (3, 2)

    np.testing.assert_allclose(
        alpha.sum(axis=1),
        np.ones(3),
    )

    assert np.isfinite(log_likelihood)
    
from quantresearch.models.hmm import backward_algorithm


def test_backward_algorithm():

    transition = np.array([
        [0.8, 0.2],
        [0.3, 0.7],
    ])

    likelihoods = np.array([
        [0.5, 0.1],
        [0.2, 0.7],
        [0.8, 0.3],
    ])

    prior = np.array([0.6, 0.4])

    _, log_likelihood, scalee = forward_algorithm(
        prior, transition, likelihoods
    )

    # Recalculate scaling factors for the backward algorithm.
    alpha = prior * likelihoods[0]
    scales = np.zeros(3)
    scales[0] = alpha.sum()
    alpha /= scales[0]

    for t in range(1, 3):
        alpha = (alpha @ transition) * likelihoods[t]
        scales[t] = alpha.sum()
        alpha /= scales[t]

    beta = backward_algorithm(
        transition, likelihoods, scales
    )

    assert beta.shape == (3, 2)

    assert np.all(np.isfinite(beta))

    assert np.all(beta >= 0)

    assert beta[-1, 0] == 1.0
    assert beta[-1, 1] == 1.0
    
from quantresearch.models.hmm import state_posterior


def test_state_posterior():

    forward = np.array([
        [0.7, 0.3],
        [0.4, 0.6],
    ])

    backward = np.array([
        [0.5, 0.8],
        [1.0, 1.0],
    ])

    result = state_posterior(forward, backward)

    expected = np.array([
        [0.35 / 0.59, 0.24 / 0.59],
        [0.4, 0.6],
    ])

    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(result.sum(axis=1), 1.0)
    
from quantresearch.models.hmm import transition_posterior



def test_transition_posterior():

    prior = np.array([0.6, 0.4])

    transition = np.array([
        [0.8, 0.2],
        [0.3, 0.7],
    ])

    likelihoods = np.array([
        [0.5, 0.1],
        [0.2, 0.7],
    ])

    # Calculate forward probabilities and scaling factors
    forward, log_likelihood, scales = forward_algorithm(
        prior, transition, likelihoods
    )

    # Calculate backward probabilities
    backward = backward_algorithm(
        transition, likelihoods, scales
    )

    # Calculate transition posterior
    xi = transition_posterior(
        forward,
        backward,
        transition,
        likelihoods,
        scales,
    )

    # Check dimensions
    assert xi.shape == (1, 2, 2)

    # Each transition posterior must sum to one
    np.testing.assert_allclose(
        xi.sum(axis=(1, 2)),
        np.ones(1),
    )

    # Check consistency with state posterior
    gamma = state_posterior(forward, backward)

    np.testing.assert_allclose(
        xi.sum(axis=2),
        gamma[:-1],
    )

    np.testing.assert_allclose(
        xi.sum(axis=1),
        gamma[1:],
    )

    
from quantresearch.models.hmm import maximization_step


def test_maximization_step():

    observations = np.array([1.0, 2.0, 3.0])

    gamma = np.array([
        [0.9, 0.1],
        [0.5, 0.5],
        [0.1, 0.9],
    ])

    xi = np.array([
        [[0.4, 0.5], [0.1, 0.0]],
        [[0.1, 0.4], [0.0, 0.5]],
    ])

    prior, transition, means, variances = maximization_step(
        observations, gamma, xi
    )

    np.testing.assert_allclose(prior.sum(), 1.0)
    np.testing.assert_allclose(transition.sum(axis=1), 1.0)

    assert np.all(variances >= 0)
    assert means.shape == (2,)
    
from quantresearch.models.hmm import fit_gaussian_hmm


def test_fit_gaussian_hmm():

    rng = np.random.default_rng(42)

    observations = np.concatenate([
        rng.normal(0.002, 0.008, 200),
        rng.normal(-0.002, 0.012, 200),
    ])

    result = fit_gaussian_hmm(
        observations,
        initial_prior=np.array([0.5, 0.5]),
        transition_matrix=np.array([
            [0.8, 0.2],
            [0.2, 0.8],
        ]),
        means=np.array([0.001, -0.001]),
        variances=np.array([0.008**2, 0.012**2]),
        max_iter=20,
    )

    assert len(result["log_likelihood_history"]) > 0

    assert np.all(result["variances"] > 0)

    np.testing.assert_allclose(
        result["transition_matrix"].sum(axis=1),
        1.0,
    )
