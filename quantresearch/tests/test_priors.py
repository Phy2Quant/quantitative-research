import numpy as np
import pytest

from quantresearch.bayesian import BetaPrior, DirichletPrior


def test_beta_mean():
    prior = BetaPrior(2, 3)

    assert prior.mean() == pytest.approx(0.4)


def test_beta_variance():
    prior = BetaPrior(2, 3)

    assert prior.variance() == pytest.approx(0.04)


def test_beta_samples():
    prior = BetaPrior(2, 3)

    samples = prior.sample(size=1000, random_state=42)

    assert np.all(samples >= 0)
    assert np.all(samples <= 1)


def test_beta_invalid_parameters():
    with pytest.raises(ValueError):
        BetaPrior(0, 2)


def test_dirichlet_mean():
    prior = DirichletPrior([5, 3, 2])

    expected = np.array([0.5, 0.3, 0.2])

    np.testing.assert_allclose(prior.mean(), expected)


def test_dirichlet_samples():
    prior = DirichletPrior([5, 3, 2])

    samples = prior.sample(size=1000, random_state=42)

    assert np.all(samples >= 0)

    np.testing.assert_allclose(
        np.sum(samples, axis=1),
        np.ones(1000)
    )


def test_dirichlet_covariance():
    prior = DirichletPrior([5, 3, 2])

    covariance = prior.covariance()

    np.testing.assert_allclose(
        covariance,
        covariance.T
    )


def test_dirichlet_invalid_parameters():
    with pytest.raises(ValueError):
        DirichletPrior([5, 0, 2])
