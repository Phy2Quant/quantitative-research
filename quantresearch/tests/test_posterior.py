import numpy as np
import pytest

from quantresearch.bayesian.posterior import posterior_from_log_likelihoods


def test_posterior_sums_to_one():
    posterior = posterior_from_log_likelihoods(
        {"Bullish": -2.0, "Bearish": -1.0},
        {"Bullish": 0.8, "Bearish": 0.2},
    )
    assert np.isclose(sum(posterior.values()), 1.0)


def test_more_likely_observation_can_overcome_smaller_prior():
    posterior = posterior_from_log_likelihoods(
        {"Bullish": np.log(0.01), "Bearish": np.log(0.20)},
        {"Bullish": 0.8, "Bearish": 0.2},
    )
    assert posterior["Bearish"] > 0.5


def test_mismatched_states_rejected():
    with pytest.raises(ValueError):
        posterior_from_log_likelihoods(
            {"A": -1.0}, {"B": 1.0}
        )
