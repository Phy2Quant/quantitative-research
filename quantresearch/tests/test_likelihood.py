import numpy as np
import pytest

from quantresearch.statistics.likelihood import (
    gaussian_log_likelihood,
    gaussian_pdf,
)


def test_standard_normal_density_at_zero():
    assert np.isclose(gaussian_pdf(0.0, 0.0, 1.0), 1 / np.sqrt(2 * np.pi))


def test_pdf_accepts_array():
    result = gaussian_pdf(np.array([0.0, 1.0]), 0.0, 1.0)
    assert result.shape == (2,)


def test_variance_must_be_positive():
    with pytest.raises(ValueError):
        gaussian_pdf(0.0, 0.0, 0.0)

# Tests for Gaussian log-likelihood

def test_log_likelihood_is_finite():
    result = gaussian_log_likelihood([0.1, 0.2, 0.3], 0.2, 0.01)
    assert np.isfinite(result)

def test_gaussian_log_likelihood():
    data = np.array([0.0, 0.0, 0.0])

    result = gaussian_log_likelihood(
        data,
        mean=0.0,
        variance=1.0,
    )

    expected = -1.5 * np.log(2.0 * np.pi)

    assert result == pytest.approx(expected)
    
def test_empty_data_rejected():
    with pytest.raises(ValueError):
        gaussian_log_likelihood([], 0.0, 1.0)
        
def test_gaussian_log_likelihood_invalid_variance():
    with pytest.raises(ValueError):
        gaussian_log_likelihood(
            [0.1, 0.2],
            mean=0.0,
            variance=-1.0,
        )

