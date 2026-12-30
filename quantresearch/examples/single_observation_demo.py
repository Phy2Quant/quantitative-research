import numpy as np

from quantresearch.bayesian.posterior import posterior_from_log_likelihoods
from quantresearch.statistics.likelihood import gaussian_pdf


priors = {"Bullish": 0.80, "Bearish": 0.20}
parameters = {
    "Bullish": {"mean": 0.0008, "variance": 0.008**2},
    "Bearish": {"mean": -0.0008, "variance": 0.015**2},
}

observation = -0.03

# Convert densities to log-likelihoods for stable posterior computation.
log_likelihoods = {
    state: np.log(
        gaussian_pdf(
            observation,
            params["mean"],
            params["variance"],
        )
    )
    for state, params in parameters.items()
}

posterior = posterior_from_log_likelihoods(log_likelihoods, priors)

print("Prior probabilities:", priors)
print("Posterior probabilities:", posterior)
