import numpy as np

from quantresearch.bayesian.posterior import (
    posterior_from_log_likelihoods
)

priors = {
    "Bullish": 0.8,
    "Bearish": 0.2
}

log_likelihoods = {
    "Bullish": np.log(0.01),
    "Bearish": np.log(0.20)
}

posterior = posterior_from_log_likelihoods(
    log_likelihoods,
    priors
)

print("Posterior probabilities:")

for state, probability in posterior.items():
    print(state, probability)
