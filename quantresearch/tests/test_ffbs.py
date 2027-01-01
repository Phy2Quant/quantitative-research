import numpy as np

from quantresearch.bayesian.ffbs import sample_hidden_states


def test_sample_hidden_states():

    forward = np.array([
        [0.7, 0.2, 0.1],
        [0.6, 0.3, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.2, 0.7],
    ])

    transition = np.array([
        [0.85, 0.05, 0.10],
        [0.05, 0.85, 0.10],
        [0.15, 0.15, 0.70],
    ])

    rng = np.random.default_rng(42)

    states = sample_hidden_states(
        forward,
        transition,
        rng,
    )

    assert states.shape == (4,)

    assert np.all(states >= 0)
    assert np.all(states < 3)
