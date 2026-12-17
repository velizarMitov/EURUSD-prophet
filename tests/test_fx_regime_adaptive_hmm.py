"""Tests for src/fx_regime_adaptive/hmm_regime.py."""
import numpy as np

from src.fx_regime_adaptive import hmm_regime as H


def test_hmm_forward_filter_invariant_to_future_perturbation():
    rng = np.random.default_rng(42)
    low = rng.normal(-5.5, 0.25, 150)
    high = rng.normal(-4.5, 0.35, 150)
    obs = np.concatenate([low, high, low[:50]])

    params = H.fit_hmm_2state(obs[:200], prefer_hmmlearn=False)
    assert params.means[0] < params.means[1]

    p1 = H.forward_filter(obs, params)
    # Perturb everything after index 220 massively -> indices <= 220 must be IDENTICAL
    obs2 = obs.copy()
    obs2[221:] = 99.0
    p2 = H.forward_filter(obs2, params)
    assert np.allclose(p1[:221], p2[:221], atol=1e-12)
    # High-vol segment should have higher mean p_high_vol than low-vol segment
    assert p1[160:280].mean() > p1[20:140].mean() + 0.3
