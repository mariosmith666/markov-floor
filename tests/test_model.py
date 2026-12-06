import numpy as np
import pandas as pd

from markov_floor.model import RegimeModel, make_features


def test_features_causal(regime_prices):
    close, _ = regime_prices
    f_full = make_features(close)
    f_trunc = make_features(close.iloc[:500])
    common = f_trunc.index
    pd.testing.assert_frame_equal(f_full.loc[common], f_trunc)


def test_states_sorted_and_recover_regimes(regime_prices, mcfg):
    close, labels = regime_prices
    feats = make_features(close)
    m = RegimeModel.from_config(mcfg).fit(feats)
    mus = m.state_mean_returns
    assert mus[0] < mus[1]                       # bear first, bull last
    proba = m.filtered_proba(feats)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    acc = (proba.to_numpy().argmax(1) == labels.loc[feats.index].to_numpy()).mean()
    assert acc > 0.8


def test_filtered_proba_has_no_lookahead(regime_prices, mcfg):
    close, _ = regime_prices
    feats = make_features(close)
    m = RegimeModel.from_config(mcfg).fit(feats)
    full = m.filtered_proba(feats)
    part = m.filtered_proba(feats.iloc[:300])
    np.testing.assert_allclose(full.iloc[:300].to_numpy(), part.to_numpy(), atol=1e-10)


def test_transition_matrix_and_signal(regime_prices, mcfg):
    close, _ = regime_prices
    feats = make_features(close)
    m = RegimeModel.from_config(mcfg).fit(feats)
    A = m.transmat
    np.testing.assert_allclose(A.sum(1), 1.0, atol=1e-8)
    sig = m.signal(m.filtered_proba(feats))
    assert sig["target"].between(0, 1).all()
    # in a confident bull regime, next-bar bull prob ~ A[bull, bull] and target is long
    bull_rows = sig[sig["regime"] == 1]
    assert (bull_rows["target"] > 0.5).mean() > 0.8
    # edge filter: negative expected return => flat
    assert (sig.loc[sig["exp_ret"] < 0, "target"] == 0).all()
