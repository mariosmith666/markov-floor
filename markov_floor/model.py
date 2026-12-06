"""Gaussian HMM regime model with causal (filtered) state probabilities and a transition-matrix signal."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


def make_features(close: pd.Series, vol_window: int = 6) -> pd.DataFrame:
    """Log returns and log rolling volatility. Row t only uses data up to and including bar t."""
    r = np.log(close).diff()
    vol = r.rolling(vol_window).std()
    feats = pd.DataFrame({"ret": r, "logvol": np.log(vol + 1e-8)}, index=close.index)
    return feats.replace([np.inf, -np.inf], np.nan).dropna()


@dataclass
class RegimeModel:
    n_states: int = 3
    covariance_type: str = "diag"
    n_iter: int = 200
    seed: int = 7
    regime_positions: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    min_edge_bps: float = 2.0
    features: list[str] = field(default_factory=lambda: ["ret", "logvol"])

    hmm: GaussianHMM | None = None
    mu_: np.ndarray | None = None
    sd_: np.ndarray | None = None
    order_: np.ndarray | None = None   # order_[k] = raw hmm state index of k-th regime (bear..bull)

    @classmethod
    def from_config(cls, mcfg: dict) -> "RegimeModel":
        return cls(n_states=int(mcfg.get("n_states", 3)), covariance_type=mcfg.get("covariance_type", "diag"),
                   n_iter=int(mcfg.get("n_iter", 200)), seed=int(mcfg.get("seed", 7)),
                   regime_positions=list(mcfg.get("regime_positions", [0.0, 0.0, 1.0])),
                   min_edge_bps=float(mcfg.get("min_edge_bps", 2.0)),
                   features=list(mcfg.get("features", ["ret", "logvol"])))

    # ---------- fitting ----------
    def fit(self, feats: pd.DataFrame) -> "RegimeModel":
        if len(self.regime_positions) != self.n_states:
            raise ValueError("regime_positions length must equal n_states")
        if self.features[0] != "ret":
            raise ValueError("first feature must be 'ret' (regimes are ordered by mean return)")
        X = feats[self.features].to_numpy()
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu_) / self.sd_
        best, best_ll = None, -np.inf
        for k in range(3):  # a few restarts, keep best likelihood
            m = GaussianHMM(n_components=self.n_states, covariance_type=self.covariance_type,
                            n_iter=self.n_iter, random_state=self.seed + k, min_covar=1e-3)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    m.fit(Z)
                    ll = m.score(Z)
                except Exception:
                    continue
            if np.isfinite(ll) and ll > best_ll:
                best, best_ll = m, ll
        if best is None:
            raise RuntimeError("HMM failed to fit")
        self.hmm = best
        # sort raw states by mean return (bear -> bull) to get stable labels across refits
        self.order_ = np.argsort(best.means_[:, 0])
        return self

    # ---------- inference ----------
    @property
    def state_mean_returns(self) -> np.ndarray:
        """Per-regime mean log return in original units, ordered bear..bull."""
        return self.hmm.means_[self.order_, 0] * self.sd_[0] + self.mu_[0]

    @property
    def transmat(self) -> np.ndarray:
        """Transition matrix in regime order (bear..bull)."""
        o = self.order_
        return self.hmm.transmat_[np.ix_(o, o)]

    def _loglik(self, Z: np.ndarray) -> np.ndarray:
        covs = self.hmm.covars_  # (n, d, d) full matrices for every covariance_type
        out = np.empty((len(Z), self.n_states))
        for j in range(self.n_states):
            c = covs[j]
            inv = np.linalg.inv(c)
            _, logdet = np.linalg.slogdet(c)
            d = Z - self.hmm.means_[j]
            out[:, j] = -0.5 * (np.einsum("ij,jk,ik->i", d, inv, d) + logdet + Z.shape[1] * np.log(2 * np.pi))
        return out

    def filtered_proba(self, feats: pd.DataFrame) -> pd.DataFrame:
        """Forward-algorithm P(state_t | obs_1..t). Causal: no look-ahead (unlike hmmlearn.predict_proba)."""
        Z = (feats[self.features].to_numpy() - self.mu_) / self.sd_
        ll = self._loglik(Z)
        A = self.hmm.transmat_
        alpha = np.empty_like(ll)
        prev = self.hmm.startprob_
        for t in range(len(Z)):
            prior = prev if t == 0 else alpha[t - 1] @ A
            a = np.log(prior + 1e-300) + ll[t]
            a = np.exp(a - a.max())
            alpha[t] = a / a.sum()
        alpha = alpha[:, self.order_]
        return pd.DataFrame(alpha, index=feats.index, columns=[f"p{k}" for k in range(self.n_states)])

    def expected_return(self, proba: pd.DataFrame, horizon: int = 1) -> pd.Series:
        """Expected cumulative log return over the next `horizon` bars: sum_h p_t A^h mu."""
        P = proba.to_numpy()
        A, mu = self.transmat, self.state_mean_returns
        total, Ph = np.zeros(len(P)), P
        for _ in range(max(1, int(horizon))):
            Ph = Ph @ A
            total += Ph @ mu
        return pd.Series(total, index=proba.index)

    def signal(self, proba: pd.DataFrame) -> pd.DataFrame:
        """Transition-matrix signal.

        p_next = p_t @ A gives next-bar regime probabilities; expected next return = p_next @ mu_regime.
        Target position = p_next @ regime_positions, zeroed when expected edge < min_edge_bps.
        """
        P = proba.to_numpy()
        p_next = P @ self.transmat
        exp_ret = p_next @ self.state_mean_returns
        target = p_next @ np.asarray(self.regime_positions, dtype=float)
        target = np.where(exp_ret * 1e4 >= self.min_edge_bps, target, 0.0)
        out = pd.DataFrame(p_next, index=proba.index, columns=[f"next_p{k}" for k in range(self.n_states)])
        out["regime"] = P.argmax(1)
        out["exp_ret"] = exp_ret
        out["target"] = np.clip(target, 0.0, 1.0)
        return out


REGIME_NAMES = {2: ["bear", "bull"], 3: ["bear", "chop", "bull"]}


def regime_name(k: int, n: int) -> str:
    return REGIME_NAMES.get(n, [f"s{i}" for i in range(n)])[k]
