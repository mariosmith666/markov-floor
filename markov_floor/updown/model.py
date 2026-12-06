"""Markov chain on BTC's vol-scaled distance from the window's reference price.

State x = ln(P / ref) / sigma_1m, where sigma_1m is BTC's trailing 60-minute std of 1-min log returns at the
window start (fixed for the window, causal). x is binned; P_ij = N_ij / sum_k N_ik from historical 1-minute
transitions (with a Gaussian pseudo-count prior for sparse tail rows), optionally conditioned on vol tercile.
p_up = [P^n u]_i with n = minutes remaining and u = indicator of bins at/above the reference (x >= 0).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import erf, sqrt

import numpy as np
import pandas as pd

_INNER = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 17.0, 22.0])
EDGES = np.r_[-_INNER[::-1], 0.0, _INNER]          # 33 edges -> 34 bins; bins >= index 17 are at/above ref


def norm_cdf(z):
    z = np.asarray(z, float)
    return 0.5 * (1 + np.vectorize(erf)(z / sqrt(2)))


def bin_of(x) -> np.ndarray:
    return np.digitize(np.asarray(x, float), EDGES)        # 0..len(EDGES)


def up_vector() -> np.ndarray:
    nb = len(EDGES) + 1
    u = np.zeros(nb)
    u[np.digitize(0.0, EDGES):] = 1.0                       # bin containing x=0 and everything above
    return u


def trailing_sigma(close: pd.Series, lookback: int = 60, floor: float = 1e-5) -> pd.Series:
    """sigma_1m known at the END of each minute (uses returns up to and including that minute)."""
    r = np.log(close).diff()
    return r.rolling(lookback, min_periods=lookback // 2).std().clip(lower=floor)


def window_paths(df: pd.DataFrame, starts: pd.DatetimeIndex, n_steps: int, sigma: pd.Series):
    """For windows starting at `starts`: ref (TWAP-proxy of the minute before start), sigma at start,
    x path at the close of minutes 1..n (last point = TWAP proxy of the final minute), and the Up label.
    Returns (ref, sig, X[nw, n+1], up[nw]) with X[:,0] = x at the start."""
    idx = df.index
    pos = idx.get_indexer(starts)
    ok = (pos >= 1) & (pos + n_steps <= len(idx))
    pos = pos[ok]
    o, c = df["open"].to_numpy(), df["close"].to_numpy()
    mid = (o + c) / 2                                        # proxy for a 60s TWAP over that minute
    ref = mid[pos - 1]                                       # TWAP over the minute ending at the start
    sig = sigma.to_numpy()[pos - 1]
    cols = [c[pos - 1]] + [c[pos + k] for k in range(n_steps - 1)] + [mid[pos + n_steps - 1]]
    P = np.stack(cols, axis=1)
    # contiguity check: windows that span missing minutes are dropped
    span = (idx[pos + n_steps - 1] - idx[pos - 1]).total_seconds() / 60
    good = (span == n_steps) & np.isfinite(sig) & np.isfinite(P).all(1)
    X = np.log(P[good] / ref[good, None]) / sig[good, None]
    up = (P[good, -1] >= ref[good]).astype(float)
    return ref[good], sig[good], X, up, starts[ok][good]


@dataclass
class MarkovUpDown:
    n_vol_regimes: int = 3
    prior_weight: float = 20.0
    lookback: int = 60
    P: np.ndarray | None = None                 # (regimes, nb, nb)
    vol_edges: np.ndarray | None = None
    counts: np.ndarray | None = None
    _pow_cache: dict = field(default_factory=dict, repr=False)

    @property
    def nb(self) -> int:
        return len(EDGES) + 1

    def _prior(self) -> np.ndarray:
        """Row i: N(0,1) increment in sigma units from bin i's representative point, integrated over bins."""
        centers = np.r_[EDGES[0] - 3, (EDGES[:-1] + EDGES[1:]) / 2, EDGES[-1] + 3]
        cdf = norm_cdf(EDGES[None, :] - centers[:, None])
        pr = np.diff(np.c_[np.zeros(self.nb), cdf, np.ones(self.nb)], axis=1)
        return pr / pr.sum(1, keepdims=True)

    def regime_of(self, sig) -> np.ndarray:
        return np.digitize(np.asarray(sig, float), self.vol_edges) if self.n_vol_regimes > 1 else np.zeros(np.size(sig), int)

    def fit(self, X: np.ndarray, sig: np.ndarray) -> "MarkovUpDown":
        """X: (windows, steps+1) x-paths; transitions counted between consecutive columns."""
        self.vol_edges = np.quantile(sig, np.linspace(0, 1, self.n_vol_regimes + 1)[1:-1]) if self.n_vol_regimes > 1 else np.array([])
        reg = self.regime_of(sig)
        B = bin_of(X)
        C = np.zeros((self.n_vol_regimes, self.nb, self.nb))
        for k in range(X.shape[1] - 1):
            np.add.at(C, (reg, B[:, k], B[:, k + 1]), 1.0)
        self.counts = C
        prior = self._prior()
        self.P = (C + self.prior_weight * prior[None]) / (C.sum(2, keepdims=True) + self.prior_weight)
        self._pow_cache = {}
        return self

    def _power_up(self, r: int, n: int) -> np.ndarray:
        """P^n u for regime r (cached)."""
        key = (r, n)
        if key not in self._pow_cache:
            v = up_vector()
            for _ in range(n):
                v = self.P[r] @ v
            self._pow_cache[key] = v
        return self._pow_cache[key]

    def p_up(self, x, n_remaining, sig) -> np.ndarray:
        """p_up for current state(s). n_remaining may be fractional (linear interpolation in n)."""
        x, n, sig = np.atleast_1d(x), np.atleast_1d(n_remaining).astype(float), np.atleast_1d(sig)
        x, n, sig = np.broadcast_arrays(x, n, sig)
        b, r = bin_of(x), self.regime_of(sig)
        out = np.empty(len(x))
        for i in range(len(x)):
            if n[i] <= 0:
                out[i] = float(x[i] >= 0)
                continue
            lo, hi = int(np.floor(n[i])), int(np.ceil(n[i]))
            vlo = self._power_up(r[i], lo)[b[i]] if lo > 0 else float(x[i] >= 0)
            vhi = self._power_up(r[i], hi)[b[i]]
            w = n[i] - lo
            out[i] = (1 - w) * vlo + w * vhi
        return out


def gbm_p_up(x, n_remaining) -> np.ndarray:
    """Zero-drift Brownian baseline in the same units: P(x_T >= 0 | x_t) = Phi(x_t / sqrt(n))."""
    x, n = np.broadcast_arrays(np.atleast_1d(x).astype(float), np.atleast_1d(n_remaining).astype(float))
    return np.where(n > 0, norm_cdf(x / np.sqrt(np.maximum(n, 1e-9))), (x >= 0).astype(float))
