"""Probability distributions and correlated parameter groups for margin/yield.

Forked extension (aether_sims spec P5.A / deficiency D5).  Upstream JoSIM-Tools
shipped a single ``NormalDistribution`` baked into :class:`~josim_tools.analysis.
YieldAnalysis`.  The Monte-Carlo spread & mismatch study needs more:

* **Non-normal distributions.**  YBCO grain-boundary ``Ic`` is typically
  *log-normal* and correlated with junction area / ``Jc``; truncated-normal and
  empirical (measured-histogram) models are also useful.
* **Correlated parameter groups vs. independent device-to-device mismatch.**  A
  shared global *process* shift (every junction's ``Ic`` scaled by one common
  draw) must be separable from independent per-device *mismatch* (the term that
  actually breaks matched arrays).  Each :class:`ParameterGroup` does one shared
  standardised draw when ``grouped`` (correlation = 1), or an independent draw
  per member otherwise.
* **An uncorrelated worst-case corner** for classic margin analysis.

This module deliberately depends only on ``numpy`` -- *not* on the JoSIM
``Verifier`` / pyjosim engine -- so the aether_sims neuromorphic reproducibility
driver can reuse it in pure Python (``activation="ideal"``) as well as on the
real engine.  :mod:`josim_tools.analysis` re-exports these names and wires the
new distributions into ``YieldAnalysis``.

Sampling convention
-------------------
Every distribution exposes both:

* ``sample(rng=None)`` -- an ordinary independent draw.  ``rng=None`` falls back
  to NumPy's legacy global generator so the upstream ``YieldAnalysis`` seeding
  (``numpy.random.seed``) keeps working unchanged.
* ``sample_with_z(z)`` -- a *deterministic* map of one standard-normal variate
  ``z`` onto the distribution (its inverse-CDF for normal/log-normal, a clamp for
  truncated, the empirical quantile for empirical).  Correlated groups share one
  ``z`` across members so a single process shift moves them together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.random import normal as _global_normal


@runtime_checkable
class Distribution(Protocol):
    """A samplable parameter distribution (see module docstring)."""

    @property
    def nominal(self) -> float:
        """The distribution's nominal / central value."""
        ...

    def sample(self, rng: "np.random.Generator | None" = None) -> float:
        """One independent draw (legacy global RNG when ``rng`` is None)."""
        ...

    def sample_with_z(self, z: float) -> float:
        """Map one standard-normal variate ``z`` onto this distribution."""
        ...


def _std_normal(rng: "np.random.Generator | None") -> float:
    """One standard-normal draw, honouring the legacy global RNG seam."""
    if rng is None:
        return float(_global_normal(0.0, 1.0, 1)[0])
    return float(rng.standard_normal())


class NormalDistribution:
    """Gaussian ``N(nominal, sigma)``.

    Back-compatible with upstream: the constructor takes ``(mean, variance)``
    positionally and -- exactly as upstream did -- uses the second argument as
    the NumPy ``scale`` (a *standard deviation*, despite the historical name).
    """

    def __init__(self, mean: float, variance: float):
        self._nominal = float(mean)
        self._sigma = float(variance)

    @property
    def nominal(self) -> float:
        return self._nominal

    @property
    def mean(self) -> float:  # upstream alias
        return self._nominal

    @property
    def sigma(self) -> float:
        return self._sigma

    @property
    def variance(self) -> float:  # upstream alias (historically the std dev)
        return self._sigma

    def sample(self, rng: "np.random.Generator | None" = None) -> float:
        if rng is None:
            return float(_global_normal(self._nominal, self._sigma, 1)[0])
        return float(rng.normal(self._nominal, self._sigma))

    def sample_with_z(self, z: float) -> float:
        return self._nominal + self._sigma * z


class LogNormalDistribution:
    """Log-normal with **median = nominal** and arithmetic spread ~ ``sigma``.

    The underlying normal of ``ln(x)`` has ``mu = ln(nominal)`` (so the median is
    ``nominal``) and ``s = sqrt(ln(1 + (sigma/nominal)^2))`` (so the arithmetic
    standard deviation matches ``sigma`` to first order).  Always positive, which
    is why it is the right model for ``Ic`` / ``Rn`` spreads.
    """

    def __init__(self, nominal: float, sigma: float):
        self._nominal = float(nominal)
        self._sigma = float(sigma)
        if self._nominal <= 0:
            raise ValueError("LogNormalDistribution needs nominal > 0")
        ratio = self._sigma / self._nominal
        self._s = math.sqrt(math.log(1.0 + ratio * ratio))
        self._mu = math.log(self._nominal)

    @property
    def nominal(self) -> float:
        return self._nominal

    @property
    def sigma(self) -> float:
        return self._sigma

    def sample(self, rng: "np.random.Generator | None" = None) -> float:
        return float(math.exp(self._mu + self._s * _std_normal(rng)))

    def sample_with_z(self, z: float) -> float:
        return float(math.exp(self._mu + self._s * z))


class TruncatedNormalDistribution:
    """Normal ``N(nominal, sigma)`` clamped (Winsorised) to ``[lo, hi]``.

    A clamp -- not rejection resampling -- so ``sample_with_z`` stays a
    deterministic, monotone map of ``z`` (required for correlated groups) while
    still guaranteeing the sample never leaves the physical bounds (e.g. ``Ic``
    never goes negative).  Either bound may be ``None`` (one-sided).
    """

    def __init__(self, nominal: float, sigma: float,
                 lo: Optional[float] = None, hi: Optional[float] = None):
        self._nominal = float(nominal)
        self._sigma = float(sigma)
        self._lo = None if lo is None else float(lo)
        self._hi = None if hi is None else float(hi)

    @property
    def nominal(self) -> float:
        return self._nominal

    @property
    def sigma(self) -> float:
        return self._sigma

    def _clamp(self, x: float) -> float:
        if self._lo is not None:
            x = max(x, self._lo)
        if self._hi is not None:
            x = min(x, self._hi)
        return float(x)

    def sample(self, rng: "np.random.Generator | None" = None) -> float:
        return self._clamp(self._nominal + self._sigma * _std_normal(rng))

    def sample_with_z(self, z: float) -> float:
        return self._clamp(self._nominal + self._sigma * z)


def _std_normal_cdf(z: float) -> float:
    """Standard-normal CDF Phi(z) (via erf; no scipy dependency)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


class EmpiricalDistribution:
    """Distribution defined by a measured sample set (e.g. a die's Ic histogram).

    ``sample`` draws one of the measured values uniformly; ``sample_with_z`` maps
    ``z`` through the standard-normal CDF onto the empirical quantile, so a
    correlated group shifts coherently along the measured distribution.
    """

    def __init__(self, samples: Sequence[float], nominal: Optional[float] = None):
        self._samples = sorted(float(s) for s in samples)
        if not self._samples:
            raise ValueError("EmpiricalDistribution needs at least one sample")
        self._nominal = (float(nominal) if nominal is not None
                         else float(np.median(self._samples)))

    @property
    def nominal(self) -> float:
        return self._nominal

    def _quantile(self, p: float) -> float:
        p = min(max(p, 0.0), 1.0)
        n = len(self._samples)
        if n == 1:
            return self._samples[0]
        idx = p * (n - 1)
        lo = int(math.floor(idx))
        hi = min(lo + 1, n - 1)
        frac = idx - lo
        return self._samples[lo] * (1.0 - frac) + self._samples[hi] * frac

    def sample(self, rng: "np.random.Generator | None" = None) -> float:
        r = np.random.default_rng() if rng is None else rng
        return float(r.choice(self._samples))

    def sample_with_z(self, z: float) -> float:
        return float(self._quantile(_std_normal_cdf(z)))


# Default +/- sigma corner used by the uncorrelated worst-case margin analysis.
WORST_CASE_K = 3.0


@dataclass
class ParameterGroup:
    """A set of parameters that vary together (or not).

    ``members`` maps each parameter name to its :class:`Distribution`.  When
    ``grouped`` (the default), one shared standard-normal draw ``z`` is applied
    to every member per trial -- a perfectly correlated *global process shift*.
    When ``grouped=False`` each member draws independently -- *device-to-device
    mismatch*.
    """

    name: str
    members: Dict[str, "Distribution"]
    grouped: bool = True


def sample_groups(
    groups: Sequence[ParameterGroup],
    rng: "np.random.Generator",
    *,
    uncorrelated_worst_case: bool = False,
    worst_sign: Optional[Dict[str, float]] = None,
    k: float = WORST_CASE_K,
) -> Dict[str, float]:
    """Draw one full parameter set from a list of groups.

    * ``grouped`` group  -> one shared ``z`` scales all members (correlated).
    * ungrouped group     -> each member sampled independently (mismatch).
    * ``uncorrelated_worst_case`` -> every member pinned to its ``+/- k*sigma``
      corner (sign per ``worst_sign[name]``, default ``+1``); the classic margin
      worst-case rather than a random draw.

    Returns a flat ``{parameter_name: value}`` dict.
    """
    out: Dict[str, float] = {}
    for g in groups:
        if uncorrelated_worst_case:
            for name, dist in g.members.items():
                sign = 1.0 if worst_sign is None else float(worst_sign.get(name, 1.0))
                out[name] = dist.sample_with_z(k * sign)
        elif g.grouped:
            z = float(rng.standard_normal())
            for name, dist in g.members.items():
                out[name] = dist.sample_with_z(z)
        else:
            for name, dist in g.members.items():
                out[name] = dist.sample(rng)
    return out


def make_distribution(
    kind: str, nominal: float, sigma: float, *,
    lo: Optional[float] = None, hi: Optional[float] = None,
    samples: Optional[Sequence[float]] = None,
) -> "Distribution":
    """Build a :class:`Distribution` from a short kind string.

    ``kind`` in ``{"normal", "lognormal", "truncnormal", "empirical"}`` (a few
    spelling aliases accepted).  ``sigma`` is the (absolute) standard deviation;
    ``lo``/``hi`` bound a truncated normal; ``samples`` supply an empirical set.
    """
    k = (kind or "normal").strip().lower()
    if k in ("normal", "norm", "gauss", "gaussian"):
        return NormalDistribution(nominal, sigma)
    if k in ("lognormal", "log-normal", "log_normal", "lognorm"):
        return LogNormalDistribution(nominal, sigma)
    if k in ("truncnormal", "truncated", "truncated_normal", "truncnorm", "trunc"):
        return TruncatedNormalDistribution(nominal, sigma, lo, hi)
    if k in ("empirical", "emp", "histogram"):
        if not samples:
            raise ValueError("empirical distribution requires `samples`")
        return EmpiricalDistribution(samples, nominal)
    raise ValueError(f"unknown distribution kind {kind!r}")


__all__ = [
    "Distribution",
    "NormalDistribution",
    "LogNormalDistribution",
    "TruncatedNormalDistribution",
    "EmpiricalDistribution",
    "ParameterGroup",
    "sample_groups",
    "make_distribution",
    "WORST_CASE_K",
]
