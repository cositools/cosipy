"""
Spectral shapes used to modulate a background template along the measured
energy (Em) axis.

A shape is stateless: it declares the names (suffixes), default values and
default bounds of its parameters, and computes one weight per Em bin given
the bin edges and the parameter values. The background class owning the
shape is in charge of renormalizing the weighted template, so overall
constant factors in the weights (e.g. the choice of a pivot energy) are
irrelevant.
"""

from abc import ABC, abstractmethod
from typing import Dict, Tuple

import numpy as np
from astropy import units as u

__all__ = ["BackgroundSpectralShape", "PowerLawTilt"]


class BackgroundSpectralShape(ABC):
    """
    Base class for a multiplicative spectral modulation of a background
    template along the measured energy axis.
    """

    @property
    @abstractmethod
    def default_parameters(self) -> Dict[str, u.Quantity]:
        """
        Parameter suffixes and their initial values. The background class
        exposes them as ``f"{component_label}_{suffix}"``.
        """

    @property
    def parameter_bounds(self) -> Dict[str, Tuple[u.Quantity, u.Quantity]]:
        """
        Default (min, max) bounds of the parameters, keyed by suffix. Used
        to initialize fit parameters (e.g. 3ML nuisance parameters).
        ``None`` means unbounded on that side.
        """
        return {}

    @abstractmethod
    def log_weights(self, edges: np.ndarray, **parameters: float) -> np.ndarray:
        """
        Natural log of the (positive) weight of each energy bin, up to an
        arbitrary additive constant. Working in log space avoids
        overflows for extreme parameter values.

        Parameters
        ----------
        edges:
            Bin edges (plain array, strictly positive, increasing)
        parameters:
            Bare float values, keyed by the suffixes in ``default_parameters``

        Returns
        -------
        Array of length ``len(edges) - 1``
        """

    def weights(self, edges: np.ndarray, **parameters: float) -> np.ndarray:
        """
        Relative weight of each energy bin, scaled so that the largest is 1
        """
        log_w = self.log_weights(edges, **parameters)
        return np.exp(log_w - np.max(log_w))


class PowerLawTilt(BackgroundSpectralShape):
    """
    Power-law tilt of the template: each Em bin is multiplied by the
    bin-averaged value of ``E^index``::

        w_k = 1/(E_{k+1} - E_k) * integral_{E_k}^{E_{k+1}} E^index dE

    The sign convention matches 3ML/astromodels ``Powerlaw``
    (``K (E/piv)^index``): ``index = 0`` leaves the template unchanged,
    negative values soften it (remove counts at high energy) and positive
    values harden it. Note that this is a tilt *relative to the template*,
    not the absolute spectral index of the background.

    Parameters
    ----------
    index:
        Initial value of the index (dimensionless)
    min_index, max_index:
        Default bounds of the index when it is used as a fit parameter.
        Since the template is already a good approximation of the
        background, only moderate tilts are expected.
    """

    def __init__(self, index: float = 0., min_index: float = -3., max_index: float = 3.):

        if not min_index <= index <= max_index:
            raise ValueError(f"Initial index {index} outside bounds [{min_index}, {max_index}]")

        self._index0 = float(index)
        self._bounds = (min_index, max_index)

    @property
    def default_parameters(self) -> Dict[str, u.Quantity]:
        return {'index': u.Quantity(self._index0, u.dimensionless_unscaled)}

    @property
    def parameter_bounds(self) -> Dict[str, Tuple[u.Quantity, u.Quantity]]:
        return {'index': tuple(None if b is None else u.Quantity(b, u.dimensionless_unscaled)
                               for b in self._bounds)}

    def log_weights(self, edges: np.ndarray, index: float = 0.) -> np.ndarray:

        edges = np.asarray(edges, dtype=float)

        if np.any(edges <= 0) or np.any(np.diff(edges) <= 0):
            raise ValueError("PowerLawTilt requires strictly positive, increasing energy edges")

        index = float(index)

        if not np.isfinite(index):
            raise ValueError(f"Invalid PowerLawTilt index: {index}")

        lo, hi = edges[:-1], edges[1:]

        # integral_lo^hi E^index dE = lo^a * expm1(a*L) / a,
        # with a = index + 1, L = ln(hi/lo) > 0.
        # Computed in log space. The ratio expm1(y)/a (y = a*L) is
        # positive for any a and goes to L when a -> 0 (index = -1)
        a = index + 1.
        L = np.log(hi / lo)
        y = a * L

        if abs(a) < 1e-10:
            log_ratio = np.log(L)
        elif a > 0:
            # log(expm1(y)) = y + log(1 - exp(-y)), stable for large y
            log_ratio = y + np.log(-np.expm1(-y)) - np.log(a)
        else:
            log_ratio = np.log(-np.expm1(y)) - np.log(-a)

        return a * np.log(lo) + log_ratio - np.log(hi - lo)
