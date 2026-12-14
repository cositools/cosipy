"""
Spectral shapes used to modulate a background template along the measured
energy (Em) axis.

A shape is stateless: it declares the names (suffixes) and default values of
its parameters, and computes one weight per Em bin given the bin edges and
the parameter values. The background class owning the shape is in charge of
renormalizing the weighted template, so overall constant factors in the
weights (e.g. the choice of a pivot energy) are irrelevant.
"""

from abc import ABC, abstractmethod
from typing import Dict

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

    @abstractmethod
    def weights(self, edges: np.ndarray, **parameters: float) -> np.ndarray:
        """
        One (positive) weight per energy bin.

        Parameters
        ----------
        edges:
            Bin edges in keV (plain array, strictly positive, increasing)
        parameters:
            Bare float values, keyed by the suffixes in ``default_parameters``

        Returns
        -------
        Array of length ``len(edges) - 1``. Only the relative weights matter.
        """


class PowerLawTilt(BackgroundSpectralShape):
    """
    Power-law tilt of the template: each Em bin is multiplied by the
    bin-averaged value of ``E^-index``::

        w_k = 1/(E_{k+1} - E_k) * integral_{E_k}^{E_{k+1}} E^-index dE

    ``index = 0`` leaves the template unchanged. Positive values soften
    (remove counts at high energy), negative values harden it. Note that this
    is a tilt *relative to the template*, not the absolute spectral index of
    the background.

    Parameters
    ----------
    index:
        Initial value of the index (dimensionless)
    """

    def __init__(self, index: float = 0.):
        self._index0 = float(index)

    @property
    def default_parameters(self) -> Dict[str, u.Quantity]:
        return {'index': u.Quantity(self._index0, u.dimensionless_unscaled)}

    def weights(self, edges: np.ndarray, index: float = 0.) -> np.ndarray:

        edges = np.asarray(edges, dtype=float)

        if np.any(edges <= 0) or np.any(np.diff(edges) <= 0):
            raise ValueError("PowerLawTilt requires strictly positive, increasing energy edges")

        # Work relative to the geometric mean of the full range for numerical
        # stability. The constant factor is irrelevant (renormalized later)
        x = edges / np.sqrt(edges[0] * edges[-1])
        lo, hi = x[:-1], x[1:]

        # integral_lo^hi x^-g dx = lo^a * expm1(a*L) / a, with a = 1-g, L = ln(hi/lo)
        # which goes smoothly to lo^a * L when a -> 0 (g = 1)
        a = 1. - float(index)
        L = np.log(hi / lo)

        if abs(a) < 1e-10:
            integral = L
        else:
            integral = np.expm1(a * L) / a

        integral = integral * np.exp(a * np.log(lo))

        return integral / (hi - lo)
