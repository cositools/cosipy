from typing import Dict, Union, Type, Iterable

import numpy as np

from astropy.coordinates import (
    SkyCoord,
    CartesianRepresentation,
    UnitSphericalRepresentation
)
from astropy.time import Time
from astropy import units as u

from histpy import Histogram

from scoords import SpacecraftFrame

from cosipy import SpacecraftHistory
from cosipy.interfaces import (
    BinnedBackgroundInterface,
    BackgroundDensityInterface,
    BackgroundInterface,
    EventInterface
)

from cosipy.interfaces.data_interface import TimeTagEmCDSEventDataInSCFrameInterface

from cosipy.interfaces.event import TimeTagEmCDSEventInSCFrameInterface
from cosipy.util.iterables import itertools_batched

from .spectral_shapes import BackgroundSpectralShape


__all__ = ["FreeNormBinnedBackground", "FreeNormSpectralBinnedBackground"]


class FreeNormBackground(BackgroundInterface):
    """
    This must translate to/from regular parameters
    with arbitrary type from/to 3ML parameters

    Default to "bkg_norm" is there was a single unlabeled component
    """

    _default_label = 'bkg_norm'

    def __init__(self,
                 distribution:Union[Histogram, Dict[str, Histogram]],
                 sc_history:SpacecraftHistory,
                 copy = True):
        """

        Parameters
        ----------
        distribution
        sc_history
        copy: copy hist distribution
        """

        if isinstance(distribution, Histogram):
            # Single component
            self._distributions = {self._default_label: distribution}
            self._norms = np.ones(1) # Hz. Each component
            self._norm = 1 # Hz. Total
            self._single_component = True
        else:
            # Multiple label components.
            self._distributions = distribution
            self._norms = np.ones(self.ncomponents) # Hz Each component
            self._norm = np.sum(self._norms) # Hz. Total
            self._single_component = False

        self._labels = tuple(self._distributions.keys())

        self._livetime = sc_history.cumulative_livetime().to_value(u.s)

        # These will be densified anyway since _expectation is dense
        # And histpy doesn't yet handle this operation efficiently
        # See Histogram._inplace_operation_handle_sparse()
        # Do it once and for all
        for label, bkg in self._distributions.items():
            self._distributions[label] = bkg.to_dense(copy=copy)

        # Normalize
        # Unit: second
        for label,dist in self._distributions.items():
            dist_norm = np.sum(dist)
            dist /= dist_norm

        if self.ncomponents == 0:
            raise ValueError("You need to input at least one components")

        self._axes = None
        for bkg in self._distributions.values():
            if self._axes is None:
                self._axes = bkg.axes
            else:
                if self._axes != bkg.axes:
                    raise ValueError("All background components mus have the same axes")

    @property
    def norm(self):
        """
        Sum of all rates
        """

        return u.Quantity(self._norm, u.Hz)

    @property
    def norms(self):
        if self._single_component:
            return {self._default_label: u.Quantity(self._norms[0], u.Hz)}
        else:
            return {l:u.Quantity(n, u.Hz, copy = None) for l,n in zip(self.labels,self._norms)}

    @property
    def ncomponents(self):
        return len(self._distributions)

    @property
    def axes(self):
        return self._axes

    @property
    def labels(self):
        return self._labels

    def set_norm(self, norm: Union[u.Quantity, Dict[str, u.Quantity]]):

        if self._single_component:
            if isinstance(norm, dict):
                self._norms[0] = norm[self._default_label].to_value(u.Hz)
            else:
                self._norms[0] = norm.to_value(u.Hz)
        else:
            # Multiple
            if not isinstance(norm, dict):
                raise TypeError("This a multi-component background. Provide labeled norm values in a dictionary")

            for label,norm_i in norm.items():
                if label not in self.labels:
                    raise ValueError(f"Norm {label} not in {self.labels}")

                self._norms[self.labels.index(label)] = norm_i.to_value(u.Hz)

        self._norm = sum(n for n in self._norms)

    def set_parameters(self, **parameters:u.Quantity) -> None:
        """
        Same keys as background components
        """

        self.set_norm(parameters)

    @property
    def parameters(self) -> Dict[str, u.Quantity]:
        return self.norms

class FreeNormBinnedBackground(FreeNormBackground, BinnedBackgroundInterface):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Cache
        self._expectation = None
        self._last_norm_values = None

    def expectation(self, copy:bool = True)->Histogram:
        """

        Parameters
        ----------
        copy:
            If True, it will return an array that the user if free to modify.
            Otherwise, it will result a reference, possible to the cache, that
            the user should not modify

        Returns
        -------

        """

        # Check if we can use the cache
        if self._expectation is None:
            # First call. Initialize
            self._expectation = Histogram(self.axes)

        elif self.norms == self._last_norm_values:
            # No changes. Use cache
            if copy:
                return self._expectation.copy()
            else:
                return self._expectation

        else:
            # First call or norms have change. Recalculate
            self._expectation.clear()

        # Compute expectation
        for label,bkg in self._distributions.items():
            norm = self._norms[self.labels.index(label)]
            self._expectation += bkg * norm * self._livetime

        # Cache. Regular copy is enough since norm values are float en not mutable
        self._last_norm_values = self.norms.copy()

        if copy:
            return self._expectation.copy()
        else:
            return self._expectation


class FreeNormSpectralBinnedBackground(FreeNormBinnedBackground):
    """
    Binned background with a free normalization per component plus, for
    the selected components, a spectral modulation along the measured
    energy axis (e.g. a power-law tilt, see
    :class:`~cosipy.background_estimation.spectral_shapes.PowerLawTilt`).

    For a component with label ``c``, shape weights ``w_c(Em)`` and
    normalized template ``D_c`` (sum = 1)::

        expectation_c = norm_c * livetime * D_c * w_c(Em) / sum(D_c * w_c(Em))

    i.e. the template is reweighted and then renormalized, so ``norm_c``
    keeps its meaning: the total rate (Hz) of the component.

    Parameters exposed (e.g. as 3ML nuisance parameters through
    ``ThreeMLPluginInterface``):

    - ``c``: the normalization (Hz), as in :class:`FreeNormBinnedBackground`
    - ``c_<suffix>``: the shape parameters, e.g. ``c_index``. For an unlabeled
      single component the shape parameters are ``bkg_<suffix>`` (e.g. ``bkg_index``).

    Default bounds for the shape parameters are available in
    :attr:`parameter_bounds`, and are used by ``ThreeMLPluginInterface`` to
    initialize the corresponding nuisance parameters.

    Parameters
    ----------
    distribution:
        Single template or dictionary of labeled templates
    sc_history:
        Spacecraft history, used for the livetime
    spectral_shapes:
        For a single (unlabeled) component, a single shape. For multiple
        components, a dictionary {label: shape}. Components without a shape
        only have a free normalization.
    copy:
        Copy the input templates
    energy_axis:
        Label of the measured energy axis
    """

    def __init__(self,
                 distribution: Union[Histogram, Dict[str, Histogram]],
                 sc_history: SpacecraftHistory,
                 spectral_shapes: Union[BackgroundSpectralShape, Dict[str, BackgroundSpectralShape], None] = None,
                 copy=True,
                 energy_axis: str = 'Em'):

        super().__init__(distribution, sc_history, copy=copy)

        if spectral_shapes is None:
            spectral_shapes = {}
        elif isinstance(spectral_shapes, BackgroundSpectralShape):
            if not self._single_component:
                raise TypeError("This is a multi-component background. "
                                "Provide the spectral shapes in a dictionary {label: shape}")
            spectral_shapes = {self._default_label: spectral_shapes}

        for label, shape in spectral_shapes.items():
            if label not in self.labels:
                raise ValueError(f"Spectral shape label {label} not in {self.labels}")
            if not isinstance(shape, BackgroundSpectralShape):
                raise TypeError(f"Spectral shape for {label} must be a BackgroundSpectralShape")

        self._shapes = dict(spectral_shapes)

        if self._shapes:
            if energy_axis not in self.axes.labels:
                raise ValueError(f"Background axes {tuple(self.axes.labels)} have no '{energy_axis}' axis")

            self._energy_axis = energy_axis

            edges = self.axes[energy_axis].edges
            self._energy_edges = edges.value if isinstance(edges, u.Quantity) else np.asarray(edges)

        # Current bare shape parameter values {label: {suffix: float}}
        # and the mapping full name -> (label, suffix)
        self._shape_params = {}
        self._shape_param_names = {}

        for label, shape in self._shapes.items():
            self._shape_params[label] = {}

            prefix = 'bkg' if self._single_component else label

            for suffix, value in shape.default_parameters.items():
                name = f"{prefix}_{suffix}"

                if name in self.labels or name in self._shape_param_names:
                    raise ValueError(f"Parameter name collision: {name}")

                self._shape_param_names[name] = (label, suffix)
                self._shape_params[label][suffix] = u.Quantity(value).to_value(u.dimensionless_unscaled)

        # Energy marginal of each modulated (normalized) template, used
        # to renormalize after reweighting
        self._energy_marginals = {label: np.asarray(self._distributions[label].project(self._energy_axis).contents)
                                  for label in self._shapes}

        self._last_parameter_values = None

    @property
    def shape_parameters(self) -> Dict[str, u.Quantity]:
        return {name: u.Quantity(self._shape_params[label][suffix], u.dimensionless_unscaled)
                for name, (label, suffix) in self._shape_param_names.items()}

    @property
    def parameters(self) -> Dict[str, u.Quantity]:
        return {**self.norms, **self.shape_parameters}

    @property
    def parameter_bounds(self) -> Dict[str, tuple]:
        """
        Suggested (min, max) bounds of the shape parameters, keyed by full
        parameter name. ``None`` means unbounded on that side.
        """
        bounds = {}

        for name, (label, suffix) in self._shape_param_names.items():
            shape_bounds = self._shapes[label].parameter_bounds
            if suffix in shape_bounds:
                bounds[name] = shape_bounds[suffix]

        return bounds

    def set_parameters(self, **parameters: u.Quantity) -> None:
        """
        Set any subset of the parameters (norms and/or shape parameters)
        """

        norms = {}

        for name, value in parameters.items():
            if name in self._shape_param_names:
                label, suffix = self._shape_param_names[name]
                self._shape_params[label][suffix] = u.Quantity(value).to_value(u.dimensionless_unscaled)
            elif name in self.labels:
                norms[name] = value
            else:
                raise ValueError(f"Unknown background parameter {name}. Available: {tuple(self.parameters)}")

        if norms:
            self.set_norm(norms)

    def _component_weights(self, label) -> np.ndarray:
        """
        Normalized weights along the energy axis (sum(D * w) = 1).

        Computed in log space so that extreme parameter values cannot
        overflow: the weighted template is always renormalized to the
        same total.
        """
        log_w = self._shapes[label].log_weights(self._energy_edges, **self._shape_params[label])

        marginal = self._energy_marginals[label]
        nonzero = marginal > 0

        if not np.all(np.isfinite(log_w[nonzero])):
            raise ValueError(f"Invalid spectral weights for background component {label} "
                             f"with parameters {self._shape_params[label]}")

        # log(sum_k w_k m_k), stable log-sum-exp over bins with content
        terms = log_w[nonzero] + np.log(marginal[nonzero])
        log_total = np.max(terms) + np.log(np.sum(np.exp(terms - np.max(terms))))

        # Empty Em bins don't contribute regardless of their weight
        weights = np.zeros_like(marginal, dtype=float)
        weights[nonzero] = np.exp(log_w[nonzero] - log_total)

        return weights

    def expectation(self, copy: bool = True) -> Histogram:
        """
        See :meth:`FreeNormBinnedBackground.expectation`
        """

        parameters = self.parameters

        if self._expectation is None:
            self._expectation = Histogram(self.axes)
        elif parameters == self._last_parameter_values:
            return self._expectation.copy() if copy else self._expectation
        else:
            self._expectation.clear()

        for label, bkg in self._distributions.items():

            norm = self._norms[self.labels.index(label)] * self._livetime

            if label in self._shapes:
                weights = self._component_weights(label) * norm
                self._expectation += bkg * self.axes.expand_dims(weights, self._energy_axis)
            else:
                self._expectation += bkg * norm

        self._last_parameter_values = parameters

        return self._expectation.copy() if copy else self._expectation


class FreeNormBackgroundInterpolatedDensityTimeTagEmCDS(FreeNormBackground, BackgroundDensityInterface):

    @property
    def event_type(self) -> Type[EventInterface]:
        return TimeTagEmCDSEventInSCFrameInterface

    def __init__(self,
                 data:TimeTagEmCDSEventDataInSCFrameInterface,
                 distribution:Union[Histogram, Dict[str, Histogram]],
                 sc_history:SpacecraftHistory,
                 copy=True,
                 batch_size = 100000,
                 *args,
                 **kwargs):

        super().__init__(distribution, sc_history,
                         copy=copy, *args, **kwargs)

        # We need the density per phase space for the specific measurement units TimeTagEmCDSEventInSCFrameInterface
        # Energy: keV
        # Phi: rad
        # PsiChi: sr (for the phase space. The axis is a HealpixAxis)
        # Time: seconds (taken into account by the norm (a rate) unit)

        psichi_frame = None

        for label,dist in self._distributions.items():

            dist = self._distributions[label] = dist.project('Em', 'Phi', 'PsiChi')

            dist.axes['Em'] = dist.axes['Em'].to(u.keV).to(None, copy=False, update=False)
            dist.axes['Phi'] = dist.axes['Phi'].to(u.rad).to(None, copy=False, update=False)

            energy_phase_space = dist.axes['Em'].widths
            phi_phase_space = dist.axes['Phi'].widths
            psichi_phase_space = dist.axes['PsiChi'].pixarea().to_value(u.sr)

            if psichi_frame is None:
                psichi_frame = dist.axes['PsiChi'].coordsys
            else:
                if psichi_frame != dist.axes['PsiChi'].coordsys:
                    raise ValueError("All PsiChi axes must be in the same frame")

            dist /= dist.axes.expand_dims(energy_phase_space, 'Em')
            dist /= dist.axes.expand_dims(phi_phase_space, 'Phi')
            dist /= psichi_phase_space

        # Compute the probabilities once and for all
        # TODO: account for livetime
        self._prob = [[] for _ in range(self.ncomponents)]

        for events_chunk in itertools_batched(data, batch_size):

            jd1, jd2, energy,phi, psichi_lon, psichi_lat  = np.asarray([[
                event.jd1,
                event.jd2,
                event.energy_keV,
                                                               event.scattering_angle_rad,
                                                               event.scattered_lon_rad_sc,
                                                               event.scattered_lat_rad_sc]
                                               for event in events_chunk], dtype=float).transpose()

            times = Time(jd1, jd2, format = 'jd')

            # Transform local to inertial
            sc_psichi_coord = SkyCoord(psichi_lon, psichi_lat, unit=u.rad, frame=SpacecraftFrame())
            sc_psichi_vec = sc_psichi_coord.cartesian.xyz.value
            attitudes = sc_history.interp_attitude(times).transform_to(psichi_frame)
            inertial_psichi_vec = attitudes.rot.apply(sc_psichi_vec.transpose())
            inertial_psichi_sph = UnitSphericalRepresentation.from_cartesian(CartesianRepresentation(*inertial_psichi_vec.transpose()))
            inertial_psichi_coord = SkyCoord(inertial_psichi_sph, frame = psichi_frame)

            for label,dist in self._distributions.items():
                prob = dist.interp(energy, phi, inertial_psichi_coord)
                self._prob[self.labels.index(label)].extend(prob)

        self._prob = np.asarray(self._prob)

    def expected_counts(self) -> float:
        """
        Total expected counts
        """
        return self._livetime * self._norm

    def expectation_density(self) -> Iterable[float]:
        """
        Return the expected number of counts density from the start-th
        event to the stop-th event. This equals the event probabiliy
        times the number of events

        """

        # Multiply each probability by the norm, and then sum
        return np.tensordot(self._prob, self._norms, axes = (0,0))
