import logging
logger = logging.getLogger(__name__)

from typing import Iterable

import numpy as np
import astropy.units as u
from astropy.units import Quantity
from astropy.coordinates import SkyCoord, Angle, UnitSphericalRepresentation
from scoords import SpacecraftFrame

from cosipy.interfaces.data_interface import (
    EventDataWithScatteringAngleInterface,
    ComptonDataSpaceInGalFrameEventDataInterface,
    ComptonDataSpaceInSCFrameEventDataInterface,
    is_single_event,
)
from cosipy.interfaces.event_selection import EventSelectorInterface
from cosipy.util.iterables import asarray


class ARMSelector(EventSelectorInterface):
    """
    Angular Resolution Measure (ARM) cut.

    For a Compton event, the ARM is the difference between the angle
    separating the scattered-photon direction (psichi) from the source
    direction, and the measured Compton scattering angle phi:

    .. math::

        \\mathrm{ARM} = \\angle(\\hat{\\psi\\chi}, \\hat{s}) - \\varphi

    This follows the definition of ``MComptonEvent::GetARMGamma`` in
    MEGAlib/mimrec::

        ARM = (C1 - C2).Angle(Source - C1) - Phi

    where in cosipy psichi is the unit vector along ``C1 - C2`` (i.e.
    ``-Dg`` in MEGAlib), and the source is assumed to be in the far
    field (``Source - C1`` is the source direction).

    The ARM is bounded to ``[-phi, pi - phi]``. A negative ARM means
    the measured scattering angle is larger than the one that would
    put the cone on the source, and vice versa.

    Events are kept if ``arm_min <= ARM <= arm_max``. By default the
    cut is symmetric: ``|ARM| <= arm_max``.
    """

    _supported_frames = ('galactic', 'sc')

    def __init__(self,
                 source: SkyCoord,
                 arm_max: Quantity = None,
                 arm_min: Quantity = None,
                 frame: str = 'galactic'):
        """
        Parameters
        ----------
        source: SkyCoord
            Source position (far field).
            - With ``frame='galactic'``, any celestial frame is accepted
              (ICRS, Galactic, ...); it is transformed to Galactic.
            - With ``frame='sc'``, it must be in the
              ``scoords.SpacecraftFrame``, i.e. a direction fixed with
              respect to the instrument (e.g. a simulation without
              attitude).
        arm_max: Quantity (angle)
            Upper edge of the ARM window [inclusive]. If ``arm_min`` is
            not given the cut is symmetric, ``|ARM| <= arm_max``.
            Default: no upper bound.
        arm_min: Quantity (angle)
            Lower edge of the ARM window [inclusive]. Default:
            ``-arm_max``.
        frame: str
            Which psichi coordinates of the events to use:
            ``'galactic'`` (``scattered_lon/lat_rad_gal``, the default)
            or ``'sc'`` (``scattered_lon/lat_rad_sc``). The events must
            provide the corresponding interface.
        """

        frame = str(frame).lower()

        if frame not in self._supported_frames:
            raise ValueError(f"frame must be one of {self._supported_frames}, got '{frame}'")

        self._frame = frame

        # Data type needed by this instance. Used by the base class to wrap
        # single events, and by ChainEventSelectors.
        if frame == 'galactic':
            self.event_data_type = ComptonDataSpaceInGalFrameEventDataInterface
        else:
            self.event_data_type = ComptonDataSpaceInSCFrameEventDataInterface

        # Source direction as a cartesian unit vector in the chosen frame
        self._source = self._standardize_source(source, frame)

        sph = self._source.represent_as(UnitSphericalRepresentation)
        lon = sph.lon.to_value(u.rad)
        lat = sph.lat.to_value(u.rad)

        self._source_vec = np.array([np.cos(lat) * np.cos(lon),
                                     np.cos(lat) * np.sin(lon),
                                     np.sin(lat)], dtype=np.float64)

        # ARM window
        if arm_max is None:
            arm_max_rad = np.inf
        else:
            arm_max_rad = float(Quantity(arm_max).to_value(u.rad))

        if arm_min is None:
            if arm_max_rad <= 0:
                raise ValueError("For a symmetric ARM cut, arm_max must be positive.")
            arm_min_rad = -arm_max_rad
        else:
            arm_min_rad = float(Quantity(arm_min).to_value(u.rad))

        if not arm_min_rad < arm_max_rad:
            raise ValueError(f"arm_min ({arm_min_rad} rad) must be smaller than arm_max ({arm_max_rad} rad).")

        self._arm_min_rad = arm_min_rad
        self._arm_max_rad = arm_max_rad

    @staticmethod
    def _standardize_source(source: SkyCoord, frame: str) -> SkyCoord:

        if not isinstance(source, SkyCoord):
            raise TypeError(f"source must be a SkyCoord, got {type(source)}")

        if not source.isscalar:
            raise ValueError("source must be a single (scalar) SkyCoord.")

        if frame == 'galactic':

            if isinstance(source.frame, SpacecraftFrame):
                if getattr(source.frame, 'attitude', None) is None:
                    raise ValueError("The source is in the SpacecraftFrame without an attitude, "
                                     "it cannot be converted to Galactic coordinates. "
                                     "Use frame='sc' instead.")

            return source.transform_to('galactic')

        else:

            if not isinstance(source.frame, SpacecraftFrame):
                raise ValueError("With frame='sc', the source must be given in the SpacecraftFrame "
                                 "(e.g. SkyCoord(lon, lat, frame=SpacecraftFrame())). "
                                 "For a celestial source use frame='galactic'.")

            return source

    @property
    def source(self) -> SkyCoord:
        """Source direction, in the frame used for the cut."""
        return self._source

    @property
    def frame(self) -> str:
        """'galactic' or 'sc'."""
        return self._frame

    @property
    def arm_min(self) -> Angle:
        """Lower edge of the ARM window."""
        return Angle(self._arm_min_rad, u.rad).to(u.deg)

    @property
    def arm_max(self) -> Angle:
        """Upper edge of the ARM window."""
        return Angle(self._arm_max_rad, u.rad).to(u.deg)

    @staticmethod
    def _arm_rad(source_vec: np.ndarray,
                 phi_rad: np.ndarray,
                 lon_rad: np.ndarray,
                 lat_rad: np.ndarray) -> np.ndarray:
        """
        Vectorized ARM computation (radians).

        The angle between psichi and the source uses atan2(|a x b|, a . b),
        which is numerically stable also close to 0 and pi (arccos is not).
        """

        cos_lat = np.cos(lat_rad)
        psichi = np.stack([cos_lat * np.cos(lon_rad),
                           cos_lat * np.sin(lon_rad),
                           np.sin(lat_rad)], axis=-1)

        dot = psichi @ source_vec
        cross_norm = np.linalg.norm(np.cross(psichi, source_vec), axis=-1)

        return np.arctan2(cross_norm, dot) - phi_rad

    def _get_columns(self, events: EventDataWithScatteringAngleInterface):

        phi = asarray(events.scattering_angle_rad, dtype=np.float64, force_dtype=False)

        if self._frame == 'galactic':
            lon = asarray(events.scattered_lon_rad_gal, dtype=np.float64, force_dtype=False)
            lat = asarray(events.scattered_lat_rad_gal, dtype=np.float64, force_dtype=False)
        else:
            lon = asarray(events.scattered_lon_rad_sc, dtype=np.float64, force_dtype=False)
            lat = asarray(events.scattered_lat_rad_sc, dtype=np.float64, force_dtype=False)

        return (np.asarray(phi, dtype=np.float64),
                np.asarray(lon, dtype=np.float64),
                np.asarray(lat, dtype=np.float64))

    def compute_arm_rad(self, events) -> np.ndarray:
        """
        ARM of each event, in radians, as a plain numpy array.

        Parameters
        ----------
        events: EventDataInterface or a single EventInterface
            Must provide the scattering angle and the psichi coordinates
            in the frame of this selector.
        """

        if is_single_event(events):
            events = self.event_data_type.from_event(events)

        phi, lon, lat = self._get_columns(events)

        return self._arm_rad(self._source_vec, phi, lon, lat)

    def compute_arm(self, events) -> Angle:
        """
        ARM of each event, as an Angle in degrees. See compute_arm_rad().

        Useful to look at the ARM distribution before choosing the cut.
        """
        return Angle(self.compute_arm_rad(events), u.rad).to(u.deg)

    def _select(self, events: EventDataWithScatteringAngleInterface,
                early_stop: bool = True) -> Iterable[bool]:

        arm = self.compute_arm_rad(events)

        return (arm >= self._arm_min_rad) & (arm <= self._arm_max_rad)

    def __repr__(self):
        sph = self._source.represent_as(UnitSphericalRepresentation)
        return (f"ARMSelector(source=(lon={sph.lon.to_value(u.deg):.3f} deg, "
                f"lat={sph.lat.to_value(u.deg):.3f} deg, frame='{self._frame}'), "
                f"arm_min={self.arm_min.to_value(u.deg):.3f} deg, "
                f"arm_max={self.arm_max.to_value(u.deg):.3f} deg)")
