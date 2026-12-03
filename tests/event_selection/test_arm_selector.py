import numpy as np
import pytest
import astropy.units as u
from astropy.coordinates import SkyCoord
from scoords import SpacecraftFrame

from cosipy.data_io.EmCDSUnbinnedData import (
    EmCDSEventDataInSCAndGalFrameFromArrays,
    EmCDSEventDataInSCFrameFromArrays,
    EmCDSEventInSCAndGalFrame,
)
from cosipy.event_selection import ARMSelector, ChainEventSelectors, EnergySelector
from cosipy.polarization import StereographicConvention
from cosipy.response.relative_coordinates import RelativeCDSCoordinates
from cosipy.util.iterables import asarray


def _lonlat_to_vec(lon, lat):
    return np.array([np.cos(lat) * np.cos(lon),
                     np.cos(lat) * np.sin(lon),
                     np.sin(lat)])


def _vec_to_lonlat(vec):
    lon = np.arctan2(vec[1], vec[0])
    lat = np.arcsin(np.clip(vec[2], -1, 1))
    return lon, lat


def _make_psichi(source_vec, phi, arm, az):
    """
    Build psichi directions sitting at an angular distance (phi + arm)
    from the source direction, at azimuth az around it.
    Returns lon, lat [rad].
    """
    # Orthonormal basis around the source
    helper = np.array([0., 0., 1.]) if abs(source_vec[2]) < 0.9 else np.array([1., 0., 0.])
    px = np.cross(helper, source_vec)
    px /= np.linalg.norm(px)
    py = np.cross(source_vec, px)

    theta = phi + arm
    vec = (source_vec[:, None] * np.cos(theta)
           + np.sin(theta) * (px[:, None] * np.cos(az) + py[:, None] * np.sin(az)))

    return _vec_to_lonlat(vec)


# Source and synthetic events with known ARM
source_gal = SkyCoord(l=21.29 * u.deg, b=-42.38 * u.deg, frame='galactic')
source_gal_vec = _lonlat_to_vec(source_gal.l.rad, source_gal.b.rad)

source_sc = SkyCoord(lon=10 * u.deg, lat=70 * u.deg, frame=SpacecraftFrame())
source_sc_vec = _lonlat_to_vec(source_sc.lon.rad, source_sc.lat.rad)

rng = np.random.default_rng(42)
nevents = 1000
# Keep phi + arm inside [0, pi] so that the ARM is physical
phi = rng.uniform(np.deg2rad(25), np.deg2rad(150), nevents)
arm = rng.uniform(-np.deg2rad(20), np.deg2rad(20), nevents)
az = rng.uniform(-np.pi, np.pi, nevents)
energy = rng.uniform(100, 5000, nevents)

lon_gal, lat_gal = _make_psichi(source_gal_vec, phi, arm, az)
lon_sc, lat_sc = _make_psichi(source_sc_vec, phi, arm, az)


def _gal_events(selection=None):
    return EmCDSEventDataInSCAndGalFrameFromArrays(energy, lon_sc, lat_sc,
                                                  lon_gal, lat_gal, phi,
                                                  selection=selection)


def _sc_events(selection=None):
    return EmCDSEventDataInSCFrameFromArrays(energy, lon_sc, lat_sc, phi,
                                             selection=selection)


def test_compute_arm_galactic():
    selector = ARMSelector(source_gal)

    np.testing.assert_allclose(selector.compute_arm_rad(_gal_events()), arm, atol=1e-9)
    np.testing.assert_allclose(selector.compute_arm(_gal_events()).to_value(u.rad), arm, atol=1e-9)


def test_compute_arm_source_in_other_celestial_frame():
    # Same source given in ICRS, it is transformed to galactic internally
    selector = ARMSelector(source_gal.icrs)

    np.testing.assert_allclose(selector.compute_arm_rad(_gal_events()), arm, atol=1e-7)


def test_compute_arm_sc():
    selector = ARMSelector(source_sc, frame='sc')

    np.testing.assert_allclose(selector.compute_arm_rad(_sc_events()), arm, atol=1e-9)


def test_arm_convention_matches_relative_coordinates():
    """
    cosipy's RelativeCDSCoordinates (used by the responses) places psichi
    at an angular distance phi + arm from the source. Check we agree.
    """
    # Bare vectors are taken as-is (no frame transformation)
    source_vecs = np.repeat(source_gal_vec[:, None], nevents, axis=1)
    relcoords = RelativeCDSCoordinates(source_vecs, StereographicConvention())
    psichi_vec = np.asarray(relcoords.to_cds(phi + arm, az))
    lon, lat = _vec_to_lonlat(psichi_vec)

    events = EmCDSEventDataInSCAndGalFrameFromArrays(energy, lon_sc, lat_sc,
                                                    lon, lat, phi)

    selector = ARMSelector(source_gal)

    np.testing.assert_allclose(selector.compute_arm_rad(events), arm, atol=1e-7)


def test_arm_physical_bounds():
    # Psichi exactly on the source -> ARM = -phi. Opposite -> ARM = pi - phi
    phi_ = np.array([0.3, 1.0, 2.0])
    lon, lat = _vec_to_lonlat(np.repeat(source_gal_vec[:, None], 3, axis=1))
    olon, olat = _vec_to_lonlat(-np.repeat(source_gal_vec[:, None], 3, axis=1))

    selector = ARMSelector(source_gal)

    on = EmCDSEventDataInSCAndGalFrameFromArrays(np.ones(3), lon, lat, lon, lat, phi_)
    opp = EmCDSEventDataInSCAndGalFrameFromArrays(np.ones(3), olon, olat, olon, olat, phi_)

    np.testing.assert_allclose(selector.compute_arm_rad(on), -phi_, atol=1e-7)
    np.testing.assert_allclose(selector.compute_arm_rad(opp), np.pi - phi_, atol=1e-7)


def test_symmetric_cut():
    arm_max = 5 * u.deg
    selector = ARMSelector(source_gal, arm_max=arm_max)

    mask = asarray(selector.select(_gal_events()), dtype=bool)
    expected = np.abs(arm) <= arm_max.to_value(u.rad)

    assert np.array_equal(mask, expected)
    assert 0 < np.count_nonzero(mask) < nevents

    assert u.isclose(selector.arm_min, -arm_max)
    assert u.isclose(selector.arm_max, arm_max)


def test_asymmetric_cut():
    selector = ARMSelector(source_gal, arm_min=-2 * u.deg, arm_max=8 * u.deg)

    mask = asarray(selector.select(_gal_events()), dtype=bool)
    expected = (arm >= np.deg2rad(-2)) & (arm <= np.deg2rad(8))

    assert np.array_equal(mask, expected)


def test_default_keeps_everything():
    selector = ARMSelector(source_gal)

    mask = asarray(selector.select(_gal_events()), dtype=bool)

    assert np.all(mask)


def test_cut_applied_on_data_loading():
    selector = ARMSelector(source_gal, arm_max=5 * u.deg)

    data = _gal_events(selection=selector)

    assert data.nevents == np.count_nonzero(np.abs(arm) <= np.deg2rad(5))
    assert np.all(np.abs(selector.compute_arm(data)) <= 5 * u.deg)


def test_single_event():
    selector = ARMSelector(source_gal, arm_max=5 * u.deg)

    for i in range(20):
        event = EmCDSEventInSCAndGalFrame(energy[i], phi[i],
                                          lon_sc[i], lat_sc[i],
                                          lon_gal[i], lat_gal[i])

        assert selector.select(event) == (abs(arm[i]) <= np.deg2rad(5))


def test_chain_with_energy_selector():
    arm_selector = ARMSelector(source_gal, arm_max=5 * u.deg)
    energy_selector = EnergySelector([500, 2000] * u.keV)

    chain = ChainEventSelectors(arm_selector, energy_selector)

    mask = asarray(chain.select(_gal_events()), dtype=bool)
    expected = (np.abs(arm) <= np.deg2rad(5)) & (energy >= 500) & (energy < 2000)

    assert np.array_equal(mask, expected)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        ARMSelector(source_gal, frame='icrs')

    with pytest.raises(ValueError):
        # symmetric cut needs a positive arm_max
        ARMSelector(source_gal, arm_max=-1 * u.deg)

    with pytest.raises(ValueError):
        ARMSelector(source_gal, arm_min=5 * u.deg, arm_max=1 * u.deg)

    with pytest.raises(ValueError):
        # celestial source with frame='sc'
        ARMSelector(source_gal, frame='sc')

    with pytest.raises(ValueError):
        # spacecraft-frame source without attitude cannot go to galactic
        ARMSelector(source_sc, frame='galactic')

    with pytest.raises(ValueError):
        # Non-scalar source
        ARMSelector(SkyCoord(l=[0, 1] * u.deg, b=[0, 1] * u.deg, frame='galactic'))

    with pytest.raises(TypeError):
        ARMSelector((0, 0))


def test_repr():
    assert "ARMSelector" in repr(ARMSelector(source_gal, arm_max=5 * u.deg))
