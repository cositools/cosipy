import logging

import healpy as hp
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import GCRS, CartesianRepresentation, SkyCoord
from astropy.time import Time
from histpy import Histogram
from scipy.spatial.transform import Rotation
from scoords import Attitude
from yayc import Configurator

from cosipy.image_deconvolution import (
    AllSkyImageModel,
    DataInterfaceCollection,
    RichardsonLucyAdvanced,
)
from cosipy.interfaces.unbinned_image_data_interface_mono import (
    UnbinnedImageDataInterfaceMono,
)
from cosipy.spacecraftfile import SpacecraftHistory

NSIDE = 2
NPIX = hp.nside2npix(NSIDE)
N_INTERVALS = 20
INTERVAL_S = 60.0
ENERGY = 511 * u.keV
ENERGY_EDGES = [505.0, 517.0]


class FakeIRF:
    """Smooth, direction-dependent IRF that records the energies it is asked for."""

    def __init__(self):
        self.energies = []

    def effective_area_cm2(self, photons):
        self.energies.append(np.asarray(photons.energy_keV))
        lat = np.asarray(photons.direction_lat_rad_sc)
        return 100.0 + 50.0 * np.sin(lat)

    def differential_effective_area_cm2(self, photons, events):
        return 0.5 * self.effective_area_cm2(photons)


class FakeEvents:
    def __init__(self, times):
        self.nevents = len(times)
        self.jd1 = times.jd1
        self.jd2 = times.jd2


class FakeBackground:
    """Background object that, like the real ones, yields a plain iterable."""

    def __init__(self, density, total):
        self._density = density
        self._total = total

    def expectation_density(self):
        return (d for d in self._density)

    def expected_counts(self):
        return self._total


def make_history(frame="galactic", live_fraction=None, location_axis=(1.0, 0.0, 0.0)):
    obstime = Time("2028-01-01T00:00:00", scale="utc") + np.arange(N_INTERVALS + 1) * INTERVAL_S * u.s

    rotvec = np.outer(np.linspace(0, 1, N_INTERVALS + 1), [0.3, 0.2, 1.0])
    attitude = Attitude(Rotation.from_rotvec(rotvec), frame="galactic").transform_to(frame)

    xyz = np.outer(location_axis, np.full(N_INTERVALS + 1, 6378.0 + 530.0))
    location = GCRS(CartesianRepresentation(*xyz, unit=u.km), obstime=obstime)

    if live_fraction is None:
        live_fraction = np.ones(N_INTERVALS)
    livetime = live_fraction * INTERVAL_S * u.s

    return SpacecraftHistory(obstime, attitude, location, livetime)


def make_events(sc_history, n=50, seed=1):
    offsets = np.sort(np.random.default_rng(seed).uniform(1, N_INTERVALS * INTERVAL_S - 1, n))
    offsets[1] = offsets[0]  # a repeated timestamp
    return FakeEvents(sc_history.tstart + offsets * u.s)


def make_interface(sc_history, events, irf=None, **kwargs):
    return UnbinnedImageDataInterfaceMono(
        irf=FakeIRF() if irf is None else irf,
        events=events,
        nside=NSIDE,
        sc_history=sc_history,
        energy=ENERGY,
        energy_edges=ENERGY_EDGES,
        **kwargs,
    )


def occluded_pixels(location_axis):
    npix = hp.nside2npix(NSIDE)
    theta, phi = hp.pix2ang(NSIDE, np.arange(npix))
    icrs = SkyCoord(phi, np.pi / 2 - theta, unit=u.rad, frame="galactic").transform_to("icrs")
    min_angle_cos = -np.sqrt(1 - (6378.0 / (6378.0 + 530.0)) ** 2)
    return icrs.cartesian.xyz.value.T @ np.asarray(location_axis) <= min_angle_cos


def test_attitude_frame_does_not_matter():
    sc_gal = make_history(frame="galactic")
    sc_icrs = make_history(frame="icrs")
    assert not np.allclose(sc_gal.attitude.as_matrix(), sc_icrs.attitude.as_matrix())

    # Events on the timestamps themselves.  SpacecraftHistory's SLERP ignores
    # the quaternion sign, so between timestamps the interpolated attitude
    # depends on the frame -- a separate issue from the one tested here.
    events = FakeEvents(sc_gal.obstime[1:-1])
    gal = make_interface(sc_gal, events)
    icrs = make_interface(sc_icrs, events)

    np.testing.assert_allclose(icrs.response_matrix, gal.response_matrix, rtol=1e-6)
    np.testing.assert_allclose(
        icrs.exposure_map.contents, gal.exposure_map.contents, rtol=1e-6
    )


def test_earth_occultation():
    axis = (0.0, 0.0, 1.0)
    occluded = occluded_pixels(axis)
    assert occluded.any() and not occluded.all()

    sc_history = make_history(location_axis=axis)
    interface = make_interface(sc_history, make_events(sc_history))

    exposure = np.asarray(interface.exposure_map.contents)[:, 0]
    assert np.all(exposure[occluded] == 0)
    assert np.all(exposure[~occluded] > 0)

    assert np.all(interface.response_matrix[occluded] == 0)
    assert np.all(interface.response_matrix[~occluded] > 0)


@pytest.mark.parametrize("n_time_samples", [5000, 7])
def test_earth_occultation_can_be_disabled(n_time_samples):
    axis = (0.0, 0.0, 1.0)
    occluded = occluded_pixels(axis)

    sc_history = make_history(location_axis=axis)
    events = make_events(sc_history)
    # 7 < N_INTERVALS: the exposure is integrated in chunks, so the
    # occultation-free livetime is summed per chunk too.
    blocked = make_interface(sc_history, events, n_time_samples=n_time_samples)
    visible = make_interface(
        sc_history, events, n_time_samples=n_time_samples, earth_occultation=False
    )

    exposure = np.asarray(visible.exposure_map.contents)[:, 0]
    assert np.all(exposure > 0)
    assert np.all(visible.response_matrix > 0)

    # Pixels the Earth never blocks are unaffected.
    np.testing.assert_allclose(
        exposure[~occluded], np.asarray(blocked.exposure_map.contents)[~occluded, 0]
    )
    np.testing.assert_allclose(
        visible.response_matrix[~occluded], blocked.response_matrix[~occluded]
    )


@pytest.mark.parametrize("n_time_samples", [5000, 7])
def test_live_fraction(n_time_samples):
    live_fraction = np.linspace(0.2, 1.0, N_INTERVALS)

    sc_full = make_history()
    sc_dead = make_history(live_fraction=live_fraction)
    events = make_events(sc_full)

    full = make_interface(sc_full, events)
    dead = make_interface(sc_dead, events)

    # Each event's density scales with the live fraction of its interval.
    interval = ((events.jd1 - sc_full.tstart.jd1 + events.jd2 - sc_full.tstart.jd2)
                * 86400 // INTERVAL_S).astype(int)
    np.testing.assert_allclose(
        dead.response_matrix, full.response_matrix * live_fraction[interval], rtol=1e-6
    )

    # Uniform dead time scales the exposure, also when intervals are chunked.
    half = make_interface(make_history(live_fraction=np.full(N_INTERVALS, 0.5)), events)
    np.testing.assert_allclose(
        half._build_exposure_map(n_time_samples).contents,
        0.5 * full._build_exposure_map(n_time_samples).contents,
        rtol=1e-6,
    )


def test_irf_evaluated_at_line_energy():
    sc_history = make_history()
    irf = FakeIRF()
    interface = make_interface(sc_history, make_events(sc_history), irf=irf)
    interface.response_matrix
    interface.exposure_map

    assert np.all(np.concatenate(irf.energies) == ENERGY.to_value(u.keV))


def test_energy_outside_edges():
    sc_history = make_history()
    with pytest.raises(ValueError):
        UnbinnedImageDataInterfaceMono(
            irf=FakeIRF(), events=make_events(sc_history), nside=NSIDE,
            sc_history=sc_history, energy=600 * u.keV, energy_edges=ENERGY_EDGES,
        )


def test_model_units_are_converted():
    sc_history = make_history()
    interface = make_interface(sc_history, make_events(sc_history))
    flux = np.random.default_rng(2).uniform(1, 2, (hp.nside2npix(NSIDE), 1))

    cm = Histogram(interface.model_axes, contents=flux, unit="1/(cm2 s sr)")
    m = Histogram(interface.model_axes, contents=flux * 1e4, unit="1/(m2 s sr)")

    np.testing.assert_allclose(
        interface.calc_source_expectation(m).contents,
        interface.calc_source_expectation(cm).contents,
        rtol=1e-10,
    )


def test_expected_total_and_log_likelihood():
    sc_history = make_history()
    events = make_events(sc_history)
    bkg_density = np.full(events.nevents, 0.01)
    interface = make_interface(
        sc_history, events, background_models={"bkg": (bkg_density, 30.0)}
    )
    flux = np.full(hp.nside2npix(NSIDE), 1e-3)

    expectation = np.asarray(interface.calc_expectation(flux, {"bkg": 2.0}).contents)
    exposure = np.asarray(interface.exposure_map.contents)[:, 0]

    expected_total = exposure @ flux + 2.0 * 30.0
    assert expectation[interface._i_norm] == pytest.approx(expected_total)

    density = expectation[: events.nevents]
    assert interface.calc_log_likelihood(expectation) == pytest.approx(
        np.sum(np.log(density)) - expected_total
    )

    livetime = N_INTERVALS * INTERVAL_S
    assert interface.background_rate("bkg", 2.0).to_value(u.Hz) == pytest.approx(60.0 / livetime)


def test_events_outside_history_raise():
    sc_history = make_history()
    offsets = np.array([10.0, 20.0, N_INTERVALS * INTERVAL_S + 5.0])
    events = FakeEvents(sc_history.tstart + offsets * u.s)

    with pytest.raises(ValueError, match="1 of 3 events"):
        make_interface(sc_history, events)


@pytest.mark.parametrize("n_time_samples", [5000, 7])
@pytest.mark.parametrize("max_photons", [1, 100])
def test_exposure_does_not_depend_on_batching(monkeypatch, n_time_samples, max_photons):
    sc_history = make_history(location_axis=(0.0, 0.0, 1.0))
    interface = make_interface(sc_history, make_events(sc_history))
    whole = interface._build_exposure_map(n_time_samples).contents

    # 1 sends one pixel per IRF call; 100 leaves a short last block.
    monkeypatch.setattr(
        "cosipy.interfaces.unbinned_image_data_interface_mono._MAX_PHOTONS_PER_CALL",
        max_photons,
    )
    batched = interface._build_exposure_map(n_time_samples).contents

    np.testing.assert_allclose(batched, whole, rtol=1e-12)


def test_n_time_samples_reaches_exposure_map():
    sc_history = make_history()
    interface = make_interface(sc_history, make_events(sc_history), n_time_samples=7)

    sampled = interface.exposure_map.contents
    np.testing.assert_array_equal(sampled, interface._build_exposure_map(7).contents)
    assert not np.allclose(sampled, interface._build_exposure_map(N_INTERVALS).contents)


def test_background_model_object_matches_pair():
    sc_history = make_history()
    events = make_events(sc_history)
    density = np.linspace(0.01, 0.02, events.nevents)

    from_object = make_interface(
        sc_history, events, background_models={"bkg": FakeBackground(density, 30.0)}
    )
    from_pair = make_interface(sc_history, events, background_models={"bkg": (density, 30.0)})

    np.testing.assert_array_equal(
        from_object.bkg_model("bkg").contents, from_pair.bkg_model("bkg").contents
    )
    assert from_object.summed_bkg_model("bkg") == 30.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"exposure_map": np.ones(5)},
        {"response_matrix": np.ones((5, 5))},
        {"background_models": {"bkg": (np.ones(3), 1.0)}},
        {"energy_edges": [505.0, 511.0, 517.0]},
        {"energy_edges": 511.0},
    ],
)
def test_wrong_shapes_raise(kwargs):
    sc_history = make_history()
    kwargs = {"energy_edges": ENERGY_EDGES, **kwargs}

    with pytest.raises(ValueError):
        UnbinnedImageDataInterfaceMono(
            irf=FakeIRF(), events=make_events(sc_history), nside=NSIDE,
            sc_history=sc_history, energy=ENERGY, **kwargs,
        )


@pytest.mark.parametrize("event_fraction", [0.0, -0.5, 1.5])
def test_event_fraction_out_of_range_raises(event_fraction):
    sc_history = make_history()

    with pytest.raises(ValueError, match="event_fraction must be in"):
        make_interface(sc_history, make_events(sc_history), event_fraction=event_fraction)


def test_event_fraction_scales_totals_not_densities():
    sc_history = make_history()
    events = make_events(sc_history)
    exposure = np.linspace(1.0, 2.0, NPIX)  # cm2 s sr, over the whole history
    bkg_density = np.full(events.nevents, 0.01)
    kwargs = dict(exposure_map=exposure, background_models={"bkg": (bkg_density, 30.0)})

    full = make_interface(sc_history, events, **kwargs)
    quarter = make_interface(sc_history, events, event_fraction=0.25, **kwargs)

    # A supplied exposure map is used as given, times the kept fraction.
    np.testing.assert_array_equal(np.asarray(full.exposure_map.contents)[:, 0], exposure)
    np.testing.assert_allclose(np.asarray(quarter.exposure_map.contents)[:, 0], 0.25 * exposure)

    # Background: the total is scaled, the per-event density is not.
    assert quarter.summed_bkg_model("bkg") == pytest.approx(0.25 * 30.0)
    np.testing.assert_array_equal(
        np.asarray(quarter.bkg_model("bkg").contents)[: events.nevents], bkg_density
    )

    # Source: the per-event densities are unchanged; Lambda is scaled.
    flux = np.full(NPIX, 1e-3)
    e_full = np.asarray(full.calc_source_expectation(flux).contents)
    e_quarter = np.asarray(quarter.calc_source_expectation(flux).contents)
    np.testing.assert_allclose(e_quarter[: events.nevents], e_full[: events.nevents])
    assert e_quarter[quarter._i_norm] == pytest.approx(0.25 * e_full[full._i_norm])

    # background_rate reports the rate before thinning.
    assert quarter.background_rate("bkg").to_value(u.Hz) == pytest.approx(
        full.background_rate("bkg").to_value(u.Hz)
    )


def test_precomputed_response_matrix_skips_the_irf():
    sc_history = make_history()
    events = make_events(sc_history)
    built = make_interface(sc_history, events)

    irf = FakeIRF()
    cached = make_interface(
        sc_history,
        events,
        irf=irf,
        response_matrix=built.response_matrix,
        exposure_map=np.asarray(built.exposure_map.contents)[:, 0],
    )

    flux = np.random.default_rng(3).uniform(1e-4, 1e-3, NPIX)
    np.testing.assert_allclose(
        cached.calc_source_expectation(flux).contents,
        built.calc_source_expectation(flux).contents,
    )
    assert irf.energies == []  # neither the response nor the exposure was rebuilt


def test_events_in_dead_intervals_warn(caplog):
    live_fraction = np.ones(N_INTERVALS)
    live_fraction[0] = 0.0
    sc_history = make_history(live_fraction=live_fraction)
    # Two events in the dead first interval, two in live ones.
    events = FakeEvents(sc_history.tstart + np.array([10.0, 20.0, 100.0, 200.0]) * u.s)

    with caplog.at_level(logging.WARNING, logger="cosipy.interfaces.unbinned_image_data_interface_mono"):
        interface = make_interface(sc_history, events, earth_occultation=False)

    assert "2 events fall in zero-livetime intervals" in caplog.text

    # The sky cannot produce them; it can produce the others.
    assert np.all(interface.response_matrix[:, :2] == 0)
    assert np.all(interface.response_matrix[:, 2:] > 0)


def test_occultation_needs_two_distinct_event_times():
    sc_history = make_history()
    events = FakeEvents(sc_history.tstart + np.full(3, 100.0) * u.s)

    with pytest.raises(ValueError, match="at least two distinct timestamps"):
        make_interface(sc_history, events)

    # Without occultation the spacecraft location is never needed.
    interface = make_interface(sc_history, events, earth_occultation=False)
    assert interface.response_matrix.shape == (NPIX, 3)


def test_model_with_wrong_pixel_count_raises():
    sc_history = make_history()
    interface = make_interface(sc_history, make_events(sc_history))

    with pytest.raises(ValueError, match=f"model must have {NPIX} pixels"):
        interface.calc_source_expectation(np.ones(hp.nside2npix(2 * NSIDE)))


def test_dataspace_histograms_with_units_are_accepted():
    sc_history = make_history()
    events = make_events(sc_history)
    interface = make_interface(
        sc_history, events, background_models={"bkg": (np.full(events.nevents, 0.01), 30.0)}
    )
    values = np.random.default_rng(4).uniform(0.5, 1.5, events.nevents + 1)

    plain = Histogram(interface.data_axes, contents=values)
    with_unit = Histogram(interface.data_axes, contents=values, unit=u.dimensionless_unscaled)
    assert hasattr(with_unit.contents, "unit")

    np.testing.assert_allclose(
        interface.calc_T_product(with_unit).contents, interface.calc_T_product(plain).contents
    )
    assert interface.calc_bkg_model_product("bkg", with_unit) == pytest.approx(
        interface.calc_bkg_model_product("bkg", plain)
    )
    assert interface.calc_log_likelihood(with_unit) == pytest.approx(
        interface.calc_log_likelihood(plain)
    )


def test_richardson_lucy_end_to_end():
    """The Lambda bin survives the RL steps, the accelerator and the
    background fit, and the likelihood never decreases."""

    sc_history = make_history()
    events = make_events(sc_history, n=200)
    interface = make_interface(
        sc_history, events, background_models={"bkg": (np.full(events.nevents, 0.01), 30.0)}
    )

    model = AllSkyImageModel(NSIDE, u.Quantity(ENERGY_EDGES, u.keV))
    model[:] = 1e-3 * model.unit
    assert model.axes == interface.model_axes

    parameter = Configurator({
        "iteration_max": 5,
        "minimum_flux": {"value": 0.0, "unit": "cm-2 s-1 sr-1"},
        "acceleration": {"activate": True, "accel_factor_max": 10.0},
        "background_normalization_optimization": {
            "activate": True, "range": {"bkg": [0.01, 100.0]}
        },
    })
    algorithm = RichardsonLucyAdvanced(
        model, DataInterfaceCollection([interface]), None, parameter
    )
    algorithm.initialization()
    while not algorithm.iteration():
        pass

    log_likelihood = np.array([result["log-likelihood"][0] for result in algorithm.results])
    assert len(log_likelihood) == 5
    assert np.all(np.diff(log_likelihood) >= -1e-9 * np.abs(log_likelihood[1:]))

    flux = interface._coerce_model(algorithm.model)
    expected_total = (
        interface._exposure_per_pixel() @ flux + algorithm.dict_bkg_norm["bkg"] * 30.0
    )
    expectation = np.asarray(algorithm.expectation_list[0].contents)
    assert expectation[interface._i_norm] == pytest.approx(expected_total)
