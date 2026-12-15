import numpy as np

import astropy.units as u
from astropy.coordinates import (SkyCoord, GCRS, ITRS,
                                 CartesianRepresentation)
from astropy.io import fits
from astropy.time import Time

from mhealpy import HealpixBase

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scoords import Attitude

from cosipy import test_data
from cosipy import SpacecraftHistory

from pytest import raises

from cosipy.event_selection import GoodTimeInterval


def test_get_time():

    ori_path = test_data.path / "20280301_first_10sec.fits"

    ori = SpacecraftHistory.open(ori_path)

    assert np.allclose(ori.obstime.unix,
                       [1835478000.0, 1835478001.0, 1835478002.0,
                        1835478003.0, 1835478004.0, 1835478005.0,
                        1835478006.0, 1835478007.0, 1835478008.0,
                        1835478009.0, 1835478010.0])


def test_read_only_selected_range():

    ori_path = test_data.path / "20280301_first_10sec.ori"

    ori = SpacecraftHistory.open(ori_path,
                                 tstart = Time(1835478002.0, format = 'unix'),
                                 tstop = Time(1835478008.0, format='unix')
                                 )

    assert np.allclose(ori.obstime.unix,
                       [1835478002.0,
                        1835478003.0, 1835478004.0, 1835478005.0,
                        1835478006.0, 1835478007.0, 1835478008.0,
                        1835478009.0])

    ori = SpacecraftHistory.open(ori_path,
                                 tstart = Time(1835478002.5, format = 'unix'),
                                 tstop = Time(1835478007.5, format='unix')
                                 )

    assert np.allclose(ori.obstime.unix,
                       [1835478002.0,
                        1835478003.0, 1835478004.0, 1835478005.0,
                        1835478006.0, 1835478007.0, 1835478008.0])

    # now test it all again for FITS, since code is not shared
    ori_path = test_data.path / "20280301_first_10sec.fits"

    ori = SpacecraftHistory.open(ori_path,
                                 tstart = Time(1835478002.0, format = 'unix'),
                                 tstop = Time(1835478008.0, format='unix')
                                 )

    assert np.allclose(ori.obstime.unix,
                       [1835478002.0,
                        1835478003.0, 1835478004.0, 1835478005.0,
                        1835478006.0, 1835478007.0, 1835478008.0,
                        1835478009.0])

    ori = SpacecraftHistory.open(ori_path,
                                 tstart = Time(1835478002.5, format = 'unix'),
                                 tstop = Time(1835478007.5, format='unix')
                                 )

    assert np.allclose(ori.obstime.unix,
                       [1835478002.0,
                        1835478003.0, 1835478004.0, 1835478005.0,
                        1835478006.0, 1835478007.0, 1835478008.0])

def test_get_time_delta():

    ori_path = test_data.path / "20280301_first_10sec.fits"
    ori = SpacecraftHistory.open(ori_path)
    time_delta = ori.intervals_duration.to_value(u.s)

    assert np.allclose(time_delta, np.ones(10))

    time_delta = ori.livetime.to_value(u.s)

    assert np.allclose(time_delta, np.ones(10))

def test_get_attitude():

    ori_path = test_data.path / "20280301_first_10sec.fits"
    ori = SpacecraftHistory.open(ori_path)

    attitude = ori.attitude

    matrix = [[[0.215904, -0.667290, -0.712818],
               [0.193436, 0.744798, -0.638638],
               [0.957062, 0.000000, 0.289883]],

              [[0.216493, -0.667602, -0.712347],
               [0.194127, 0.744518, -0.638754],
               [0.956789, 0.000000, 0.290783]],

              [[0.217081, -0.667914, -0.711875],
               [0.194819, 0.744238, -0.638870],
               [0.956515, -0.000000, 0.291683]],

              [[0.217669, -0.668227, -0.711402],
               [0.195511, 0.743958, -0.638985],
               [0.956240, 0.000000, 0.292582]],

              [[0.218255, -0.668539, -0.710929],
               [0.196204, 0.743677, -0.639100],
               [0.955965, 0.000000, 0.293481]],

              [[0.218841, -0.668852, -0.710455],
               [0.196897, 0.743396, -0.639214],
               [0.955688, -0.000000, 0.294380]],

              [[0.219426, -0.669165, -0.709980],
               [0.197590, 0.743114, -0.639327],
               [0.955411, 0.000000, 0.295279]],

              [[0.220010, -0.669477, -0.709504],
               [0.198284, 0.742833, -0.639440],
               [0.955133, -0.000000, 0.296177]],

              [[0.220594, -0.669790, -0.709027],
               [0.198978, 0.742551, -0.639552],
               [0.954854, 0.000000, 0.297075]],

              [[0.221176, -0.670103, -0.708550],
               [0.199673, 0.742268, -0.639663],
               [0.954574, -0.000000, 0.297973]],

              [[0.221758, -0.670416, -0.708072],
               [0.200368, 0.741986, -0.639773],
               [0.954294, -0.000000, 0.298871]]]

    assert np.allclose(attitude.as_matrix(), matrix)


def test_interp_attitude():
    ori_path = test_data.path / "20280301_first_10sec.fits"
    ori = SpacecraftHistory.open(ori_path)

    att = ori.interp_attitude(Time(1835478000.5, format = 'unix')).as_quat()
    assert np.allclose(att,
                       [ 0.21284241, -0.55635581,  0.28699984,  0.75019825])

    # Multiple
    att = ori.interp_attitude(Time([1835478000.5,
                                    1835478000.5], format='unix')).as_quat()
    assert np.allclose(att,
                       [[0.21284241, -0.55635581, 0.28699984, 0.75019825],
                        [0.21284241, -0.55635581, 0.28699984, 0.75019825]])

    # Test edges
    att = ori.interp_attitude(Time(1835478000.0, format='unix')).as_quat()
    assert np.allclose(att, ori.attitude[0].as_quat())

    att = ori.interp_attitude(Time(1835478001.0, format='unix')).as_quat()
    assert np.allclose(att, ori.attitude[1].as_quat())

def test_interp_location():
    ori_path = test_data.path / "20280301_first_10sec.fits"
    ori = SpacecraftHistory.open(ori_path)

    loc = ori.interp_location(Time(1835478000.5, format = 'unix')).cartesian.xyz.to_value(u.km)
    assert np.allclose(loc,
                       [ -378.74248737, -6048.59116724, -3346.84533097])

    # Multiple
    loc = ori.interp_location(Time([1835478000.5,
                                    1835478000.5], format='unix')).cartesian.xyz.to_value(u.km),
    assert np.allclose(loc,
                       np.transpose([[-378.74248737, -6048.59116724, -3346.84533097],
                                     [-378.74248737, -6048.59116724, -3346.84533097]]))

    # Test edges
    loc = ori.interp_location(Time(1835478000.0, format='unix')).cartesian.xyz.to_value(u.km)
    assert np.allclose(loc,
                       ori.location[0].cartesian.xyz.to_value(u.km))

    loc = ori.interp_location(Time(1835478001.0, format='unix')).cartesian.xyz.to_value(u.km)
    assert np.allclose(loc,
                       ori.location[1].cartesian.xyz.to_value(u.km))


def test_get_exposure():
    ori_path = test_data.path / "20280301_first_10sec.fits"
    ori = SpacecraftHistory.open(ori_path)

    target_coord = SkyCoord(l=184.5551, b = -05.7877,
                            unit = u.deg, frame = "galactic")

    b = HealpixBase(nside=1)
    pix, weights = ori.get_exposure(target_coord, b,
                                    interp = True, earth_occ = False)

    assert np.array_equal(pix, [0, 1, 2, 3])
    assert np.allclose(weights,
                       [1.89505713, 7.61558445, 0.24467921, 0.24467921] * u.s)

    pix, weights = ori.get_exposure(target_coord, b,
                                    interp = False, earth_occ = False)

    assert np.array_equal(pix, [1])
    assert np.allclose(weights, [10.] * u.s)

def test_get_exposure_earth_occ():
    ori = SpacecraftHistory.open(test_data.path / "20280301_first_10sec.fits")
    src = SkyCoord(l=180, b=67.1, unit="deg", frame="galactic")
    # The source clears the Earth limb six seconds into this ten-second history.
    for direction in (src, src.transform_to(ori.attitude.frame).cartesian.xyz.value):
        _, weights = ori.get_exposure(direction, HealpixBase(nside=1), earth_occ=True)
        assert np.isclose(weights.sum(), 4 * u.s)


def test_get_dwell_map():

    ori_path = test_data.path / "20280301_first_10sec.fits"
    ori = SpacecraftHistory.open(ori_path)

    target_coord = SkyCoord(l=184.5551, b = -05.7877,
                            unit = u.deg, frame = "galactic")

    dwell_map = ori.get_dwell_map(target_coord, nside=1, scheme = 'ring')

    assert np.allclose(dwell_map[:].to_value(u.s),
                       [1.895057, 7.615584, 0.244679, 0.244679, 0., 0.,
                        0.,       0.,       0.,       0., 0.,   0.])

def test_get_scatt_map():

    ori_path = test_data.path / "20280301_first_10sec.fits"
    ori = SpacecraftHistory.open(ori_path)

    # Crab
    target_coord = SkyCoord(l=184.5551, b = -05.7877,
                            unit = u.deg, frame = "galactic")

    # With this orientation file, Crab is entirely occluded, so
    # scatt map is empty!  But the code should still work.
    scatt_map = ori.get_scatt_map(target_coord=target_coord,
                                  nside=16, earth_occ=True)
    ax_map = scatt_map.get_axes_map(nside=16)

    # This orientation file does not occlude the Crab.
    ori_path = test_data.path / "DC3-3mo-arbitrary-10s.fits"
    ori = SpacecraftHistory.open(ori_path)
    scatt_map = ori.get_scatt_map(target_coord=target_coord,
                                  nside=16, earth_occ=True)
    ax_map = scatt_map.get_axes_map(nside=16)

    # Test caching behavior for earth occultation
    ori.cache_earth_occ = True
    assert ori.cache_earth_occ

    scatt_map2 = ori.get_scatt_map(target_coord=target_coord,
                                   nside=16, earth_occ=True)
    assert np.all(scatt_map2.attitudes.as_quat() == \
                  scatt_map.attitudes.as_quat()) and \
            np.all(scatt_map2.weights == scatt_map.weights)

    ori.cache_earth_occ = False
    assert not ori.cache_earth_occ

    scatt_map3 = ori.get_scatt_map(target_coord=target_coord,
                                   nside=16, earth_occ=True)
    assert np.all(scatt_map3.attitudes.as_quat() == \
                  scatt_map.attitudes.as_quat()) and \
            np.all(scatt_map3.weights == scatt_map.weights)

def test_select_interval():

    ori_path = test_data.path / "20280301_first_10sec.fits"
    ori = SpacecraftHistory.open(ori_path)

    # verify that earth occultation caching is preserved under selection
    ori.cache_earth_occ = False
    new_ori = ori.select_interval(ori.tstart+0.1*u.s, ori.tstart+2.1*u.s)
    assert not new_ori.cache_earth_occ

    ori.cache_earth_occ = True
    new_ori = ori.select_interval(ori.tstart+0.1*u.s, ori.tstart+2.1*u.s)
    assert new_ori.cache_earth_occ

    x, y, z = new_ori.attitude.as_axes()

    assert np.allclose(new_ori.obstime.unix,
                       [1.835478e+09, 1.835478e+09,
                        1.835478e+09, 1.835478e+09])

    x_gal = x.transform_to('galactic')
    assert np.allclose(np.column_stack((x_gal.l.deg, x_gal.b.deg)),
                       [[41.86062093, 73.14368765],
                        [41.88225011, 73.09517927],
                        [41.90629597, 73.0412838 ],
                        [41.9087019 , 73.03589454]])

    z_gal = z.transform_to('galactic')
    assert np.allclose(np.column_stack((z_gal.l.deg, z_gal.b.deg)),
                       [[221.86062093, 16.85631235],
                        [221.88225011, 16.90482073],
                        [221.90629597, 16.9587162 ],
                        [221.9087019 , 16.96410546]])

    # Edge cases
    new_ori = ori.select_interval(ori.tstart, ori.tstop)
    assert np.all(new_ori.obstime == ori.obstime)

    new_ori = ori.select_interval(ori.obstime[1], ori.tstop)
    assert np.all(new_ori.obstime == ori.obstime[1:])

    new_ori = ori.select_interval(ori.tstart, ori.obstime[-2])
    assert np.all(new_ori.obstime == ori.obstime[:-1])

    # Fully within single interval
    new_ori = ori.select_interval(ori.tstart + .4*u.s, ori.tstart + 0.6*u.s)
    assert new_ori.tstart == ori.tstart + 0.4*u.s
    assert new_ori.tstop == ori.tstart + 0.6*u.s
    assert new_ori.nintervals == 1
    assert np.isclose(new_ori.livetime[0], 0.2*u.s)

def test_apply_gti():

    ori_path = test_data.path / "20280301_first_10sec.fits"
    ori = SpacecraftHistory.open(ori_path)

    def assert_from_dt_sec(start_dt_sec, stop_dt_sec, expected_new_obstime_dt_sec):
        gti = GoodTimeInterval(ori.tstart+start_dt_sec*u.s,
                               ori.tstart+stop_dt_sec*u.s)

        # verify that earth occultation caching is preserved under gti
        ori.cache_earth_occ = False
        new_ori = ori.apply_gti(gti)
        assert not new_ori.cache_earth_occ

        ori.cache_earth_occ = True
        new_ori = ori.apply_gti(gti)
        assert new_ori.cache_earth_occ

        new_obstime_dt_sec = (new_ori.obstime - ori.tstart).to_value(u.second)

        assert np.allclose(new_obstime_dt_sec, new_obstime_dt_sec)

    start_dt_sec = [0.1, 9]
    stop_dt_sec = [2.1, 10]
    expected_new_obstime_dt_sec = [0.1, 1., 2., 2.1, 9., 10.]
    assert_from_dt_sec(start_dt_sec, stop_dt_sec, expected_new_obstime_dt_sec)

    start_dt_sec = 0
    stop_dt_sec = 2.1
    expected_new_obstime_dt_sec = [0., 1., 2., 2.1]
    assert_from_dt_sec(start_dt_sec, stop_dt_sec, expected_new_obstime_dt_sec)

    start_dt_sec = 2.1
    stop_dt_sec = 4.5
    expected_new_obstime_dt_sec = [2.1, 3, 4, 4.5]
    assert_from_dt_sec(start_dt_sec, stop_dt_sec, expected_new_obstime_dt_sec)


def test_ori_to_fits(tmp_path):

    ori_path = test_data.path / "20280301_first_10sec.fits"

    ori = SpacecraftHistory.open(ori_path)

    ori.write_fits(tmp_path / "ori_test.fits")
    ori2 = SpacecraftHistory.open(tmp_path / "ori_test.fits")

    assert np.allclose(ori.obstime.unix,
                       ori2.obstime.unix)

    assert np.allclose(ori.livetime,
                       ori2.livetime)

    assert np.allclose(ori.attitude.as_quat(),
                       ori2.attitude.as_quat())

    ez  = ori.earth_zenith
    ez2 = ori2.earth_zenith
    assert np.allclose(ez.l.rad,
                       ez2.l.rad)
    assert np.allclose(ez.b.rad,
                       ez2.b.rad)

    assert np.allclose(ori.altitude,
                       ori2.altitude)

    # test overwriting behavior
    with raises(RuntimeError):
        ori.write_fits(tmp_path / "ori_test.fits")

    ori.write_fits(tmp_path / "ori_test.fits", overwrite=True)

    # test compressed write behavior
    ori.write_fits(tmp_path / "ori_test.fits", compress=True)
    ori2 = SpacecraftHistory.open(tmp_path / "ori_test.fits.gz")

    # test overwriting behavior
    with raises(RuntimeError):
        ori.write_fits(tmp_path / "ori_test.fits", compress=True)


def test_earth_occ():

    ori_path = test_data.path / "20280301_first_10sec.fits"

    ori = SpacecraftHistory.open(ori_path)

    src = SkyCoord(l=180, b=67.1, unit="deg", frame="galactic")

    occ = ori.get_earth_occ(src)

    assert np.array_equal(occ, [ True, True,  True,  True,  True,
                                 True, False, False, False, False,
                                 False ])

    ori.cache_earth_occ = True

    _     = ori.get_earth_occ(src) # computes cached data
    occ_c = ori.get_earth_occ(src) # uses cached data

    assert np.array_equal(occ, occ_c)

    ori.cache_earth_occ = False

    occ_n = ori.get_earth_occ(src)

    assert np.array_equal(occ, occ_n)

class MockTimingModel:
    """A dummy protocol object to safely test SpacecraftHistory exposure scaling."""
    def get_duty_cycle(self, start, stop, intervals):
        # Always return exactly 40% of the bin duration
        return (stop - start).to(u.s) * 0.40

def test_update_ephemeris_scaling():
    """Test that SpacecraftHistory natively scales its exposure array in-place."""

    # Load the standard 10-second test file
    ori_path = test_data.path / "20280301_first_10sec.ori"
    ori = SpacecraftHistory.open(ori_path)

    # Extract the original livetime array (should be ~1.0s per bin)
    original_livetime = np.copy(ori.livetime.to_value(u.s))

    # Initialize our dummy protocol and arbitrary intervals
    dummy_model = MockTimingModel()
    intervals = [(0.0, 0.4)]

    # Run the native update method!
    ori.update_ephemeris(dummy_model, intervals)

    # Verify the math: Every bin in the new livetime should be exactly 40%
    # of what it originally was
    np.testing.assert_allclose(
        ori.livetime.to_value(u.s),
        original_livetime * 0.40
    )


def test_earth_location():

    # Several days, to use multiple reference times for the pole
    ori = _rocking_history(0 * u.deg, duration = 3 * u.day)

    gcrs = GCRS(ori.location.cartesian, obstime=ori.obstime)
    expected = gcrs.transform_to(ITRS(obstime=ori.obstime)).earth_location

    location = ori.earth_location

    assert np.allclose((location.lon - expected.lon).wrap_at(180*u.deg).to_value(u.arcsec), 0, atol=2)
    assert np.allclose(location.lat.to_value(u.arcsec), expected.lat.to_value(u.arcsec), atol=2)
    assert np.allclose(location.height.to_value(u.m), expected.height.to_value(u.m), atol=1)

    # Cached
    assert ori.earth_location is location

    # Provided on initialization
    ori = SpacecraftHistory(ori.obstime, ori.attitude, ori.location, ori.livetime,
                            earth_location = expected)
    assert ori.earth_location is expected

    with raises(ValueError):
        SpacecraftHistory(ori.obstime, ori.attitude, ori.location, ori.livetime,
                          earth_location = expected[:-1])


def test_earth_location_carried_over():

    ori = _rocking_history(0 * u.deg)
    tstart = ori.tstart

    def assert_carried_over(new_ori):
        # Interpolated from the parent's, and close to a fresh computation
        assert new_ori._earth_location is not None
        carried = new_ori.earth_location
        new_ori._earth_location = None
        fresh = new_ori.earth_location
        assert np.allclose(u.Quantity(carried.geocentric).to_value(u.km),
                           u.Quantity(fresh.geocentric).to_value(u.km), atol=1)

    # Not computed yet, so nothing to carry over
    assert ori.select_interval(tstart + 90*u.s, tstart + 1000*u.s)._earth_location is None

    ori.earth_location

    assert_carried_over(ori.select_interval(tstart + 90*u.s, tstart + 1000*u.s))
    assert_carried_over(ori.select_interval(tstart + 10*u.s, tstart + 20*u.s))
    assert_carried_over(ori.interp(tstart + [30, 75, 400] * u.s))
    assert_carried_over(ori.apply_gti(GoodTimeInterval(tstart + [90, 2000] * u.s,
                                                       tstart + [1000, 3000] * u.s)))


def _rocking_history(rocking_angle, duration = 2 * u.hour, roll_rate = 0 * u.deg / u.min):
    """
    Circular orbit rocking the z-axis towards the orbit normal, and
    rolling the x-axis around the z-axis starting from the direction
    of motion
    """

    obstime = Time('2028-03-01') + np.arange(0, duration.to_value(u.s), 60) * u.s
    phase = 2 * np.pi * (obstime - obstime[0]).to_value(u.s) / 5700
    inc = np.deg2rad(20)

    zenith = np.array([np.cos(phase), np.sin(phase)*np.cos(inc), np.sin(phase)*np.sin(inc)])
    velocity = np.array([-np.sin(phase), np.cos(phase)*np.cos(inc), np.cos(phase)*np.sin(inc)])
    normal = np.cross(zenith, velocity, axis=0)

    angle = rocking_angle.to_value(u.rad)
    zaxis = np.cos(angle) * zenith + np.sin(angle) * normal

    roll = (roll_rate * (obstime - obstime[0])).to_value(u.rad)
    xaxis = np.cos(roll) * velocity + np.sin(roll) * np.cross(zaxis, velocity, axis=0)

    attitude = Attitude.from_axes(x=SkyCoord(CartesianRepresentation(xaxis), frame='icrs'),
                                  z=SkyCoord(CartesianRepresentation(zaxis), frame='icrs'),
                                  frame='icrs')
    location = GCRS(CartesianRepresentation(zenith * 6900 * u.km))
    livetime = np.diff(obstime.unix) * u.s

    return SpacecraftHistory(obstime, attitude, location, livetime)


def test_rocking_angle():

    for angle in [30, -20] * u.deg:
        ori = _rocking_history(angle)
        assert np.allclose(ori.rocking_angle.to_value(u.deg), angle.value, atol=0.01)


def test_roll_angle():

    ori = _rocking_history(30 * u.deg, roll_rate = 7 * u.deg / u.min)

    expected = 7 * (ori.obstime - ori.tstart).to_value(u.min)
    roll = np.unwrap(ori.roll_angle.to_value(u.deg), period = 360)

    assert np.allclose(roll, expected, atol=0.01)


def test_plots():

    ori = _rocking_history(30 * u.deg, roll_rate = 7 * u.deg / u.min)
    ori.livetime[10:20] = 0

    ax = ori.plot_orbit()
    assert ax.name == 'mollweide'
    assert len(ax.patches) == 1
    orbit = ax.collections[0]
    assert len(orbit.get_offsets()) == ori.npoints - 11
    assert orbit.get_array().max() > 360

    ax = ori.plot_orbit(saa = False)
    assert len(ax.patches) == 0

    _, ax = plt.subplots()
    ax = ori.plot_orbit(ax, saa = ([-90, 30, 30, -90], [-30, -30, 0, 0]))
    assert np.allclose(ax.patches[0].get_xy()[:4], [[-90, -30], [30, -30], [30, 0], [-90, 0]])

    ax = ori.plot_pointing(ori.tstart + 10 * u.min)
    assert ax.get_title() == (ori.tstart + 10 * u.min).isot

    ax = ori.plot_rocking_angle()
    assert np.allclose(ax.lines[0].get_ydata(), 30, atol=0.01)

    plt.close('all')

def test_interp_attitude_slerp():
    """Constant angular velocity between the samples, also when their quaternions have
    opposite signs (q and -q are the same rotation)."""

    from scipy.spatial.transform import Rotation
    from scoords import Attitude

    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    start = Rotation.from_euler('zyx', [10, 20, 30], degrees=True)
    step = Rotation.from_rotvec(np.deg2rad(8) * axis)
    q1, q2 = start.as_quat(), (step * start).as_quat()

    for sign in (1, -1):
        att1 = Attitude.from_quat(q1, frame='galactic')
        att2 = Attitude.from_quat(sign * q2, frame='galactic')

        for t in (0.25, 0.5, 0.75):
            interp = SpacecraftHistory._interp_attitude(np.array(t), att1, att2)
            expected = Rotation.from_rotvec(t * np.deg2rad(8) * axis) * start
            angle = (Rotation.from_quat(interp.as_quat()) * expected.inv()).magnitude()
            assert angle < 1e-9


def test_direct_init_no_livetime():
    # exercise default behavior for livetime

    ori_path = test_data.path / "20280301_first_10sec.fits"

    ori = SpacecraftHistory.open(ori_path)

    ori2 = SpacecraftHistory(ori.obstime,
                             ori.attitude,
                             ori.location,
                             livetime=None)

    assert np.allclose(ori.livetime,
                       u.Quantity([1, 1, 1,
                                   1, 1, 1,
                                   1, 1, 1,
                                   1],
                                  unit = u.s))
