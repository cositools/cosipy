import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy.time import Time
from histpy import HealpixAxis
from scipy.spatial.transform import Rotation

from cosipy import SpacecraftHistory, UnBinnedData
from cosipy.data_io.EmCDSUnbinnedData import TimeTagEmCDSDistanceEventDataInSCFrameFromFile
from cosipy.event_selection import GoodTimeInterval
from cosipy.polarization import PolarizationAxis
from cosipy.response import FullDetectorResponse, GalacticResponse


def _column(name, values, unit=None, format='D'):
    return fits.Column(name=name, array=values, unit=unit, format=format)


def _table(name, columns, **header):
    table = fits.BinTableHDU.from_columns(columns, name=name)
    table.header.update(header)
    return table


def _time_reference():
    return dict(MJDREFI=60676, MJDREFF=0.00080074074074074, TIMESYS='TT', TIMEZERO=2)


def test_l2_events_and_interface(tmp_path):
    events = _table('GCT_L2', [
        _column('TIME', [20, 10], 's'),
        _column('EVENTID', [2**55 + 1, 2**55], format='K'),
        _column('TOTAL_ENERGY', [210, 110], 'keV'),
        _column('PHI', [0.2, 0.1], 'rad'),
        _column('PSI_SC', [-0.2, 0.1], 'rad'),
        _column('CHI_SC', [0.4, 0.3], 'rad'),
        _column('PSI_GAL', [-0.5, 0.6], 'rad'),
        _column('CHI_GAL', [0.8, 0.7], 'rad'),
        _column('FIRST_DISTANCE', [2, 1], 'cm'),
        _column('NUMHIT', [3, 2], format='B'),
    ], **_time_reference())
    gti = _table('GTI', [_column('START', [10], 's'), _column('STOP', [21], 's')],
                 **_time_reference())
    path = tmp_path / 'events.fits.gz'
    fits.HDUList([fits.PrimaryHDU(), events, gti]).writeto(path)

    reference = Time('2025-01-01T00:00:00').unix
    data = UnBinnedData.open(path)
    np.testing.assert_allclose(data['TimeTags'] - reference, [22, 12], atol=1e-6)
    np.testing.assert_allclose(data['Psi local'], np.pi / 2 - np.array([-0.2, 0.1]))
    np.testing.assert_allclose(data['Psi galactic'], np.rad2deg([-0.5, 0.6]))
    assert GoodTimeInterval.from_fits(path).contains(data['TimeTags']).all()

    interface = TimeTagEmCDSDistanceEventDataInSCFrameFromFile(path)
    assert interface[0].id == 2**55
    assert interface[0].energy_keV == 110
    assert interface[0].scattered_lat_rad_sc == pytest.approx(0.1)
    assert interface[0].distance_cm == 1


def test_spacecraft_history_preserves_gaps_and_last_stop(tmp_path):
    spacecraft = _table('SC_DATA', [
        _column('START', [0, 15, 45], 's'),
        _column('STOP', [15, 30, 60], 's'),
        _column('QPARAM', Rotation.from_euler('z', [[0], [15], [45]], degrees=True).as_quat(), format='4D'),
        _column('SC_POSITION', [[7e6 + start * 1e3, 0, 0] for start in (0, 15, 45)], 'm', format='3D'),
        _column('GCT_LIVETIME', [[10, 12], [14, 14], [15, 15]], 's', format='2D'),
    ], **_time_reference())
    path = tmp_path / 'history.fits'
    fits.HDUList([fits.PrimaryHDU(), spacecraft]).writeto(path)

    history = SpacecraftHistory.open(path)
    np.testing.assert_allclose(history.livetime.to_value(u.s), [11, 14, 0, 15])
    np.testing.assert_allclose(history.location.cartesian.x.to_value(u.km),
                               [7000, 7015, 7030, 7045, 7045])
    angles = history.attitude.transform_to('icrs').rot.as_euler('zyx', degrees=True)[:, 0]
    np.testing.assert_allclose(angles, [0, 15, 30, 45, 45], atol=1e-10)
    np.testing.assert_allclose((history.obstime - history.tstart).sec, [0, 15, 30, 45, 60])
    subset = SpacecraftHistory.open(path, tstart=history.tstart + 16 * u.s,
                                    tstop=history.tstart + 33 * u.s)
    np.testing.assert_allclose(subset.livetime.to_value(u.s), [14, 0])

    gti = GoodTimeInterval(history.tstart + [5, 45] * u.s, history.tstart + [30, 55] * u.s)
    selected = history.apply_gti(gti)
    assert selected.obstime.scale == 'tt'
    assert np.all(selected.location.obstime == selected.obstime)
    np.testing.assert_allclose(selected.livetime.to_value(u.s), [11 * 2 / 3, 14, 0, 10])
    assert selected.get_earth_occ(SkyCoord(180, 0, unit=u.deg)).all()


def test_open_multiple_spacecraft_files(tmp_path):
    paths = []
    for starts, stops in [([0, 10], [10, 20]), ([20], [30]), ([50], [60])]:
        spacecraft = _table('SC_DATA', [
            _column('START', starts, 's'),
            _column('STOP', stops, 's'),
            _column('QPARAM', Rotation.from_euler('z', np.asarray(starts)[:, None], degrees=True).as_quat(), format='4D'),
            _column('SC_POSITION', [[7e6 + start * 1e3, 0, 0] for start in starts], 'm', format='3D'),
            _column('GCT_LIVETIME', [10] * len(starts), 's'),
        ], **_time_reference())
        path = tmp_path / f'{starts[0]}.fits'
        fits.HDUList([fits.PrimaryHDU(), spacecraft]).writeto(path)
        paths.append(path)

    history = SpacecraftHistory.open(reversed(paths))
    np.testing.assert_allclose((history.obstime - history.tstart).sec, [0, 10, 20, 30, 50, 60])
    np.testing.assert_array_equal(history.livetime.to_value(u.s), [10, 10, 10, 0, 10])
    angles = history.attitude.transform_to('icrs').rot.as_euler('zyx', degrees=True)[:, 0]
    np.testing.assert_allclose(angles, [0, 10, 20, 30, 50, 50], atol=1e-10)
    np.testing.assert_allclose(history.location.cartesian.x.to_value(u.km),
                               [7000, 7010, 7020, 7030, 7050, 7050])
    query = history.tstart + [15, 40, 55] * u.s
    angles = history.interp_attitude(query).transform_to('icrs').rot.as_euler('zyx', degrees=True)[:, 0]
    np.testing.assert_allclose(angles, [15, 40, 50], atol=1e-10)

    window = SpacecraftHistory.open(paths, tstart=history.tstart + 25 * u.s,
                                   tstop=history.tstart + 55 * u.s)
    np.testing.assert_array_equal(window.livetime.to_value(u.s), [10, 0, 10])
    assert window.tstart == history.obstime[2]
    assert window.tstop == history.tstop
    legacy_path = tmp_path / 'legacy.fits'
    SpacecraftHistory.open(paths[-1]).write_fits(legacy_path)
    with pytest.warns(DeprecationWarning, match='legacy cosipy spacecraft FITS'):
        mixed = SpacecraftHistory.open([*paths[:2], legacy_path])
    np.testing.assert_allclose((mixed.obstime - history.obstime).sec, 0, atol=1e-7)
    np.testing.assert_array_equal(mixed.livetime.to_value(u.s), history.livetime.to_value(u.s))

    with pytest.raises(ValueError, match='overlap'):
        SpacecraftHistory.open([paths[0], paths[0]])


@pytest.mark.parametrize('kind', ['detector', 'galactic', 'polarized'])
def test_binned_response_axes_units_and_slices(tmp_path, kind):
    preconvolved = kind == 'galactic'
    cls = GalacticResponse if preconvolved else FullDetectorResponse
    frame = 'galactic' if preconvolved else 'spacecraftframe'
    dtype = np.float64 if preconvolved else np.uint16
    counts = np.arange(12 * 2 * 3 * 12, dtype=dtype).reshape(12, 2, 3, 1, 12)
    image = fits.PrimaryHDU(counts)
    image.header.update(HDUCLAS2='RSP_MATRIX', BUNIT='cm2 s' if preconvolved else 'count',
                        CTYPE1='PsiChi', CTYPE2='Phi', CTYPE3='Em', CTYPE4='Ei', CTYPE5='NuLambda')
    axes = [
        _table(label, [_column('EDGES', np.arange(13), format='K')], NSIDE=1,
               ORDERING='RING', COORDSYS=frame, SCALE='linear')
        for label in ('NuLambda', 'PsiChi')
    ]
    axes += [
        _table('Ei', [_column('EDGES', [100, 200, 400], 'keV')], SCALE='log'),
        _table('Em', [_column('EDGES', [100, 200, 400, 800], 'keV')], SCALE='log'),
        _table('Phi', [_column('EDGES', [0, 180], 'deg')], SCALE='linear'),
    ]
    labels = ['NuLambda', 'Ei', 'Em', 'Phi', 'PsiChi']
    if kind == 'polarized':
        counts = np.repeat(counts[:, :, None], 2, axis=2)
        image = fits.PrimaryHDU(counts, header=image.header)
        image.header.update(CTYPE4='Pol', CTYPE5='Ei', CTYPE6='NuLambda', PACONV='RelativeX')
        axes.append(_table('Pol', [_column('EDGES', [0, 90, 180], 'deg')], SCALE='linear'))
        labels.insert(2, 'Pol')

    if not preconvolved:
        axes.append(_table('EFF_AREA', [_column('EFF_AREA', [0.5, 2.0], 'cm2')]))

    path = tmp_path / 'response.fits'
    fits.HDUList([image, *axes]).writeto(path)
    scale = np.array([0.5, 2.0]).reshape((1, 2) + (1,) * (counts.ndim - 2))
    expected = counts if preconvolved else counts * scale
    with cls.open(path, dtype=np.float32) as response:
        assert response.filename == path
        assert list(response.axes.labels) == labels
        if kind == 'polarized':
            assert isinstance(response.axes['Pol'], PolarizationAxis)
            assert response.axes['Pol'].convention.registered_name == 'relativex'
        assert isinstance(response.axes['PsiChi'], HealpixAxis)
        assert response.unit == (u.cm**2 * u.s if preconvolved else u.cm**2)
        assert response[3].contents.dtype == np.float32
        np.testing.assert_array_equal(response[3].contents.value, expected[3])
        expected_slice = np.take(counts[3], [1, 2], axis=labels.index('Em') - 1)
        np.testing.assert_array_equal(response.get_counts(3, slice(1, 3)), expected_slice)
        np.testing.assert_array_equal(response.to_dr().contents.value, expected)


@pytest.mark.parametrize('suffix', ['fits.gz', 'hdf5'])
def test_legacy_events_skip_pointing_columns(tmp_path, suffix):
    import h5py
    from astropy.table import Table

    path = tmp_path / f'legacy.{suffix}'
    pointings = np.zeros((2, 2))
    data = {'TimeTags': [1.0, 2.0], 'Energies': [511.0, 511.0]}
    for axis in 'XYZ':
        data[f'{axis}pointings'] = pointings
        data[f'{axis}pointings (glon,glat)'] = pointings

    if suffix == 'hdf5':
        with h5py.File(path, 'w') as output:
            for name, values in data.items():
                output[name] = values
    else:
        Table(data).write(path)

    with pytest.warns(DeprecationWarning, match='legacy cosipy unbinned'):
        events = UnBinnedData.open(path)
    assert set(events) == {'TimeTags', 'Energies'}
    np.testing.assert_array_equal(events['TimeTags'], data['TimeTags'])
    np.testing.assert_array_equal(events['Energies'], data['Energies'])
