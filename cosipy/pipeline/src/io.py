import logging
logger = logging.getLogger(__name__)
import numpy as np
from astropy.time import Time
import astropy.units as u
from cosipy import BinnedData
from cosipy.spacecraftfile import SpacecraftHistory
import copy
import healpy as hp

def load_binned_data(yaml_path, data_path):
    """
    Return a binned histogram from an hdf5 file.

    Parameters
    ----------
    yaml_path : str
        Path to a yaml file containing the binning information.
    data_path: str
        Path to a binned hdf5 file.
    Returns
    -------
    binned_data : histpy:Histogram
        Data is binned in four axes: time, measured energy,
        Compton scattering angle (phi), and scattering direction (PsiChi).

    """

    data = BinnedData(yaml_path)
    data.load_binned_data_from_hdf5(data_path)
    return data.binned_data


def load_ori(ori_path):
    """
    Return a SpacecraftFile Object from an orientation file.

    Parameters
    ----------
    ori_path : str
        Path to an orientation file.

    Returns
    -------
    ori: cosipy.spacecraftfile.SpacecraftFile.SpacecraftFile
        The SpacecraftFile Object.
    """
    ori = SpacecraftHistory.open(ori_path)
    return ori


def tslice_binned_data(data, tmin: Time, tmax: Time):
    """
    Slice a Histogram in a time interval.

    Parameters
    ----------
    data : histpy:Histogram
        The Hystogram to be sliced
    tmin : astropy.Time
        Minimum of the time interval
    tmax: astropy.Time
        Maximum  of the time interval

    Returns
    -------
    tsliced_data : histpy:Histogram
        Histogram sliced in the time interval tmin, tmax.
    """
    idx_tmin = np.where(data.axes['Time'].edges.value >= tmin.unix)[0][0]
    idx_tmax = np.where(data.axes['Time'].edges.value <= tmax.unix)[0][-1]
    tsliced_data = data.slice[{'Time': slice(idx_tmin, idx_tmax)}]
    return tsliced_data


def setup_task(data_path, ori_path, yaml_path=None, tstart=None, tstop=None):
    """
    Loads binned data and spacecraft orientation file, infers the coordinate system
    (coo_sys) from the data, and applies time slicing [tstart, tstop] to both if specified.

    Parameters
    ----------
    data_path : str or Path
        Path to the binned dataset file.
    ori_path : str or Path
        Path to the spacecraft orientation file.
    yaml_path : str or Path, optional
        Path to the input binning YAML configuration file. If None, the histogram
        is opened directly via `Histogram.open`. Default is None.
    tstart : float, optional
        Start time of the selection window in Unix seconds. Defaults to the minimum
        time edge of `binned_data`.
    tstop : float, optional
        Stop time of the selection window in Unix seconds. Defaults to the maximum
        time edge of `binned_data`.

    Returns
    -------
    binned_data : histpy.Histogram
        The loaded (and optionally time-sliced) binned dataset.
    ori : cosipy.spacecraftfile.SpacecraftHistory
        The full spacecraft orientation object over the entire observation.
    ori_sliced : cosipy.spacecraftfile.SpacecraftHistory
        The spacecraft orientation object sliced to match the effective time bounds
        of `binned_data`.
    coo_sys : str
        Inferred coordinate system of the binned data (`"local"` or `"galactic"`).
    tstart_final : float
        Resolved start time of the analysis window in Unix seconds.
    tstop_final : float
        Resolved stop time of the analysis window in Unix seconds.
    """
    # 1. Load binned data
    binned_data = load_binned_data(yaml_path, data_path) if yaml_path is not None else Histogram.open(data_path)

    # 2. Infer coordinate system directly from histogram axes
    coordsys_obj = binned_data.axes['PsiChi'].coordsys
    if "Spacecraft" in type(coordsys_obj).__name__ or "local" in str(coordsys_obj).lower():
        coo_sys = "local"
    else:
        coo_sys = "galactic"

    # 3. Load spacecraft orientation file
    ori = load_ori(ori_path)

    # 4. Resolve time window (defaults to dataset bounds if None)
    data_tmin = float(np.min(binned_data.axes['Time'].edges.value))
    data_tmax = float(np.max(binned_data.axes['Time'].edges.value))

    tstart_final = float(tstart) if tstart is not None else data_tmin
    tstop_final = float(tstop) if tstop is not None else data_tmax

    # 5. Apply time slicing to binned data if narrower than dataset bounds
    if tstart_final > data_tmin or tstop_final < data_tmax:
        binned_data = tslice_binned_data(
            binned_data,
            Time(tstart_final, format='unix'),
            Time(tstop_final, format='unix')
        )

    # Slice orientation file to match the effective time bounds of the binned data
    tmin_eff = float(np.min(binned_data.axes['Time'].edges.value))
    tmax_eff = float(np.max(binned_data.axes['Time'].edges.value))
    ori_sliced = ori.select_interval(Time(tmin_eff, format='unix'), Time(tmax_eff, format='unix'))
    livetime = ori_sliced.cumulative_livetime().to_value("s")

    logger.info(f"Working in {coo_sys} coordinates")
    logger.info(f" Time window: {tstart_final:.2f}-{tstop_final:.2f}")
    logger.info(f" Total livetime: {livetime:.2f}")

    return binned_data, ori, ori_sliced, coo_sys, tstart_final, tstop_final


