import logging
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)
import sys
import subprocess
from pathlib import Path
import argparse, textwrap
from yayc import Configurator
import numpy as np
from histpy import Histogram
from astropy.time import Time
from astropy.coordinates import SkyCoord
from astropy import units as u
from astromodels import Constant
from astromodels.core.model_parser import ModelParser
from threeML import XYLike, Model, DataList, PointSource, JointLikelihood
from cosipy import UnBinnedData,FastTSMap,MOCTSMap
from cosipy.spacecraftfile import SpacecraftHistory
from cosipy.response.FullDetectorResponse import FullDetectorResponse
from cosipy.background_estimation.ContinuumEstimationInterp import ContinuumEstimationInterp
get_mask = ContinuumEstimationInterp.mask_from_cumdist_vectorized
from cosipy.pipeline.src.fitting import (
    get_fit_fluxes,
    get_fit_par,
    get_fit_results,
    get_ts_results,
)
from cosipy.pipeline.src.preprocessing import get_binned_data, write_yaml
from cosipy.pipeline.src.io import load_binned_data, tslice_binned_data, setup_task
from cosipy.pipeline.src.lc import (
    make_eqsize_tslices,
    make_native_tslices,
    make_minsn_tslices)
from cosipy.pipeline.src.plotting import plot_fit, plot_lightcurve, plot_flux_lightcurve


def cosi_bindata(argv=None):
    # Parse arguments from commandline
    apar = argparse.ArgumentParser(
        usage=textwrap.dedent(
            """
            %(prog)s [--help] --config /path/to/config/file <command> [<options>]
            """),
        description=textwrap.dedent(
            """
            Bins an unbinned dataset matching the given response matrix
            and within the time interval of the given orientation file.
            Uses the given time bin size (dt) and coordinate system (either "local" or "galactic").
            Optionally, applies a time selection tmin-tmax to the data before binning.
            Data, response and orientation files paths in the config file should be relative to the config file.
            Outputs the input_yaml describing the binning and the binned dataset.
            """),
        formatter_class=argparse.RawTextHelpFormatter)

    apar.add_argument('--config',
                      help="Path to .yaml file listing all the parameters.See example in test_data.",
                      required=True)
    apar.add_argument("--config_group", default='bindata',
                      help="Path within the config file with the tutorials information")
    apar.add_argument("--override", nargs='*',
                      help="Override config parameters. e.g. \"section:param_int = 2\" \"section:param_string = b\"")
    apar.add_argument("--tmin", type = float,
                      help="Start time of the data selection (unix seconds)")
    apar.add_argument("--tmax", type=float,
                      help="Stop time of the data selection  (unix seconds)")
    apar.add_argument('-o','--output-dir',
                      help="Output directory. Current working directory by default")
    apar.add_argument('--suffix',
                      help="Optional suffix to be added in the names of the output files")
    apar.add_argument('--log-level', default='info',
                      help='Set the logging level (debug, info, warning, error, critical)')
    apar.add_argument('--overwrite', action='store_true', default=False,
                      help='Overwrite outputs. Otherwise, if a file with the same name already exists, it will throw an error.')

    args = apar.parse_args(argv)

    # Logger
    logger.setLevel(level=args.log_level.upper())

    # config file
    full_config = Configurator.open(args.config)
    config = Configurator(full_config[args.config_group])
    config.config_path = full_config.config_path


    # General overrides
    if args.override is not None:
        config.override(*args.override)

    # Other specific convenience overrides
    if args.tmin:
        config["tmin"] = args.tmin

    if args.tmax:
        config["tmax"] = args.tmax


    # Default output
    odir = Path.cwd() if not args.output_dir else Path(args.output_dir)
    yaml_name="bin.yaml" if not args.suffix else str("bin_"+args.suffix+".yaml")
    # Coordinate system
    psichi_coo = config.get("coo_sys")
    #
    bdata_name=str("binned_data_"+psichi_coo) if not args.suffix else str("binned_data_"+psichi_coo+"_"+args.suffix)

    # Parse input files from config file
    data_path=config.absolute_path(config["unbinned_data_file"])
    resp_path = config.absolute_path(config["response:args"][0])
    ori_path=config.absolute_path(config["sc_file"])

    #Set histogram sparse or dense.
    sparse = config.get('sparse')

    # Time info
    ori = SpacecraftHistory.open(ori_path)
    ori_time=ori.obstime
    tmin=config.get("tmin")
    tmax=config.get("tmax")
    if  config.get("tmin")==None:
        tmin = np.min(ori_time).value
    if config.get("tmin")==None:
        tmax = np.max(ori_time).value
    dt=  config.get("dt")

    #Prepare the input ymal
    yaml_path = odir/yaml_name
    if yaml_path.exists() and not args.overwrite:
        raise RuntimeError(f"{yaml_path} already exists. If you mean to replace it then use --overwrite.")
    write_yaml(str(data_path),str(ori_path),str(resp_path), dt,tmin,tmax,str(yaml_path))
    #Apply optional time selection:
    if config.get("tmin") is not None and config.get("tmax") is not None:
        #
        logger.info("Applying time selection %f-%f to the unbinned data" % (tmin,tmax))
        #
        tseldata_name="tsel_unbinned_data" if not args.suffix else str("tsel_unbinned_data_"+args.suffix)
        tseldata_path=odir/tseldata_name
        tseldata=UnBinnedData(yaml_path)
        tseldata.select_data_time(unbinned_data=data_path,output_name=str(tseldata_path))
        #
        #Unzip and force overwrite
        subprocess.run(["gunzip", "-f", f"{tseldata_path}.fits.gz"])
        #
        tseldata_name=tseldata_name+".fits"
        tseldata_path=odir/tseldata_name
        data_path=tseldata_path
        #
        tselbdata_name = str("tsel_binned_data_"+psichi_coo) if not args.suffix else str("tsel_binned_data_"+psichi_coo+"_"+ args.suffix)
        bdata_name=tselbdata_name


    #Make the binned dataset
    bdata_path=odir/bdata_name
    if bdata_path.exists() and not args.overwrite:
        raise RuntimeError(f"{bdata_path} already exists. If you mean to replace it then use --overwrite.")
    get_binned_data(yaml_path,data_path,bdata_path, psichi_coo, sparse=sparse)
    logger.info(str(" Binning configuration file " + str(yaml_path) + " is ready"))
    logger.info(str(" Binned data file "+str(bdata_path)+" is ready for analysis"))

if __name__ == "__main__":
    cosi_bindata()


def cosi_threemlfit(argv=None):
    # Parse arguments from commandline
    apar = argparse.ArgumentParser(
        usage=textwrap.dedent(
            """
            %(prog)s [--help] --config /path/to/config/file <command> [<options>]
            """),
        description=textwrap.dedent(
            """
            Fits a source at l,b and optionally in a time window tstart-tstop using the given model.
            Data, response and orientation files paths in the config file should be relative to the config file.
            Outputs fit results in a hdf file and a png plot of the fits. The fitted parameter
            are also printed to stdout. If the fit fails, the error message is printed to stdout, 
            an empty hdf is saved and no plot is produced
            """),
        formatter_class=argparse.RawTextHelpFormatter)

    apar.add_argument('--config',
                      help="Path to .yaml file listing all the parameters.See example in test_data.",
                      required=True)
    apar.add_argument("--config_group", default='threemlfit',
                      help="Path within the config file with the tutorials information")
    apar.add_argument("--override", nargs='*',
                      help="Override config parameters. e.g. \"section:param_int = 2\" \"section:param_string = b\"")
    apar.add_argument("--tstart", type = float,
                      help="Start time of the signal (unix seconds)")
    apar.add_argument("--tstop", type=float,
                      help="Stop time of the signal (unix seconds)")
    apar.add_argument('-o','--output-dir',
                      help="Output directory. Current working directory by default")
    apar.add_argument('--suffix',
                      help="Optional suffix to be added in the names of the output files")
    apar.add_argument('--log-level', default='info',
                      help='Set the logging level (debug, info, warning, error, critical)')
    apar.add_argument('--overwrite', action='store_true', default=False,
                      help='Overwrite outputs. Otherwise, if a file with the same name already exists, it will throw an error.')

    args = apar.parse_args(argv)

    # Logger
    logger.setLevel(level=args.log_level.upper())

    # config file
    full_config = Configurator.open(args.config)
    config = Configurator(full_config[args.config_group])
    config.config_path = full_config.config_path

    # General overrides
    if args.override is not None:
        config.override(*args.override)

    # Other specific convenience overrides
    if args.tstart:
        config["cuts:kwargs:tstart"] = args.tstart

    if args.tstop:
        config["cuts:kwargs:tstop"] = args.tstop

    # Default output
    odir = Path.cwd() if not args.output_dir else Path(args.output_dir)
    plot_name="raw_spectrum.png" if not args.suffix else str("raw_spectrum_"+args.suffix+".png")

    # Parse model
    model = ModelParser(model_dict = config['model']).get_model()

    # Parse input files from config file
    data_path = config.absolute_path(config["data:args"][0])
    yaml_path = config.absolute_path(config["data:kwargs:input_yaml"])
    resp_path = config.absolute_path(config["response:args"][0])
    ori_path = config.absolute_path(config["sc_file"])

    #Get the time window desired by the user
    tstart_user=config["cuts:kwargs:tstart"]
    tstop_user=config["cuts:kwargs:tstop"]

    binned_data, ori, ori_sliced_sou, coo_sys, tstart, tstop = setup_task(
        data_path=data_path,
        ori_path=ori_path,
        yaml_path=yaml_path,
        tstart=tstart_user,
        tstop=tstop_user,
    )
    #
    #Prepare the background model in a time window larger than the data.
    #TBD: use the estimated background here.
    #
    bk_data_path = config.absolute_path(config["background:args"][0])
    bk_yaml_path = config.absolute_path(config["background:kwargs:input_yaml"])
    bk_binned_data = load_binned_data(bk_yaml_path, bk_data_path)+ sys.float_info.min
    #
    if tstart_user is not None and tstop_user is not None:
        tstart = Time(tstart, format='unix')
        tstop = Time(tstop, format='unix')
        tfrac = (tstop - tstart).to_value('s') * 0.5
        bk_sliced_data = tslice_binned_data(bk_binned_data, tstart - tfrac, tstop + tfrac)
        bk_binned_data=bk_sliced_data
    #
    tmin_bk = Time(bk_binned_data.axes['Time'].edges.min(), format='unix')
    tmax_bk = Time(bk_binned_data.axes['Time'].edges.max(), format='unix')
    ori_sliced_bk = ori.select_interval(tmin_bk, tmax_bk)
    #

    # Calculation
    results, cts_exp, sou_cts, bk_cts = get_fit_results(binned_data, bk_binned_data, resp_path, ori_sliced_sou, ori_sliced_bk, model)

    # Results
    if results is not None: # FRANCESCO
        result_name = "results.h5" if not args.suffix else str("results_" + args.suffix + ".h5")
        results.write_to(odir/result_name, overwrite=args.overwrite, as_hdf=True)

        print("Median and errors:")
        fitted_par_err = get_fit_par(results)
        for par_name,(par_median,par_err) in fitted_par_err.items():
            print(f"{par_name} = {par_median:.2e} +/- {par_err:.2e}")

        print("Total flux:")
        fl, el_fl, eh_fl = get_fit_fluxes(results)
        print("flux=%f +%f -%f" % (fl, el_fl, eh_fl))
    else:
        x = np.array([1.0])
        y = np.array([0.0])
        yerr = np.array([1.0])
        plugin = XYLike("single_point", x, y, yerr)
        plugins = DataList(plugin)
        model = Model(
            PointSource(
            "src",
            0, 0,
            spectral_shape=Constant()
            )
        )
        model.src.spectrum.main.value = 0.0
        like2 = JointLikelihood(model, plugins, verbose=False)
        like2.fit()
        results2=like2.results
        result_name = "results_crash.h5" if not args.suffix else str("results_crash_" + args.suffix + ".h5")
        results2.write_to(odir/result_name,overwrite=args.overwrite,as_hdf=True)

#PLOT:
    plot_filename = odir/plot_name
    if plot_filename.exists() and not args.overwrite:
        raise RuntimeError(f"{plot_filename} already exists. If you mean to replace it then use --overwrite.")
    if cts_exp is not None:
        plot_fit(binned_data, cts_exp, plot_filename)

if __name__ == "__main__":
    cosi_threemlfit()


def  cosi_tsdetect (argv=None):
    # Parse arguments from commandline
    apar = argparse.ArgumentParser(
        usage=textwrap.dedent(
            """
            %(prog)s [--help] --config /path/to/config/file <command> [<options>]
            """),
        description=textwrap.dedent(
            """
            Performs Test Statistic (TS) map fitting, with optional time-windowing (tstart-tstop).
            Data, background, response, and orientation file paths in the configuration file 
            must be relative to the configuration file's location.
            Features:
            - Multiresolution: If enabled in the config, uses Multi-Order Coverage (MOC) maps.
            - Coordinate Systems: Supports Galactic or Local systems as specified by the user.
            - Resolution Control: The 'nside' parameter in the config sets either the fixed resolution or the maximum depth for MOC fits.   
            Outputs:
            - Printed to stdout: Maximum TS value, its Galactic coordinates, and the pixel linear size of the TS/MOC map.
            - Files: A PNG plot of the TS map is saved to the output directory. 
            """),
        formatter_class=argparse.RawTextHelpFormatter)

    apar.add_argument('--config',
                      help="Path to .yaml file listing all the parameters.See example in test_data.",
                      required=True)
    apar.add_argument("--config_group", default='tsdetect',
                      help="Path within the config file with the tutorials information")
    apar.add_argument("--override", nargs='*',
                      help="Override config parameters. e.g. \"section:param_int = 2\" \"section:param_string = b\"")
    apar.add_argument("--tstart", type = float,
                      help="Start time of the signal (unix seconds)")
    apar.add_argument("--tstop", type=float,
                      help="Stop time of the signal (unix seconds)")
    apar.add_argument('-o','--output-dir',
                      help="Output directory. Current working directory by default")
    apar.add_argument('--suffix',
                      help="Optional suffix to be added in the names of the output files")
    apar.add_argument('--log-level', default='info',
                      help='Set the logging level (debug, info, warning, error, critical)')
    apar.add_argument('--overwrite', action='store_true', default=False,
                      help='Overwrite outputs. Otherwise, if a file with the same name already exists, it will throw an error.')

    args = apar.parse_args(argv)

    # Logger
    logger.setLevel(level=args.log_level.upper())

    # config file
    full_config = Configurator.open(args.config)
    config = Configurator(full_config[args.config_group])
    config.config_path = full_config.config_path

    # General overrides
    if args.override is not None:
        config.override(*args.override)

    # Other specific convenience overrides
    if args.tstart:
        config["cuts:kwargs:tstart"] = args.tstart

    if args.tstop:
        config["cuts:kwargs:tstop"] = args.tstop

    # Default output
    odir = Path.cwd() if not args.output_dir else Path(args.output_dir)
    plot_name="raw_ts.png" if not args.suffix else str("raw_ts_"+args.suffix+".png")
    map_name="raw_ts.fits" if not args.suffix else str("raw_ts_"+args.suffix+".fits")

    #Setup of the tsmap search
    nside_search=config.get('nside')
    multiresolution=config.get('multiresolution')
    energy_channels=config.get('energy_channels')
    cpu_cores=config.get('cpu_cores')
    moc_init_nside=config.get('moc_init_nside')
    moc_containment_strategy=config.get('moc_containment_strategy')

    # Parse template spectrum
    model = ModelParser(model_dict = config['model']).get_model()
    spectrum=model.template.spectrum.main.Powerlaw

    # Parse input files from config file
    data_path = config.absolute_path(config["data:args"][0])
    yaml_path = config.absolute_path(config["data:kwargs:input_yaml"])
    resp_path = config.absolute_path(config["response:args"][0])
    ori_path = config.absolute_path(config["sc_file"])

    #Get the time window desired by the user
    tstart_user=config["cuts:kwargs:tstart"]
    tstop_user=config["cuts:kwargs:tstop"]

    binned_data, ori_full, ori, coo_sys, tstart, tstop = setup_task(
        data_path=data_path,
        ori_path=ori_path,
        yaml_path=yaml_path,
        tstart=tstart_user,
        tstop=tstop_user,
    )
    #
    binned_data = binned_data.project(['Em', 'Phi', 'PsiChi'])
    #
    # Prepare the background model.
    # TBD: use the estimated background here. This is a placeholder.
    #
    bk_data_path = config.absolute_path(config["background:args"][0])
    delta = Time(tstop, format='unix')-Time(tstart,format='unix')
    delta = delta.to_value('s')
    #
    #
    bkg_full=Histogram.open(bk_data_path)
    bk_tstart=np.min(bkg_full.axes['Time'].edges.value)
    bk_tstop=np.max(bkg_full.axes['Time'].edges.value)
    ori_bkg = ori_full.select_interval(Time(bk_tstart,format="unix"), Time(bk_tstop, format="unix"))
    bkg_full_livetime = ori_bkg.cumulative_livetime().to_value("s")
    #
    bkg_model = bkg_full.project(['Em', 'Phi', 'PsiChi'])
    bkg_model /= (bkg_full_livetime / delta)
    del bkg_full

    #Check for previous running
    plot_filename = odir / plot_name
    if plot_filename.exists() and not args.overwrite:
        raise RuntimeError(f"{plot_filename} already exists. If you mean to replace it then use --overwrite.")

    map_filename = odir / map_name
    if map_filename.exists() and not args.overwrite:
        raise RuntimeError(f"{map_filename} already exists. If you mean to replace it then use --overwrite.")
    # Calculation

    if multiresolution==False:

        ts = FastTSMap(data=binned_data, bkg_model=bkg_model, orientation=ori,
                   response_path=resp_path, cds_frame=coo_sys)

        ts_results = ts.fit(nside=nside_search, energy_channel=energy_channels,
                        spectrum=spectrum, cpu_cores=cpu_cores)
        max_ts,max_coo,max_l,max_b,pixel_mean_spacing=get_ts_results(map_filename, ts_results,multiresolution,nside=nside_search,overwrite_map=args.overwrite)
        print("Maximum TS= %f" % max_ts)
        print("Galactic coordinate at maximum TS: l=%f, b=%f" %(max_l, max_b))
        print("Linear Size of TS map pixel: %f" % (pixel_mean_spacing))

        # Results and plot

        ts.plot_ts(ts_results, skycoord=max_coo, save_dir=odir, save_plot=True, save_name=plot_name, mark_center=False)

    elif multiresolution==True:

        moc_ts = MOCTSMap(data = binned_data, bkg_model = bkg_model, response_path = resp_path, orientation = ori, cds_frame = coo_sys)

        strategy = MOCTSMap.PaddingStrategy(
            MOCTSMap.ContainmentStrategy(moc_containment_strategy)
        )

        moc_results, moc_uniq = moc_ts.fit(
            max_nside=nside_search,
            init_nside=moc_init_nside,
            energy_channel=energy_channels,
            spectrum=spectrum,
            cpu_cores=cpu_cores,
            strategy=strategy,
        )

        max_ts, max_coo, max_l, max_b, pixel_mean_spacing = get_ts_results(map_filename,moc_results,moc_uniq, multiresolution=multiresolution, overwrite_map=args.overwrite)
        print("Maximum TS= %f" % max_ts)
        print("Galactic coordinate at maximum TS: l=%f, b=%f" % (max_l, max_b))
        print("Linear Size of MOC map max_nside_pixel: %f" % (pixel_mean_spacing))

        # Results and plot
        moc_ts.plot_ts(moc_results, moc_uniq, skycoord=max_coo,save_dir=odir, save_plot=True, save_name=plot_name)

if __name__ == "__main__":
        cosi_tsdetect()


def cosi_lightcurve(argv=None):
    # Parse arguments from commandline
    apar = argparse.ArgumentParser(
        usage=textwrap.dedent(
            """
            %(prog)s [--help] --config /path/to/config/file <command> [<options>]
            """),
        description=textwrap.dedent(
            """
            Extracts point-source light curves at Galactic coordinates (l, b), 
            with optional time-windowing (tstart-tstop).
            Data, background, response, and orientation file paths in the configuration file
            must be relative to the configuration file's location.
            Features:
            - Light Curve Methods: Supports 'counts_in_mask' (counts in a spatial mask computed from the PSR) 
            or 'flux_lightcurve' (time-resolved spectral fitting). Method 'counts_in_mask' should be used only
            for short time-scale dataset and does not support background subtraction. 
            - Time Binning: Supports 'native', 'equal_size', and 'min_sn' binning options 
            as specified in the config.
            - Printed to stdout: Summary of the binning method, 
            number of bins, and generated output filenames.
            - Files: A CSV table of the light curve and PNG plots 
            (flux/rate light curve, plus free spectral parameters 
            and per-slice spectra for 'flux_lightcurve' method).
            """),
        formatter_class=argparse.RawTextHelpFormatter)

    apar.add_argument('--config',
                      help="Path to .yaml file listing all the parameters. See example in test_data.",
                      required=True)
    apar.add_argument("--config_group", default='lightcurve',
                      help="Path within the config file with the tutorials information")
    apar.add_argument("--override", nargs='*',
                      help="Override config parameters. e.g. \"section:param_int = 2\" \"section:param_string = b\"")
    apar.add_argument("--tstart", type=float,
                      help="Start time of the signal (unix seconds)")
    apar.add_argument("--tstop", type=float,
                      help="Stop time of the signal (unix seconds)")
    apar.add_argument("--l", type=float,
                      help="Source Galactic longitude in degrees")
    apar.add_argument("--b", type=float,
                      help="Source Galactic latitude in degrees")
    apar.add_argument('-o', '--output-dir',
                      help="Output directory. Current working directory by default")
    apar.add_argument('--suffix',
                      help="Optional suffix to be added in the names of the output files")
    apar.add_argument('--log-level', default='info',
                      help='Set the logging level (debug, info, warning, error, critical)')
    apar.add_argument('--overwrite', action='store_true', default=False,
                      help='Overwrite outputs. Otherwise, if a file with the same name already exists, it will throw an error.')

    args = apar.parse_args(argv)

    # Logger
    logger.setLevel(level=args.log_level.upper())

    # Config file
    full_config = Configurator.open(args.config)
    config = Configurator(full_config[args.config_group])
    config.config_path = full_config.config_path

    # General overrides
    if args.override is not None:
        config.override(*args.override)

    # Specific convenience overrides
    if args.tstart is not None:
        config["cuts:kwargs:tstart"] = args.tstart

    if args.tstop is not None:
        config["cuts:kwargs:tstop"] = args.tstop

    if args.l is not None:
        config["l"] = args.l

    if args.b is not None:
        config["b"] = args.b

    # Default output
    odir = Path.cwd() if not args.output_dir else Path(args.output_dir)
    odir.mkdir(parents=True, exist_ok=True)

    # Determine light curve method
    lc_method = config.get("lc_method", "counts_in_mask")
    if lc_method in ["counts", "counts_in_mask"]:
        lc_method = "counts_in_mask"
    elif lc_method in ["flux", "flux_lightcurve"]:
        lc_method = "flux_lightcurve"
    else:
        raise ValueError(f"Unknown lc_method: '{lc_method}'. Choose 'counts_in_mask' or 'flux_lightcurve'.")
    logger.info(f"Light curve method: '{lc_method}'")

    # Output filenames and overwrite checks
    if lc_method == "flux_lightcurve":
        lc_name = "flux_lc.csv" if not args.suffix else f"flux_lc_{args.suffix}.csv"
        plot_name = "plot_flux_lc.png" if not args.suffix else f"plot_flux_lc_{args.suffix}.png"
        plot_pars_name = "plot_freepars_lc.png" if not args.suffix else f"plot_freepars_pars_{args.suffix}.png"
        plot_pars_path = odir / plot_pars_name
        if plot_pars_path.exists() and not args.overwrite:
            raise RuntimeError(f"{plot_pars_path} already exists. If you mean to replace it then use --overwrite.")
    else:
        lc_name = "mask_lc.csv" if not args.suffix else f"mask_lc_{args.suffix}.csv"
        plot_name = "plot_mask_lc.png" if not args.suffix else f"plot_mask_lc_{args.suffix}.png"
        plot_pars_path = None

    lc_path = odir / lc_name
    plot_path = odir / plot_name

    if lc_path.exists() and not args.overwrite:
        raise RuntimeError(f"{lc_path} already exists. If you mean to replace it then use --overwrite.")
    if plot_path.exists() and not args.overwrite:
        raise RuntimeError(f"{plot_path} already exists. If you mean to replace it then use --overwrite.")

    # Parse input files from config file
    data_path = config.absolute_path(config["data:args"][0])
    yaml_input = config.get("data:kwargs:input_yaml")
    yaml_path = config.absolute_path(yaml_input) if yaml_input is not None else None
    resp_path = config.absolute_path(config["response:args"][0])
    ori_path = config.absolute_path(config["sc_file"])

    # Get the time window desired by the user
    tstart_user = config.get("cuts:kwargs:tstart", config.get("tstart"))
    tstop_user = config.get("cuts:kwargs:tstop", config.get("tstop"))

    binned_data, ori_full, ori, coo_sys, tstart, tstop = setup_task(
        data_path=data_path,
        ori_path=ori_path,
        yaml_path=yaml_path,
        tstart=tstart_user,
        tstop=tstop_user,
    )

    # Binning parameters from config
    binning_method = config.get("binning:method", "native")

    logger.info(f"Selected binning method: '{binning_method}'")
    if binning_method == "native":
        tmins, tmaxs = make_native_tslices(binned_data, tstart=tstart, tstop=tstop)
    elif binning_method == "equal_size":
        nbins = config.get("binning:nbins")
        tmins, tmaxs = make_eqsize_tslices(tstart=tstart, tstop=tstop, nbins=nbins, binned_data=binned_data)
    elif binning_method == "min_sn":
        min_sn = config.get("binning:min_sn")
        tmins, tmaxs = make_minsn_tslices(binned_data, min_sn=min_sn)
    else:
        raise ValueError(f"Unknown binning method: '{binning_method}'. Choose from 'native', 'equal_size', 'min_sn'.")

    nbins_total = len(tmins)
    # ==========================================================================
    # BRANCH 1: counts_in_mask
    # ==========================================================================
    if lc_method == "counts_in_mask":
        l = config.get("l")
        b = config.get("b")

        if l is None or b is None:
            raise ValueError("Source coordinates 'l' and 'b' must be specified in config or via CLI.")

        nside = int(config.get("nside", 2 * binned_data.axes['PsiChi'].nside))
        containment = float(config.get("containment", 0.5))
        coord = SkyCoord(l=float(l) * u.deg, b=float(b) * u.deg, frame="galactic")
        logger.info(f"Processing light curve at position ({l},{b}) "
                    f"over {nbins_total} time bins...")

        tmins_lc, tmaxs_lc, tmeds_lc, livetimes_lc, cts_lc, e_cts_lc = [], [], [], [], [], []

        with FullDetectorResponse.open(resp_path) as response:
            for idx in range(nbins_total):
                tmin_i = tmins[idx]
                tmax_i = tmaxs[idx]
                tmed = tmin_i + 0.5 * (tmax_i - tmin_i)

                tmin_obj = Time(tmin_i, format='unix')
                tmax_obj = Time(tmax_i, format='unix')

                data_slice = tslice_binned_data(binned_data, tmin_obj, tmax_obj)
                ori_slice = ori.select_interval(tmin_obj, tmax_obj)
                livetime = ori_slice.cumulative_livetime().to_value("s")

                if coo_sys == "galactic":
                    scatt_map = ori_slice.get_scatt_map(nside=nside)
                    psr_map = response.get_point_source_response(coord=coord, scatt_map=scatt_map)
                elif coo_sys == "local":
                    dwell_time_map = ori_slice.get_dwell_map(target_coord=coord, base=response)
                    psr_map = response.get_point_source_response(coord=coord, exposure_map=dwell_time_map)
                else:
                    raise ValueError(f"Unsupported coo_sys '{coo_sys}'. Must be 'local' or 'galactic'.")

                psr_proj = psr_map.project(["Em", "Phi", "PsiChi"])
                input_psr = psr_proj.to_dense(copy=False).contents if hasattr(psr_proj, "to_dense") else np.asarray(psr_proj.contents)
                mask_map = 1 - get_mask(input_psr, containment=containment)

                data_proj = data_slice.project(["Em", "Phi", "PsiChi"])
                cont_data = data_proj.to_dense(copy=False).contents if hasattr(data_proj, "to_dense") else np.asarray(data_proj.contents)
                masked_data = mask_map * cont_data

                cts = float(np.sum(masked_data))
                e_cts = float(np.sqrt(cts))

                tmins_lc.append(tmin_i)
                tmaxs_lc.append(tmax_i)
                tmeds_lc.append(tmed)
                livetimes_lc.append(livetime)
                cts_lc.append(cts)
                e_cts_lc.append(e_cts)

        tmins_lc = np.array(tmins_lc, dtype=float)
        tmaxs_lc = np.array(tmaxs_lc, dtype=float)
        tmeds_lc = np.array(tmeds_lc, dtype=float)
        livetimes_lc = np.array(livetimes_lc, dtype=float)
        cts_lc = np.array(cts_lc, dtype=float)
        e_cts_lc = np.array(e_cts_lc, dtype=float)
        rate = cts_lc / livetimes_lc
        e_rate = rate*(e_cts_lc / cts_lc)

        lc_table = np.vstack((tmins_lc, tmaxs_lc, tmeds_lc, livetimes_lc, cts_lc, e_cts_lc, rate, e_rate)).T
        header = "tmin,tmax,tmed,livetime,counts,e_counts,rate,e_rate"
        np.savetxt(lc_path, lc_table, delimiter=",", fmt="%s", header=header, comments="")

        plot_lightcurve(
            tmeds=tmeds_lc,
            rates=rate,
            e_tmeds=None,
            e_rates=e_rate,
            figname=plot_path,
            binning_method=binning_method,
            time_zero=tstart
        )

        print(f"Successfully generated light curve ({binning_method} binning, {nbins_total} bins).")
        print(f"Outputs: {lc_path.name}, {plot_path.name}")

    # ==========================================================================
    # BRANCH 2: flux_lightcurve
    # ==========================================================================
    elif lc_method == "flux_lightcurve":
        if config.get("background") is None:
            raise ValueError("Configuration must contain a 'background' section for lc_method='flux_lightcurve'.")
        if config.get("model") is None:
            raise ValueError("Configuration must contain a 'model' section for lc_method='flux_lightcurve'.")

        # Check overwrite for per-slice spectrum plots
        if not args.overwrite:
            for idx in range(nbins_total):
                slice_plot_name = (
                    f"raw_spectrum_slice_{idx + 1}_{args.suffix}.png"
                    if args.suffix
                    else f"raw_spectrum_slice_{idx + 1}.png"
                )
                slice_plot_path = odir / slice_plot_name
                if slice_plot_path.exists():
                    raise RuntimeError(f"{slice_plot_path} already exists. If you mean to replace it then use --overwrite.")

        # Prepare background data and its corresponding orientation slice (from ori_full)
        bk_data_path = config.absolute_path(config["background:args"][0])
        bk_yaml_input = config.get("background:kwargs:input_yaml")
        bk_yaml_path = config.absolute_path(bk_yaml_input) if bk_yaml_input is not None else None
        logger.info(f"Loading background binned data from {bk_data_path}...")
        bk_binned_data = load_binned_data(bk_yaml_path, bk_data_path) if bk_yaml_path else Histogram.open(bk_data_path)
        bk_binned_data = bk_binned_data + sys.float_info.min

        tmin_bk = Time(bk_binned_data.axes['Time'].edges.min(), format='unix')
        tmax_bk = Time(bk_binned_data.axes['Time'].edges.max(), format='unix')
        ori_sliced_bk = ori_full.select_interval(tmin_bk, tmax_bk)

        (tmins_lc, tmaxs_lc, tmeds_lc,
         livetimes_lc, soucts_lc, e_soucts_lc, bkcts_lc, e_bkcts_lc) \
            = [], [], [], [], [], [], [], []

        fls, e_low_fls, e_hi_fls = [], [], []
        par_records = []

        for idx in range(nbins_total):
            tmin_i = tmins[idx]
            tmax_i = tmaxs[idx]
            tmed = tmin_i + 0.5 * (tmax_i - tmin_i)

            tmin_obj = Time(tmin_i, format='unix')
            tmax_obj = Time(tmax_i, format='unix')

            data_slice = tslice_binned_data(binned_data, tmin_obj, tmax_obj)
            ori_sliced_sou = ori.select_interval(tmin_obj, tmax_obj)
            livetime = ori_sliced_sou.cumulative_livetime().to_value("s")

            # Spectral fit
            logger.info(f"Fitting spectral model for slice {idx + 1}/{nbins_total} ({tmin_i:.1f} - {tmax_i:.1f} s)...")
            slice_model = ModelParser(model_dict=config['model']).get_model()

            # Override source coordinates if provided via CLI or top-level config
            if config.get("l") is not None and config.get("b") is not None:
                for src in slice_model.point_sources.values():
                    src.position.l = float(config["l"]) * u.deg
                    src.position.b = float(config["b"]) * u.deg
                    break

            results, cts_exp, sou_exp_cts, bk_exp_cts = get_fit_results(
                sou=data_slice,
                bk=bk_binned_data,
                resp_path=resp_path,
                ori_sou=ori_sliced_sou,
                ori_bk=ori_sliced_bk,
                model=slice_model
            )

            if results is not None:
                e_sou_exp_cts = np.sqrt(sou_exp_cts)
                e_bk_exp_cts = np.sqrt(bk_exp_cts)
                fl, e_low_fl, e_hi_fl = get_fit_fluxes(results)
                par_dict = get_fit_par(results)
                logger.info(f"Slice {idx + 1} converged: Flux = {fl:.3e} +{e_hi_fl:.3e} -{e_low_fl:.3e}")

                slice_plot_name = (
                    f"raw_spectrum_slice_{idx + 1}_{args.suffix}.png"
                    if args.suffix
                    else f"raw_spectrum_slice_{idx + 1}.png"
                )
                slice_plot_path = odir / slice_plot_name
                plot_fit(sou=data_slice, cts_exp=cts_exp, figname=slice_plot_path)
                logger.info(f"Slice {idx + 1} spectrum plot written to {slice_plot_path}")
            else:
                logger.warning(f"Slice {idx + 1} fit crashed/failed. Recording NaN.")
                sou_exp_cts, e_sou_exp_cts, bk_exp_cts, e_bk_exp_cts = np.nan, np.nan, np.nan, np.nan
                fl, e_low_fl, e_hi_fl = np.nan, np.nan, np.nan
                par_dict = {}

            tmins_lc.append(tmin_i)
            tmaxs_lc.append(tmax_i)
            tmeds_lc.append(tmed)
            livetimes_lc.append(livetime)
            soucts_lc.append(sou_exp_cts)
            e_soucts_lc.append(e_sou_exp_cts)
            bkcts_lc.append(bk_exp_cts)
            e_bkcts_lc.append(e_bk_exp_cts)
            fls.append(fl)
            e_low_fls.append(e_low_fl)
            e_hi_fls.append(e_hi_fl)
            par_records.append(par_dict)

        tmins_lc = np.array(tmins_lc, dtype=float)
        tmaxs_lc = np.array(tmaxs_lc, dtype=float)
        tmeds_lc = np.array(tmeds_lc, dtype=float)
        livetimes_lc = np.array(livetimes_lc, dtype=float)
        soucts_lc = np.array(soucts_lc, dtype=float)
        e_soucts_lc = np.array(e_soucts_lc, dtype=float)
        bkcts_lc = np.array(bkcts_lc, dtype=float)
        e_bkcts_lc = np.array(e_bkcts_lc, dtype=float)
        fls = np.array(fls, dtype=float)
        e_low_fls = np.array(e_low_fls, dtype=float)
        e_hi_fls = np.array(e_hi_fls, dtype=float)

        rate = soucts_lc / livetimes_lc
        e_rate = rate*(e_soucts_lc / soucts_lc)

        all_par_names = []
        for rec in par_records:
            for k in rec.keys():
                if k not in all_par_names:
                    all_par_names.append(k)

        pars_dict_for_plot = {}
        par_cols = []
        par_headers = []
        for p in all_par_names:
            short_p = p.split(".")[-1]
            p_vals = np.array([rec.get(p, (np.nan, np.nan))[0] for rec in par_records], dtype=float)
            p_errs = np.array([rec.get(p, (np.nan, np.nan))[1] for rec in par_records], dtype=float)
            pars_dict_for_plot[p] = (p_vals, p_errs)
            par_cols.extend([p_vals, p_errs])
            par_headers.extend([short_p, f"e_{short_p}"])

        base_cols = [
            tmins_lc, tmaxs_lc, tmeds_lc, livetimes_lc,
            soucts_lc, e_soucts_lc, bkcts_lc, e_bkcts_lc, rate, e_rate,
            fls, e_low_fls, e_hi_fls
        ]
        base_headers = [
            "tmin", "tmax", "tmed", "livetime",
            "src_exp_counts", "e_src_exp_counts", "bk_exp_counts", "e_bk_exp_counts",
            "rate", "e_rate", "flux", "e_low_flux", "e_hi_flux"
        ]
        full_table = np.vstack(base_cols + par_cols).T
        full_header = ",".join(base_headers + par_headers)

        np.savetxt(lc_path, full_table, delimiter=",", fmt="%s", header=full_header, comments="")

        plot_flux_lightcurve(
            tmeds=tmeds_lc,
            rates=rate,
            e_tmeds=None,
            e_rates=e_rate,
            fls=fls,
            e_low_fls=e_low_fls,
            e_hi_fls=e_hi_fls,
            pars_dict=pars_dict_for_plot,
            figname_flux=plot_path,
            figname_pars=plot_pars_path,
            binning_method=binning_method,
            time_zero=tstart
        )

        slice_pattern = f"raw_spectrum_slice_*_{args.suffix}.png" if args.suffix else "raw_spectrum_slice_*.png"
        print(f"Successfully generated flux light curve ({binning_method} binning, {nbins_total} bins).")
        print(f"Outputs: {lc_path.name}, {plot_path.name}, {plot_pars_path.name}, {slice_pattern}")

if __name__ == "__main__":
    cosi_lightcurve()
