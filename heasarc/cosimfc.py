import numpy as np
import os

from astropy.io import fits
from astropy.time import Time
import astropy.units as u
from astropy.table import Table

import cosipy
import h5py
import numpy as np

import healpy as hp

import os
import sys

from cosipy.response import RspArfRmfConverter, FullDetectorResponse, RspConverter
from cosipy.response.RspConverter import RspConverter
from cosipy.polarization.polarization_axis import PolarizationAxis

from heasoftpy import ftchecksum, ftverify
from heasoftpy import Config
Config.allow_failure = True

from histpy import Axis, Axes, HealpixAxis 
from histpy import Histogram

from mhealpy import HealpixBase, MAX_NSIDE

from scoords import SpacecraftFrame, Attitude

from pathlib import Path

# to provide metadata attributes to ._drm attribute to mimic h5py
from types import SimpleNamespace

def convert_h5_to_fits(h5_path, fits_path, h5_dataset_name='COUNTS',  chunk_size=1000, overwrite=True):
    """
    Converts an HDF5 formatted response to a FITS formatted response file
    
    :param h5_path: full path to hdf5 formatted response file
    :param fits_path: directory path to converted FITS formatted response 
    :param  h5_dataset_name: name of dataset in the hdf5 file
    :param chunk_size=1000: chunk size to use to read the hdf5 file 
    :param overwrite=True: if True, overwrite file
    """
    
    import h5py
    import os
    
    """
    Converts a large HDF5 dataset to FITS format using chunking.
    """
    
    # create a cosipy.response.FullDetectorResponse.FullDetectorResponse object
    
    rh5 = FullDetectorResponse.open(h5_path)
    
    with h5py.File(h5_path, 'r') as h5_file:
        
        dset = h5_file['DRM'][h5_dataset_name]
        shape = dset.shape
        dtype = dset.dtype
        eff_area = np.asarray(h5_file['DRM']['EFF_AREA'])

        print(f"Dataset Shape: {shape}")
        print(f"Data Type: {dtype}")

        # 1. Create a placeholder FITS file with the correct shape
        # We create a primary HDU with a small dummy array first
        header = fits.Header()
        header['COMMENT'] = "Converted from HDF5"
        header['COMMENT'] = f"HDF5 = {h5_path}"
        
        # Create an empty file of the required size on disk
        primary_hdu = fits.PrimaryHDU(data=None, header=header)
        # Note: We use a 'stub' to initialize, then resize
        #ndummy_data = np.zeros((1,) * len(shape), dtype=dtype)
        #print(f'Size of dummy_data for FITS file = {len(shape)}')
        primary_hdu.data = dset
        # same primary keywords as create_response_fits: rebuild the .rsp header values that
        # RspConverter parses, from the .rsp headers kept in the hdf5 file
        rsp_headers = rh5.headers
        norm, *norm_params = rsp_headers['SP'].split()
        hdr = {'nevents_sim': int(rsp_headers['TS']),
               'area_sim': float(rsp_headers['SA']),
               'norm': norm,
               'norm_params': RspConverter()._validate_norm_params(norm, norm_params),
               'nbins': int(np.prod(shape)),
               'pa_convention': None if rh5.pa_convention is None else rh5.pa_convention.registered_name,
               'headers': rsp_headers}
        for key, value in convert_hdr2fits(hdr).items():
            primary_hdu.header[key] = value
        # Create primary HEADER keywords
        primary_hdu.header['TELESCOP'] = ('COSI', 'Name of Observatory')
        primary_hdu.header['INSTRUME'] = ('GCT', 'Germanium Compton Telescope')
        primary_hdu.header['CCLS0001'] = 'CPF'
        primary_hdu.header['CDTP0001'] = 'DATA'
        primary_hdu.header['CCNM0001'] = ('FULL_RESPONSE','hypercube response')
        primary_hdu.header['CBD10001'] = ('THETA(0.0)deg','Sample boundary')
        primary_hdu.header['CBD20001'] = 'NONE'
        primary_hdu.header['CBD30001'] = 'NONE'
        primary_hdu.header['CBD40001'] = 'NONE'
        primary_hdu.header['CBD50001'] = 'NONE'
        primary_hdu.header['CBD60001'] = 'NONE'
        primary_hdu.header['CBD70001'] = 'NONE'
        primary_hdu.header['CBD80001'] = 'NONE'
        primary_hdu.header['CBD90001'] = 'NONE'
        primary_hdu.header['CVSD0001'] = '2026-01-01'
        primary_hdu.header['CVST0001'] = '12:00:00'
        primary_hdu.header['HDUCLASS'] = 'OGIP'
        primary_hdu.header['HDUCLAS1'] = 'RESPONSE'
        primary_hdu.header['HDUCLAS2'] = 'RSP_MATRIX'
        primary_hdu.header['HDUCLAS3'] = 'FULL'
        # image axis keywords: FITS axis n is numpy axis ndim-n, so CTYPE1 is the last axis.
        # CTYPE is the axis label, matching the axis extension names (EXTNAME).
        # CSYS is the HEALPix axis's coordinate frame (e.g. 'spacecraftframe').
        for n, a in enumerate(reversed(rh5.axes), start=1):
            primary_hdu.header[f'CTYPE{n}'] = (a.label, f'Label of image axis {n}')
            if a.unit is not None:
                primary_hdu.header[f'CUNIT{n}'] = (a.unit.to_string(), f'Physical unit of image axis {n}')
            if isinstance(a, HealpixAxis) and a.coordsys is not None:
                primary_hdu.header[f'CSYS{n}'] = (a.coordsys.name, 'Coordinate frame')
        # HEALPix specific parameters
        primary_hdu.header['PIXTYPE'] = 'HEALPIX'
        nside = rh5._axes[0].nside
        primary_hdu.header['ORDERING'] = (rh5._axes[0].scheme,'HEALPix ordering scheme')
        primary_hdu.header['NSIDE'] = nside
        primary_hdu.header['NPIX'] = 12*nside**2  # 12 * NSIDE**2
        primary_hdu.header['DATE'] = (Time.now().fits, 'File creation date')        # Write header and data
        primary_hdu.writeto(fits_path, overwrite=overwrite)

    # create binary table of AXES edges and units and append to fits_path
    # each axis will have its own bintable extension with EXTNAME = axes[i].label
    # tunit = []
    names = ['EDGES']
    hdulist = fits.HDUList()

    print('Appending Edges to FITS file')
    
    for a in rh5.axes:
        cols=a.edges
        if isinstance(a, PolarizationAxis):
            cols = cols.angle   # PolarizationAngle -> astropy Angle (deg)
        #cols.append(a.centers.append(-1))
        t = Table([cols], names=names)
        thdu = fits.BinTableHDU(t)
        axdesc = rh5._drm['AXIS_DESCRIPTIONS'].attrs[a.label]
        thdu.header['EXTNAME'] = (str(a.label),'axis label')
        thdu.header['EXTDESC'] = (axdesc,'Extension description')
        thdu.header['TELESCOP'] = ('COSI', 'Observatory Name')
        thdu.header['INSTRUME'] = ('GCT', 'Germanium Compton Telescope')
        thdu.header['CCLS0001'] = 'CPF'
        thdu.header['CDTP0001'] = 'DATA'
        thdu.header['CCNM0001'] = ('FULL_IRF','Full Instrument Response File')
        thdu.header['CBD10001'] = 'THETA(0.0)deg'
        thdu.header['CBD20001'] = 'NONE'
        thdu.header['CBD30001'] = 'NONE'
        thdu.header['CBD40001'] = 'NONE'
        thdu.header['CBD50001'] = 'NONE'
        thdu.header['CBD60001'] = 'NONE'
        thdu.header['CBD70001'] = 'NONE'
        thdu.header['CBD80001'] = 'NONE'
        thdu.header['CBD90001'] = 'NONE'
        thdu.header['CVSD0001'] = '2026-01-01'
        thdu.header['CVST0001'] = '12:00:00'
        # thdu.header['HDUCLASS'] = 'OGIP'
        # thdu.header['HDUCLAS1'] = 'RESPONSE'
        # thdu.header['HDUCLAS2'] = 'RSP_MATRIX'
        # thdu.header['HDUCLAS1'] = 'FULL'
        thdu.header['DATE'] = (Time.now().fits, 'File creation date')

        try:
            tu= a.edges.unit
        except Exception as e:
            tu=''
        if len(str(tu))>0:
            thdu.header['TUNIT1']= (f"{str(tu).strip()}","physical unit of axis")
            
        # axis metadata: HIERARCH keywords as in the CALDB ICD, plus standard HEALPix keywords
        thdu.header['HIERARCH SCALE'] = (a.axis_scale, 'Axis binning scale')
        if isinstance(a, HealpixAxis):
            thdu.header['HIERARCH ORDER'] = (a.order, 'HEALPix order: log2(NSIDE)')
            thdu.header['HIERARCH SCHEME'] = (a.scheme, 'HEALPix pixel ordering')
            thdu.header['HIERARCH NPIXRATIOMAX'] = (MAX_NSIDE**2 // a.nside**2, 'Max pixel ratio')
            thdu.header['PIXTYPE'] = ('HEALPIX', 'Sky pixelization type')
            thdu.header['NSIDE'] = (a.nside, 'HEALPix resolution parameter')
            thdu.header['NPIX'] = (a.npix, 'Number of HEALPix pixels')
            thdu.header['ORDERING'] = (a.scheme, 'HEALPix pixel ordering')
            if a.coordsys is not None:
                thdu.header['COORDSYS'] = (a.coordsys.name, 'Coordinate frame of this HEALPix axis')

        hdulist.append(thdu)    
    # Add Effective Area
    t = Table([eff_area], names=['EFF_AREA'])   
    thdu = fits.BinTableHDU(t)
    thdu.header['EXTNAME'] = ('EFF_AREA')
    # unit of the response (counts are unitless), from DRM.attrs['UNIT'] in the hdf5 file
    thdu.header['TUNIT1'] = (rh5.unit.to_string(), 'physical unit of effective area')
    thdu.header['TELESCOP'] = ('COSI', 'Observatory Name')
    thdu.header['INSTRUME'] = ('GCT', 'Germanium Compton Telescope')
    thdu.header['CCLS0001'] = 'CPF'
    thdu.header['CDTP0001'] = 'DATA'
    thdu.header['CCNM0001'] = ('FULL_IRF','Full Instrument Response File')
    thdu.header['CBD10001'] = 'THETA(0.0)deg'
    thdu.header['CBD20001'] = 'NONE'
    thdu.header['CBD30001'] = 'NONE'
    thdu.header['CBD40001'] = 'NONE'
    thdu.header['CBD50001'] = 'NONE'
    thdu.header['CBD60001'] = 'NONE'
    thdu.header['CBD70001'] = 'NONE'
    thdu.header['CBD80001'] = 'NONE'
    thdu.header['CBD90001'] = 'NONE'
    thdu.header['CVSD0001'] = '2026-01-01'
    thdu.header['CVST0001'] = '12:00:00'
    thdu.header['HDUCLASS'] = 'OGIP'
    thdu.header['HDUCLAS1'] = 'SPECRESP'
    # thdu.header['HDUCLAS2'] = 'RSP_MATRIX'
    # thdu.header['HDUCLAS1'] = 'FULL'
    thdu.header['DATE'] = (Time.now().fits, 'File creation date') 
    # append thdu to hdulist
    hdulist.append(thdu)
    
    # append hdulist to the output fits file fits_path 
    #     Open the destination file in append mode
    with fits.open(fits_path, mode='append') as destination_hdul:
        # Loop through and append everything except the PrimaryHDU at index 0
        for hdu in hdulist[1:]:
            destination_hdul.append(hdu)    
        # Exiting the 'with' block flushes the extensions to disk and closes the file safely
    # add checksums
    stat = ftchecksum(infile = fits_path, update=True)
    
    print(f"\nConversion complete: {fits_path}")


def rsp2fits(drmdir = '/home/idies/workspace/Temporary/cositesting/scratch/cosi/rsp',
             rspname = 'ResponseContinuum.o3.e100_10000.b10log.s10396905069491.m2284.filtered.nonsparse.binnedimaging.imagingresponse.rsp',
             rspnamefits = 'response_from_rsp.fits', overwrite=True):
    """
    Creates a FITS-formatted response file from ascii-formatted response file produced by megalib

    :param drmdir: directory where the ascii-formatted response file produced by megalib (the .rsp file) is stored
    :param rspname: name of .rsp file
    :param rspnamefits: name of the output FITS formatted response file

    returns: 0 if successful, 1 if problem
    """
    # create RspConverter object
    r = RspConverter()
    # open .rsp format (i.e. ascii formatted response from megalib) as an RspConverter object 
    rspfile =os.path.join(drmdir, rspname)
    with r._open_rsp(rspfile,'rt') as f:
        # get axs, hdr, axis order
        axes, hdr, fd_axis_order = r._read_response_header(f)
        # get effective area
        eff_area = r._get_eff_area_correction(axes, hdr)
        # get counts
        nbins = hdr["nbins"]
        elt_type = r._get_min_elt_type(rspfile)
        counts = r._read_counts(f, axes, nbins, elt_type)
    # reorder axes
    ax_order = [ ax for ax in fd_axis_order if ax in axes.labels ]
    idx_order = axes.label_to_index(ax_order)
    axes = axes[idx_order]
    # transpose counts into the output axis order
    counts = counts.transpose(idx_order)
    # create FITS format response file
    try:
        create_response_fits(counts, hdr, axes, eff_area, filename=rspnamefits, overwrite=overwrite)
    except Exception as e:
        print(f'Error creating FITS response file ({e})')
        return 1
    return 0

def create_response_fits(counts, hdr, axes, eff_area, filename='response.fits', overwrite=True):
    """
    Creates a FITS file from a counts array and a header dictionary.
    
    Parameters:
    - counts: numpy array (768, 10, 10, 30, 768)
    - hdr: dict-like object containing header strings/values from axes, hdr, fd_axis_order = r._read_response_header(f)
    - axes: histpy Axes of the response, in the same order as the counts array
    - eff_area: effective area correction per Ei bin (scalar or array), from r._get_eff_area_correction(axes, hdr)
    - filename: str, the output filename
    """
    print(f'Writing {filename}')
    print(f'Time = {Time.now()}')
    # 1. Create the Primary HDU with the counts data
    # Note: Astropy will automatically handle the mapping of the 5D numpy array
    primary_hdu = fits.PrimaryHDU(data=counts)
    
    # 2. Populate the header
    # We iterate through the hdr dictionary and add items to the FITS header
    hdr = convert_hdr2fits(hdr)
    for key, value in hdr.items():
        try:
            # FITS keys are limited to 8 characters; astropy handles longer keys 
            # using the HIERARCH convention automatically.
            primary_hdu.header[key] = value
        except Exception as e:
            print(f"Could not add key {key}: {e}")
    primary_hdu.header['TELESCOP'] = ('COSI', 'Name of Observatory')
    primary_hdu.header['INSTRUME'] = ('GCT', 'Germanium Compton Telescope')
    primary_hdu.header['CCLS0001'] = 'CPF'
    primary_hdu.header['CDTP0001'] = 'DATA'
    primary_hdu.header['CCNM0001'] = ('FULL_RESPONSE','hypercube response')
    primary_hdu.header['CBD10001'] = ('THETA(0.0)deg','Sample boundary')
    primary_hdu.header['CBD20001'] = 'NONE'
    primary_hdu.header['CBD30001'] = 'NONE'
    primary_hdu.header['CBD40001'] = 'NONE'
    primary_hdu.header['CBD50001'] = 'NONE'
    primary_hdu.header['CBD60001'] = 'NONE'
    primary_hdu.header['CBD70001'] = 'NONE'
    primary_hdu.header['CBD80001'] = 'NONE'
    primary_hdu.header['CBD90001'] = 'NONE'
    primary_hdu.header['CVSD0001'] = '2026-01-01'
    primary_hdu.header['CVST0001'] = '12:00:00'
    primary_hdu.header['HDUCLASS'] = 'OGIP'
    primary_hdu.header['HDUCLAS1'] = 'RESPONSE'
    primary_hdu.header['HDUCLAS2'] = 'RSP_MATRIX'
    primary_hdu.header['HDUCLAS3'] = 'FULL'
    
    # image axis keywords: FITS axis n is numpy axis ndim-n, so CTYPE1 is the last axis.
    # CTYPE is the axis label, matching the axis extension names (EXTNAME).
    # CSYS is the HEALPix axis's coordinate frame (e.g. 'spacecraftframe').
    for n, a in enumerate(reversed(axes), start=1):
        primary_hdu.header[f'CTYPE{n}'] = (a.label, f'Label of image axis {n}')
        if a.unit is not None:
            primary_hdu.header[f'CUNIT{n}'] = (a.unit.to_string(), f'Physical unit of image axis {n}')
        if isinstance(a, HealpixAxis) and a.coordsys is not None:
            primary_hdu.header[f'CSYS{n}'] = (a.coordsys.name, 'Coordinate frame')
    
    # HEALPix specific parameters
    primary_hdu.header['PIXTYPE'] = 'HEALPIX'
    primary_hdu.header['ORDERING'] = (axes[0].scheme,'HEALPix ordering scheme')
    primary_hdu.header['NSIDE'] = axes[0].nside
    primary_hdu.header['NPIX'] = axes[0].npix   # 12 * NSIDE**2
    # Reference coordinates (usually 0,0 for spacecraft center)
    #  need to check wcs keywords for the healpix map (CRVALS, CRPIX , CTYPE etc)
    # primary_hdu.header['CRVAL5'] = 0.0
    # primary_hdu.header['CRVAL6'] = 0.0
    # primary_hdu.header['CRPIX5'] = 0.0
    # primary_hdu.header['CRPIX6'] = 0.0
    #  # healpix WCS for psi-chi (longitude-latitude)
    # primary_hdu.header['CTYPE5'] = 'LN---HPX' # longitude
    # primary_hdu.header['CTYPE6'] = 'LT---HPX' # latitude
    # primary_hdu.header['CSYS5'] = 'SPACECRAFT'
    # HEALPix specific parameters
    # primary_hdu.header['PIXTYPE'] = 'HEALPIX'
    # primary_hdu.header['ORDERING'] = 'RING'      # or 'NESTED'
    # primary_hdu.header['NSIDE'] = axes[0].nside  # axes[0] in healpix              
    # primary_hdu.header['NPIX'] = axes[0].nside   # 12 * NSIDE**2
    # Reference coordinates (usually 0,0 for spacecraft center)
    # primary_hdu.header['CRVAL1'] = 0.0
    # primary_hdu.header['CRVAL2'] = 0.0
    # primary_hdu.header['CRPIX1'] = 1.0
    primary_hdu.header['DATE'] = (Time.now().fits, 'File creation date')

    hdul = fits.HDUList([primary_hdu])

    # create binary table of AXES edges and units (same layout as convert_h5_to_fits)
    # each axis will have its own bintable extension with EXTNAME = axes[i].label
    # tunit = []
    names = ['EDGES']

    for a in axes:
        cols=a.edges
        if isinstance(a, PolarizationAxis):
            cols = cols.angle   # PolarizationAngle -> astropy Angle (deg)
        #cols.append(a.centers.append(-1))
        t = Table([cols], names=names)
        thdu = fits.BinTableHDU(t)
        axdesc = RspConverter.axis_description[a.label]
        thdu.header['EXTNAME'] = (str(a.label),'axis label')
        thdu.header['EXTDESC'] = (axdesc,'Extension description')
        thdu.header['TELESCOP'] = ('COSI', 'Observatory Name')
        thdu.header['INSTRUME'] = ('GCT', 'Germanium Compton Telescope')
        thdu.header['CCLS0001'] = 'CPF'
        thdu.header['CDTP0001'] = 'DATA'
        thdu.header['CCNM0001'] = ('FULL_IRF','Full Instrument Response File')
        thdu.header['CBD10001'] = 'THETA(0.0)deg'
        thdu.header['CBD20001'] = 'NONE'
        thdu.header['CBD30001'] = 'NONE'
        thdu.header['CBD40001'] = 'NONE'
        thdu.header['CBD50001'] = 'NONE'
        thdu.header['CBD60001'] = 'NONE'
        thdu.header['CBD70001'] = 'NONE'
        thdu.header['CBD80001'] = 'NONE'
        thdu.header['CBD90001'] = 'NONE'
        thdu.header['CVSD0001'] = '2026-01-01'
        thdu.header['CVST0001'] = '12:00:00'
        # thdu.header['HDUCLASS'] = 'OGIP'
        # thdu.header['HDUCLAS1'] = 'RESPONSE'
        # thdu.header['HDUCLAS2'] = 'RSP_MATRIX'
        # thdu.header['HDUCLAS1'] = 'FULL'
        thdu.header['DATE'] = (Time.now().fits, 'File creation date')

        try:
            tu= a.edges.unit
        except Exception as e:
            tu=''
        if len(str(tu))>0:
            thdu.header['TUNIT1']= (f"{str(tu).strip()}","physical unit of axis")

        # axis metadata: HIERARCH keywords as in the CALDB ICD, plus standard HEALPix keywords
        thdu.header['HIERARCH SCALE'] = (a.axis_scale, 'Axis binning scale')
        if isinstance(a, HealpixAxis):
            thdu.header['HIERARCH ORDER'] = (a.order, 'HEALPix order: log2(NSIDE)')
            thdu.header['HIERARCH SCHEME'] = (a.scheme, 'HEALPix pixel ordering')
            thdu.header['HIERARCH NPIXRATIOMAX'] = (MAX_NSIDE**2 // a.nside**2, 'Max pixel ratio')
            thdu.header['PIXTYPE'] = ('HEALPIX', 'Sky pixelization type')
            thdu.header['NSIDE'] = (a.nside, 'HEALPix resolution parameter')
            thdu.header['NPIX'] = (a.npix, 'Number of HEALPix pixels')
            thdu.header['ORDERING'] = (a.scheme, 'HEALPix pixel ordering')
            if a.coordsys is not None:
                thdu.header['COORDSYS'] = (a.coordsys.name, 'Coordinate frame of this HEALPix axis')

        hdul.append(thdu)
    # Add Effective Area
    # one value per Ei bin (the correction may be a scalar), as in RspConverter._create_h5
    eff_area = np.broadcast_to(eff_area, axes['Ei'].nbins)
    t = Table([eff_area], names=['EFF_AREA'])
    thdu = fits.BinTableHDU(t)
    thdu.header['EXTNAME'] = ('EFF_AREA')
    # same unit that RspConverter._create_h5 records for the response
    thdu.header['TUNIT1'] = ('cm2', 'physical unit of effective area')
    thdu.header['TELESCOP'] = ('COSI', 'Observatory Name')
    thdu.header['INSTRUME'] = ('GCT', 'Germanium Compton Telescope')
    thdu.header['CCLS0001'] = 'CPF'
    thdu.header['CDTP0001'] = 'DATA'
    thdu.header['CCNM0001'] = ('FULL_IRF','Full Instrument Response File')
    thdu.header['CBD10001'] = 'THETA(0.0)deg'
    thdu.header['CBD20001'] = 'NONE'
    thdu.header['CBD30001'] = 'NONE'
    thdu.header['CBD40001'] = 'NONE'
    thdu.header['CBD50001'] = 'NONE'
    thdu.header['CBD60001'] = 'NONE'
    thdu.header['CBD70001'] = 'NONE'
    thdu.header['CBD80001'] = 'NONE'
    thdu.header['CBD90001'] = 'NONE'
    thdu.header['CVSD0001'] = '2026-01-01'
    thdu.header['CVST0001'] = '12:00:00'
    thdu.header['HDUCLASS'] = 'OGIP'
    thdu.header['HDUCLAS1'] = 'SPECRESP'
    # thdu.header['HDUCLAS2'] = 'RSP_MATRIX'
    # thdu.header['HDUCLAS1'] = 'FULL'
    thdu.header['DATE'] = (Time.now().fits, 'File creation date')
    # append thdu to hdul
    hdul.append(thdu)

    # 3. Write to file

    hdul.writeto(filename, overwrite=overwrite)
    stat = ftchecksum(infile=filename, update=True)

    print(f"Successfully created {filename}")
    print(f'Time = {Time.now()}')

def convert_hdr2fits(hdr):
    try:
        hdr['NEVENTS'] = hdr.pop('nevents_sim')
    except:
        pass
    try:
        hdr['NBINS'] = hdr.pop('nbins')
    except:
        pass
        
    # Israel requests NORM keyword of form NORM    = 'Linear  10 10000'
    # the number of parameters depends on the normalization type (e.g. Mono has 0 or 1)
    norm_params = ' '.join(str(p) for p in hdr['norm_params'])
    hdr['NORM'] = (f"{hdr['norm']} {norm_params}".strip(), 'Spectral normalization type and parameters')

    # Israel suggested more descriptive names
    hdr['DRMTYPE'] = hdr['headers']['NM']
    hdr['SIMAREA'] = (hdr.pop('area_sim'),'Area of simulation')
    hdr['BEAM'] = hdr['headers']['BE']
    hdr['CENTERED'] = hdr['headers']['CE']
    hdr['DRMVERS'] = hdr['headers']['Version']
    # polarization angle convention, if any (needed for a Pol axis or relative coordinates)
    pa_convention = hdr.pop('pa_convention', None)
    if pa_convention is not None:
        hdr['PACONV'] = (pa_convention, 'Polarization angle reference convention')
    # for k in hdr['headers']:
    #     hdr[k] = hdr['headers'][k]
    del hdr['norm_params']
    del hdr['norm']
    del hdr['headers']
    return hdr
            

def create_response_bintable(counts, axes, hdr, outname='response.fits', overwrite=True):
    """
    Creates a FITS bintable from the MEGALIB ascii .rsp file
    :param counts: counts array from the .rsp file
    :param axes: axes values from the .rsp file
    :param hdr: header values from the .rsp file
    :param outname: name of output, FITS-formatted bintable
    :param overwrite: if true, overwrite file
    """

    import numpy as np
    from astropy.io import fits
    import astropy.units as u
    from astropy.time import Time


    print(f'Writing {outname}, start = {Time.now()}')

    
    # 1. Create the dummy data (2.1 GB - ensure you have RAM!)
    dims = counts.shape
    #     energy_in = np.linspace(0.1, 10.0, 10)
    #     energy_out = np.linspace(0.1, 10.0, 10)
    # off_axis = np.linspace(0, 2.0, 30)
    
    # 2. Define columns
    # Note: Astropy handles the TDIM string conversion for you
    col1 = fits.Column(name='RSP_CUBE', format=f'{np.prod(counts.shape)}E', 
                       dim=f'{counts.shape}', array=[counts])
    # build remaining columns from axes
    cols = []
    for i in range(len(axes)):
        a = axes[i]
        if isinstance(a.edges, u.Quantity):
            cols.append(fits.Column(name=a.label,
                                    format=f'{len(a.edges)}J',
                                    array=[a.edges.value],unit=a.edges.unit))
        else:
            cols.append(fits.Column(name=a[i].label,
                            format=f'{len(a.edges)}J',
                            array=[a.edges]))    
    # col3 = fits.Column(name='ENERG_OUT', format='10E', array=[energy_out])
    # col4 = fits.Column(name='OFF_AXIS', format='30E', array=[off_axis])

    # 3. Create HDU
    hdu = fits.BinTableHDU.from_columns(cols)
    
    # 4. Add custom keywords for HEALPIX info
    hdu.header['HEAL_S'] = 'SPACECRAFT'
    hdu.header['HEAL_C'] = 'CELESTIAL'
    hdu.header['NSIDE'] = 8 
    
    hdu.header['TELESCOP'] = ('COSI', 'Observatory Name')
    hdu.header['INSTRUME'] = ('GED', 'Observatory instrument')
    hdu.header['CCLS0001'] = ('CPF', 'CALDB class')
    hdu.header['CDTP0001'] = 'DATA'
    hdu.header['CCNM0001'] = ('BINS=_EDGES', 'CALDB codename')
    hdu.header['CBD10001'] = ('THETA(0.0)deg', 'Sample Boundary Constraint')
    hdu.header['CBD20001'] = 'NONE'
    hdu.header['CBD30001'] = 'NONE'
    hdu.header['CBD40001'] = 'NONE'
    hdu.header['CBD50001'] = 'NONE'
    hdu.header['CBD60001'] = 'NONE'
    hdu.header['CBD60001'] = 'NONE'
    hdu.header['CBD80001'] = 'NONE'
    hdu.header['CBD90001'] = 'NONE'
    hdu.header['CVSD0001'] = ('2026-01-01', 'Valid after this date...')
    hdu.header['CVST0001'] = ('12:00:00', '... and this time')
    hdu.header['HDUCLASS'] = ('OGIP', 'Office of Guest Investigator Programs')
    hdu.header['HDUCLAS1'] = 'RESPONSE'
    hdu.header['HDUCLAS2'] = 'RSP_MATRIX'
    hdu.header['HDUCLAS1'] = 'FULL'
    hdu.header['DATE'] = (Time.now().fits, 'File creation date')

    hdu.writeto(outname, overwrite=overwrite)

    print(f'Finished, end = {Time.now()}')

    return

#
# New methods for FullDetectorResponse to add Support for FITS formatted responses
# 

def new_open(cls, filename, dtype=None, pa_convention=None, cache_size=None):

    """
    Open a detector response file in either .h5 or .fits format

    From FullDetectorResponse.py 

    Parameters
    ----------
    filename : str, :py:class:`~pathlib.Path`
         Path to the response file
    dtype : numpy dtype or None
         Dtype of values to be returned when accessing response
         contents. If None, use the type stored in the file
    pa_convention : str, optional
        Polarization convention of response ('RelativeX', 'RelativeY', or 'RelativeZ')
    cache_size : int, optional
        Number of NuLambda slices' worth of memory to allocate to cache response chunks;
        if None, use default (which is too small for a useful cache)

    CHANGES

    20260616 added support for FITS response format MFC
    
    """

    filename = Path(filename)

    if filename.suffix == ".h5":
        return cls._open_h5(filename, dtype, pa_convention, cache_size)
    if filename.suffix == ".fits":
        return cls._open_fits(filename, dtype, pa_convention, cache_size)
        
    else:
        raise ValueError(
            "Unsupported file format. Only .h5 or .fits extension is supported.")

        
# @classmethod
# def _open_h5(cls, filename, dtype=None, pa_convention=None, cache_size=None):
#     """
#      Open a detector response h5 file.

#      Parameters
#      ----------
#      filename : str, :py:class:`~pathlib.Path`
#          Path to HDF5 file
#      dtype : numpy dtype or None
#          Dtype of values to be returned when accessing response
#          contents. If None, use the type stored in the file
#          (specifically, the type of EFF_AREA)
#      pa_convention : str, optional
#          Polarization convention of response ('RelativeX', 'RelativeY', or 'RelativeZ')
#      cache_size : int, optional
#         Number of NuLambda slices' worth of memory to allocate to cache response chunks;
#         if None, use default (which is too small for a useful cache)

#      """
#     new = cls(filename)

#     new._file = fits.open(filename)
#     new._drm = new[0].data # read response hypercube

#     # verify response format version
#     rsp_version = new._drm.attrs.get('VERSION', default=1)
#     if rsp_version != cls.rsp_version:
#         raise RuntimeError(f"Response format is version {rsp_version}; we require version {cls.rsp_version}")

#     new._axes = Axes.open(new._drm["AXES"])

#     if new._axes[0].label != "NuLambda":
#         raise RuntimeError("Full detector response must have NuLambda as its first dimension")

#     # axes minus NuLambda -- used for getting pixel slices for PSRs
#     new._rest_axes = new._axes[1:]

#     new._unit = u.Unit(new._drm.attrs['UNIT'])

#     # effective area correction for counts
#     ea = np.array(new._drm["EFF_AREA"])

#     # eff_area type determines return type of __getitem__
#     if dtype is not None:
#         ea = ea.astype(dtype, copy=False)
#     new._eff_area = ea

#     # Init HealpixMap (local coordinates, main axis)
#     HealpixBase.__init__(new,
#                          base=new._axes['NuLambda'],
#                          coordsys=SpacecraftFrame())

#     new.pa_convention = pa_convention
#     if 'Pol' in new._axes.labels and pa_convention not in ('RelativeX', 'RelativeY', 'RelativeZ'):
#         raise RuntimeError("Polarization angle convention of response "
#                            "('RelativeX', 'RelativeY', or 'RelativeZ') must be provided")

#     if (cache_size is not None):

#         # Create a cache big enough to hold cache_size NuLambda
#         # slices. We must reopen the HDF5 file to enable caching
#         # behavior.
#         ds = new._drm['COUNTS']
#         cache_bytes = np.prod(new._rest_axes.nbins) * ds.dtype.itemsize

#         new._file.close()
#         new._file = h5.File(filename, mode='r', rdcc_nbytes=cache_size*cache_bytes, rdcc_w0=0)
#         new._drm = new._file['DRM']

#     new._counts = new._drm['COUNTS']

#     return new

@classmethod
def _open_fits(cls, filename, dtype=None, pa_convention=None, cache_size=None):
    """
     Open a detector response FITS file.  Based on _open_h5 method

     Parameters
     ----------
     filename : str, :py:class:`~pathlib.Path`
         Path to FITS file
     dtype : numpy dtype or None
         Dtype of values to be returned when accessing response
         contents. If None, use the type stored in the file
         (specifically, the type of EFF_AREA) - MFC: HOW IS EFF_AREA STORED and RETRIEVED
     pa_convention : str, optional
         Polarization convention of response ('RelativeX', 'RelativeY', or 'RelativeZ') -  MFC: HOW IS PA_CONVENTION STORED and RETRIEVED?
     cache_size : int, optional
        Number of NuLambda slices' worth of memory to allocate to cache response chunks;
        if None, use default (which is too small for a useful cache)

     """
    new = cls(filename)

    filename = Path(filename)
    # new._file is the HDU 
    new._file =fits.open(filename)
    new._file.name = new._file.filename()
    new._file.filename = filename.absolute()
    # new._file.name = Path(filename)
    # new._drm = new._file['DRM']
    print('Creating new._drm')
    new._drm = dict()
    new._drm['COUNTS'] = new._file[0].data
    new._drm['AXIS_DESCRIPTIONS'] = SimpleNamespace(attrs={})

    # verify response format version
#    rsp_version = new._drm.attrs.get('VERSION', default=1)
#    if rsp_version != cls.rsp_version:
#        raise RuntimeError(f"Response format is version {rsp_version}; we require version {cls.rsp_version}")

#     MFC CREATE Axes object from Edges bintable extensions (hdu 1 to 5) in FITS response file
# new._axes = Axes.open(new._drm["AXES"])
    axes = []
    axnames = [h.name for h in new._file][1:-1]
    #for c in edges.columns:
    for a in axnames:
        #label = edges[c].name
        # unit = edges[c].unit
        # bins = edges[c][0]
        label = a
        print(f'Processing {label}')
        try:
            unit = new._file[a].header['TUNIT1']
        except:
            unit=''
            
        try:
            desc = new._file[a].header['EXTDESC']
        except:
            print(f"Could not find DESCRIPTION for {a}")
        new._drm['AXIS_DESCRIPTIONS'].attrs[a] = desc
        
        bins = new._file[a].data['EDGES']
        axes.append(Axis(bins, scale='linear', label=label, unit=unit))
    print('Creating new._axes attribute')
    new._axes = Axes(axes)

    if new._axes[0].label != "NuLambda":
        raise RuntimeError("Full detector response must have NuLambda as its first dimension")

    print('Defining new._rest_axes')
    # axes minus NuLambda -- used for getting pixel slices for PSRs
    new._rest_axes = new._axes[1:]

    print('Getting UNIT attribute')
    # the following should eventually be uncommented - the attrs call is incorrect for numpy arrays
    # new._unit = u.Unit(new._drm.attrs['UNIT'])

    # effective area correction for counts
    ea = np.array(new._file['EFF_AREA'].data['EFF_AREA'])

    print('Defining effective area')
    # eff_area type determines return type of __getitem__
    if dtype is not None:
        ea = ea.astype(dtype, copy=False)
    new._eff_area = ea
    new._drm['EFF_AREA'] = ea 

    print('Initializing HealpixMap')
    # this gives an ERROR
    # Init HealpixMap (local coordinates, main axis)
    try:
        HealpixBase.__init__(new,
                             base=new._axes['NuLambda'],
                             coordsys=SpacecraftFrame())
    except:
        print('Problem initializing HealpixBase')
        
    print('Defining PA convention')
    new._pa_convention = pa_convention
    if 'Pol' in new._axes.labels and pa_convention not in ('RelativeX', 'RelativeY', 'RelativeZ'):
        raise RuntimeError("Polarization angle convention of response "
                           "('RelativeX', 'RelativeY', or 'RelativeZ') must be provided")

    if (cache_size is not None):

        # Create a cache big enough to hold cache_size NuLambda
        # slices. We must reopen the HDF5 file to enable caching
        # behavior.
        ds = new._drm['COUNTS']
        cache_bytes = np.prod(new._rest_axes.nbins) * ds.dtype.itemsize

        new._file.close()
        new._file = h5.File(filename, mode='r', rdcc_nbytes=cache_size*cache_bytes, rdcc_w0=0)
        new._drm = new._file['DRM']

    new._counts = new._drm['COUNTS']

    print('Returning new response object')

    return new

def convert_acs_h5_to_fits(h5_path, fits_path, overwrite=True):
    
    """
    Converts an HDF5 formatted ACS response to a FITS formatted response file
    
    :param h5_path: full path to ACS hdf5 formatted response file
    :param fits_path: directory path to the ACS converted FITS formatted response 
    :param chunk_size=1000: chunk size to use to read the hdf5 file 
    :param overwrite=True: if True, overwrite file
    """
    
    import h5py
    import os
    from astropy.time import Time
    from astropy.io import fits

    from heasoftpy import Config
    Config.allow_failure = True
    from heasoftpy import ftchecksum, ftverify

    """
    Converts a large HDF5 dataset to FITS format using chunking.
    """
    
    # create a cosipy.response.FullDetectorResponse.FullDetectorResponse object
    
    # rh5 = FullDetectorResponse.open(h5_path)

    # 1. Create an empty Primary HDU (no data array)
    primary_hdu = fits.PrimaryHDU()
    primary_hdu.header['TELESCOP'] = ('COSI', 'Name of Observatory')
    primary_hdu.header['INSTRUME'] = ('ACS', 'Anti-Coincidence Shield')
    primary_hdu.header['DATE'] = (Time.now().fits, 'File creation date')


    hdulist = [primary_hdu]
    
    with h5py.File(h5_path, 'r') as f:

        print(f'Reading {h5_path}')

        nside = f.attrs['nside']
        scheme = f.attrs['scheme']

        for k in list(f.keys()):
            print(f'Instrument = {k}')

            image_hdu = fits.ImageHDU(data=f[k], name=f'{k}_RESPONSE')

            image_hdu.header['PIXTYPE'] = ('HEALPIX', 'HEALPix pixelization')
            image_hdu.header['ORDERING'] = ('RING', 'Pixel ordering scheme')

            image_hdu.header['NSIDE'] = (nside,'HEALPIX NSIDE')
            image_hdu.header['SCHEME'] = (scheme,'HEALPIX Scheme')
            image_hdu.header['NPIX'] = (12*nside**2, 'Total number of HEALPix pixels')
            
            # Axis labels/units
            image_hdu.header['CTYPE1'] = ('ENERGY', 'Third dimension axis')
            image_hdu.header['CUNIT1'] = 'keV'
            image_hdu.header['CTYPE2'] = ('CHANNEL', 'Second dimension axis')
            image_hdu.header['CTYPE3'] = ('HEALPIX', 'First dimension axis')

            image_hdu.header['TELESCOP'] = ('COSI', 'Name of Observatory')
            image_hdu.header['INSTRUME'] = ('ACS', 'Anti-Coincidence Shield')
            image_hdu.header['DETNAM'] = (k, 'ACS BGO Crystal')
            image_hdu.header['CCLS0001'] = 'CPF'
            image_hdu.header['CDTP0001'] = 'DATA'
            image_hdu.header['CCNM0001'] = ('FULL_RESPONSE','hypercube response')
            image_hdu.header['CBD10001'] = ('NONE','Calibration boundary (if needed)')
            image_hdu.header['CBD20001'] = 'NONE'
            image_hdu.header['CBD30001'] = 'NONE'
            image_hdu.header['CBD40001'] = 'NONE'
            image_hdu.header['CBD50001'] = 'NONE'
            image_hdu.header['CBD60001'] = 'NONE'
            image_hdu.header['CBD60001'] = 'NONE'
            image_hdu.header['CBD80001'] = 'NONE'
            image_hdu.header['CBD90001'] = 'NONE'
            image_hdu.header['CVSD0001'] = ('2026-01-01','Validity Start Date')
            image_hdu.header['CVST0001'] = ('12:00:00', 'Validity Start Time')
            image_hdu.header['HDUCLASS'] = ('OGIP', 'Office of Guest Investigators Programs')
            image_hdu.header['HDUCLAS1'] = 'RESPONSE'
            image_hdu.header['HDUCLAS2'] = 'RSP_MATRIX'
            image_hdu.header['HDUCLAS3'] = 'FULL'

            hdulist.append(image_hdu)


            # now add channel and photon energy bin edges (use 
            edges = []
            for ak in f[k].attrs.keys():
                
                attr_data = np.asarray(f[k].attrs[ak], dtype=np.float64)
                
                col = fits.Column(
                    name=ak, 
                    format="PD()",    
                    unit="",            
                    array=np.array([attr_data], dtype=object)
                )
                
                edges.append(col)
            
            edges_hdu = fits.BinTableHDU.from_columns(edges, name=f"EDGES")
            
            edges_hdu.header['EXTNAME']= (f'{k}-EDGES','Edges of response matrix')
            edges_hdu.header['INSTRUME'] =  ('ACS', 'Anti-Coincidence Shield')
            edges_hdu.header['DETNAM'] = (k, 'ACS BGO Crystal')
            edges_hdu.header['CCLS0001'] = 'CPF'
            edges_hdu.header['CDTP0001'] = 'DATA'
            edges_hdu.header['CCNM0001'] = ('EDGES','hypercube response')
            edges_hdu.header['CBD10001'] = ('NONE','Calibration boundary (if needed)')
            edges_hdu.header['CBD20001'] = 'NONE'
            edges_hdu.header['CBD30001'] = 'NONE'
            edges_hdu.header['CBD40001'] = 'NONE'
            edges_hdu.header['CBD50001'] = 'NONE'
            edges_hdu.header['CBD60001'] = 'NONE'
            edges_hdu.header['CBD60001'] = 'NONE'
            edges_hdu.header['CBD80001'] = 'NONE'
            edges_hdu.header['CBD90001'] = 'NONE'
            edges_hdu.header['CVSD0001'] = ('2026-01-01','Validity Start Date')
            edges_hdu.header['CVST0001'] = ('12:00:00', 'Validity Start Time')
            edges_hdu.header['HDUCLASS'] = ('OGIP', 'Office of Guest Investigators Programs')
            edges_hdu.header['HDUCLAS1'] = 'RESPONSE'
            edges_hdu.header['HDUCLAS2'] = 'EDGES'


            hdulist.append(edges_hdu)


        HDULIST = fits.HDUList(hdulist)
        HDULIST.writeto(fits_path, overwrite=overwrite)

    # add checksums
    print('Updating FITS checksums')
    stat = ftchecksum(infile = fits_path, update=True)
    
    print(f"\nConversion complete: {fits_path}")
