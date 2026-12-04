from pathlib import Path
from cosipy.spacecraftfile import SpacecraftHistory
from cosipy.response import FullDetectorResponse
#
#Define the data directory:
#
DATA_DIR = Path('./')
#
# Define path for response, ori, data, and background
full_detector_response_path = DATA_DIR / 'ResponseContinuum.o3.e100_10000.b10log.s10396905069491.m2284.filtered.nonsparse.binnedimaging.imagingresponse.h5'
orientation_path = DATA_DIR / 'DC4_final_530km_3_month_with_slew_1sbins_GalacticEarth_SAA.fits'
#
# Generate the extended response in Galactic coordinates
#
extended_source_response_path = DATA_DIR / 'extended_source_response_continuum.h5'
#
if not Path(extended_source_response_path).exists():
    #
    # load response and orientation
    full_detector_response = FullDetectorResponse.open(full_detector_response_path)
    orientation = SpacecraftHistory.open(orientation_path)
    #
    # generate your extended source response
    #
    extended_source_response = full_detector_response.get_extended_source_response(orientation,
                                                                                   coordsys='galactic',
                                                                                   nside_scatt_map=None,
                                                                                   earth_occ=True)

    # save the extended source response
    extended_source_response.write(extended_source_response_path, overwrite=False)
else:
    print(f"{extended_source_response_path} already exists")