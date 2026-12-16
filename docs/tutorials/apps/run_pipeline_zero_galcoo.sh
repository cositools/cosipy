export MPLBACKEND=Agg
#
python get_pipeline_zero_data.py
#
#We need to precompute an extended psr in galactic coordinates to run the TS map.
#This may take time on a laptop
#
python get_extended_psr.py
#
export known_tstart=1836496300.0
export known_tstop=1836496388.0
#
#Bin full background
##
cosi-bindata --config pipeline_zero_galcoo.yaml --config_group "bindata_bk" --overwrite --suffix "galbkfull"
#
##Select in time and bin the data
##
cosi-bindata --config pipeline_zero_galcoo.yaml --config_group "bindata_soubk" --tmin $known_tstart --tmax $known_tstop \
--suffix "galbk_grbdc3" --overwrite
##
##Estimate the position of the transient using the TS map
##
cosi-tsdetect --config pipeline_zero_galcoo.yaml --overwrite --suffix "galcoorun" > cosi-tsdetect-galcoorun.txt
##
##
##
export measured_l=$(awk -F'[=,]' '/Galactic coordinate/ {print $2}' cosi-tsdetect-galcoorun.txt)
echo $measured_l
export measured_b=$(awk -F'[=,]' '/Galactic coordinate/ {print $4}' cosi-tsdetect-galcoorun.txt)
echo $measured_b
export error_coo=$(awk -F': ' '/Linear Size/ {print $2}' cosi-tsdetect-galcoorun.txt)
echo $error_coo
#
export l_max=$(echo "$measured_l + 3 * $error_coo" | bc -l)
export l_min=$(echo "$measured_l - 3 * $error_coo" | bc -l)
#
export b_max=$(echo "$measured_b + 3 * $error_coo" | bc -l)
export b_min=$(echo "$measured_b - 3 * $error_coo" | bc -l)
#
# Make lightcurves in counts at the estimated position.
# Demonstrated the three binning options available (native, equal_size and min_sn)
#
cosi-lightcurve --config pipeline_zero_galcoo.yaml --config_group "lightcurve_in_counts" \
--l $measured_l --b $measured_b --overwrite --suffix "native_bin_galcoorun"

cosi-lightcurve --config pipeline_zero_galcoo.yaml --config_group "lightcurve_in_counts" \
--l $measured_l --b $measured_b \
--override "binning:method = equal_size" "binning:nbins = 8." \
--overwrite --suffix "eqsize_bin_galcoorun"

cosi-lightcurve --config pipeline_zero_galcoo.yaml --config_group "lightcurve_in_counts" \
--l $measured_l --b $measured_b \
--override "binning:method = min_sn" "binning:min_sn = 10" \
--overwrite --suffix "minsn_bin_galcoorun"
#
#Fit the spectrum at the estimated position, with a power-law and then with a Band model.
# Refine the position by having l and b free in the fit within 3*pixel_size.
#
cosi-threemlfit --config pipeline_zero_galcoo.yaml --config_group "threemlfit_pw" \
--override "model:template (point source):position:l:value=$measured_l" \
"model:template (point source):position:b:value=$measured_b" \
"model:template (point source):position:l:free=true" \
"model:template (point source):position:l:min_value=$l_min" \
"model:template (point source):position:l:max_value=$l_max" \
"model:template (point source):position:b:free=true" \
"model:template (point source):position:b:min_value=$b_min" \
"model:template (point source):position:b:max_value=$b_max" \
--overwrite --suffix "pw_galcoorun"



cosi-threemlfit --config pipeline_zero_galcoo.yaml --config_group "threemlfit_band" \
--override "model:template_grb (point source):position:l:value=$measured_l" \
"model:template_grb (point source):position:b:value=$measured_b" \
"model:template_grb (point source):position:l:free=true" \
"model:template_grb (point source):position:l:min_value=$l_min" \
"model:template_grb (point source):position:l:max_value=$l_max" \
"model:template_grb (point source):position:b:free=true" \
"model:template_grb (point source):position:b:min_value=$b_min" \
"model:template_grb (point source):position:b:max_value=$b_max" \
--overwrite --suffix "band_galcoorun"
#
#Now make the lightcurve in flux. Use min_sn binning
#Use the refined position, fitted spectral parameters frozen and only normalization K free.
#
read refined_l refined_b band_K band_alpha band_xp band_beta band_piv < <(python -c "
from threeML import load_analysis_results_hdf
res = load_analysis_results_hdf('results_band_galcoorun.h5')
src = res.optimized_model['template_grb']
band = src.spectrum.main.Band
print(
    src.position.l.value,
    src.position.b.value,
    band.K.value,
    band.alpha.value,
    band.xp.value,
    band.beta.value,
    band.piv.value
)
")
export refined_l refined_b band_K band_alpha band_xp band_beta band_piv
#
cosi-lightcurve --config pipeline_zero_galcoo.yaml --config_group "lightcurve_in_flux" \
--override "model:template_grb (point source):position:l:value=$refined_l" \
"model:template_grb (point source):position:b:value=$refined_b" \
"model:template_grb (point source):spectrum:main:Band:K:value=$band_K" \
"model:template_grb (point source):spectrum:main:Band:alpha:value=$band_alpha" \
"model:template_grb (point source):spectrum:main:Band:alpha:free=False" \
"model:template_grb (point source):spectrum:main:Band:xp:value=$band_xp" \
"model:template_grb (point source):spectrum:main:Band:xp:free=False" \
"model:template_grb (point source):spectrum:main:Band:beta:value=$band_beta" \
"model:template_grb (point source):spectrum:main:Band:beta:free=False" \
--overwrite --suffix "galcoorun"