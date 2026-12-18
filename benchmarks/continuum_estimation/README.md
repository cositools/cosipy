# Testing continuum background estimates on the DC3 Crab

I started with the DC3 Crab tutorial because it includes a simulated background on its own. That gives me a way to check the counts under the source mask and see what happens to the fitted Crab spectrum when I change the background estimate.

## Run the comparison

Use Python 3.12 or newer with COSIPY installed. The GCN runner needs the COSIPY ML extras. Run interpolation with `--fetch` to download and check the four public files in `inputs/`. The scripts write the estimates and scores to `results/`.

```bash
cd benchmarks/continuum_estimation
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python run_interp_baseline.py --fetch
python run_harmonic_baseline.py
python run_poisson_baseline.py
python run_poisson_baseline.py --strengths 0.003 0.01 0.03 \
  --output-dir results/dc3_poisson_0p6_lower_strengths
python analyze_mask_geometry.py
python compare_crab_spectra.py \
  --background interpolation results/dc3_interp_0p6/interp_estimated_bg.h5 \
  --background harmonic results/dc3_harmonic_0p6/harmonic_estimated_bg.h5 \
  --background poisson_graph results/dc3_poisson_0p6/poisson_estimated_bg.h5 \
  --background poisson_graph_lower_strength results/dc3_poisson_0p6_lower_strengths/poisson_estimated_bg.h5
python -m pytest -q test_crab_benchmark.py test_poisson_baseline.py test_crab_spectrum.py
```

To run the corrected self-supervised GCN, use this fork with `python run_nn_baseline.py --epochs 20 --seed 0`. For the original GCN, use upstream commit `742e316430d457219796eaed71f0f5e3fb16ceb5` with the same settings and a separate output directory. I ran both on CPU with PyTorch `2.7.0+cpu` and PyTorch Geometric `2.7.0`. One epoch is enough to check that the pipeline starts.

## What I found

I used 0.6 containment for every method, which masks 75,410 cells. The flux column compares each fitted 300–1,000 keV Crab flux against the fit with the simulated background.

| Background | Masked count bias | MAE per masked cell | Fitted flux shift |
| --- | ---: | ---: | ---: |
| DC3 interpolation | −0.30% | 66.76 | +7.95% |
| HEALPix harmonic | −2.45% | 62.84 | −33.95% |
| Poisson graph, strength 0.03 | −3.09% | 67.35 | −38.79% |
| Poisson graph, strength 0.003 | −3.07% | 66.70 | −38.18% |
| Original GCN, 20 epochs per plane | −29.42% | 539.35 | — |
| Corrected GCN, 20 epochs per plane | −70.00% | 793.39 | — |

The harmonic fill had the smallest error per cell, but the Crab flux from the interpolation fit was closer to the reference. The Poisson fit picked its smoothing strength using connected holdouts outside the source mask. When I tried weaker smoothing, the fitted flux was still about 38% low.

For the spectrum comparison I folded a single power law through the precomputed response and fit it with a free background multiplier in the masked cells. The GCN results come from one seed and 20 epochs per plane. Fixing what the model sees and which cells enter the loss passed the regression test and increased the error on that run.

See the [COSIPY continuum tutorial](https://cositools-cosipy.readthedocs.io/en/latest/tutorials/background_estimation/continuum_estimation/BG_estimationNN_example.html) for the input files and the full spectral fitting workflow.

## Check how the background moves the Crab flux

```bash
python diagnose_crab_flux.py
```

I scanned 40% to 90% response containment, using the precomputed response to fit the same power law inside the source mask and across all cells. The CSV and plot have both the fitted shifts and a first-order prediction from the derivatives of source normalization, photon index, and background normalization. To see how much of the error comes from the fill, I ran each method with just the simulated background. Then I ran it with the Crab added to see how much the fill changes due to leakage. For the two linear methods I also checked the result by filling the Crab-only counts directly.

For the tutorial fit I used the full detector response, spacecraft history, and Crab Band model from the notebook. I kept the Band shape fixed and fit the Crab amplitude and background normalization. The script reports the integrated flux over the same 300–1,000 keV band as the power-law fit.

```bash
python compare_tutorial_fits.py \
  --detector-response /path/to/tutorial-response.h5 \
  --orientation /path/to/tutorial-orientation.fits \
  --spectral-model /path/to/crab_DC2_astromodel.yaml \
  --background interpolation results/dc3_interp_0p6/interp_estimated_bg.h5 \
  --background harmonic results/dc3_harmonic_0p6/harmonic_estimated_bg.h5 \
  --background poisson_0.03 results/dc3_poisson_0p6/poisson_estimated_bg.h5
```
