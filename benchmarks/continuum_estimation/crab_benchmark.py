"""Check the public Crab inputs and score the same masked cells in every run."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "inputs"
RESULTS_DIR = PROJECT_DIR / "results"
TUTORIAL_KEY_PREFIX = "COSI-SMEX/cosipy_tutorials/background_estimationNN"
BACKGROUND_KEY_PREFIX = "COSI-SMEX/DC3/Data/Backgrounds/Ge/Binned_BG_Files"
INPUT_FILES = {
    "combined": (
        f"{TUTORIAL_KEY_PREFIX}/crab_and_bg_combined_binned_data.h5",
        "f5ee6f356ebc30a3168a1697c4ec2bdc",
    ),
    "crab": (
        f"{TUTORIAL_KEY_PREFIX}/crab_binned_data.hdf5",
        "405862396dea2be79d7892d6d5bb50d8",
    ),
    "psr": (
        f"{TUTORIAL_KEY_PREFIX}/crab_psr.h5",
        "700ea171dd52a989deb0810b20302b0d",
    ),
    "background": (
        f"{BACKGROUND_KEY_PREFIX}/Total_BG_3months_binned_for_continuum_filtered_with_SAAcut.hdf5",
        "270ba55f0da6bc25d4919709ae6a31c2",
    ),
}


def verified_input(input_dir, name, *, fetch=False):
    """Check one input file and return its path, checksum and size."""
    object_key, expected_checksum = INPUT_FILES[name]
    path = input_dir / Path(object_key).name
    if fetch:
        from cosipy.util import fetch_wasabi_file

        input_dir.mkdir(parents=True, exist_ok=True)
        fetch_wasabi_file(object_key, output=str(path), checksum=expected_checksum)
    if not path.is_file():
        raise ValueError(f"Missing {path}. Fetch with run_interp_baseline.py --fetch.")

    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "md5").hexdigest()
    if checksum != expected_checksum:
        raise ValueError(f"Checksum mismatch for {path}: {checksum}")
    return path, {
        "path": str(path.resolve()),
        "md5": checksum,
        "bytes": path.stat().st_size,
    }


def verified_inputs(input_dir, *, fetch=False):
    paths = {}
    provenance = {}
    for name in INPUT_FILES:
        paths[name], provenance[name] = verified_input(input_dir, name, fetch=fetch)
    return paths, provenance


def containment_fraction(value):
    fraction = float(value)
    if not 0 < fraction < 1:
        raise ValueError("Containment must be between 0 and 1.")
    return fraction


def masked_scores(mask, estimate, truth):
    """Measure bias, MAE and RMSE in the cells selected by the mask."""
    if mask.shape != estimate.shape or mask.shape != truth.shape:
        raise ValueError("Mask, estimate and background truth must have matching shapes.")
    predicted_counts = np.asarray(estimate[mask], dtype=float)
    true_counts = np.asarray(truth[mask], dtype=float)
    if not np.isfinite(predicted_counts).all() or not np.isfinite(true_counts).all():
        raise ValueError("Masked cells contain non-finite predictions or truth counts.")

    residuals = predicted_counts - true_counts
    true_total = float(true_counts.sum())
    return {
        "masked_pixels": int(mask.sum()),
        "truth_counts": true_total,
        "estimated_counts": float(predicted_counts.sum()),
        "relative_bias": float(residuals.sum() / true_total) if true_total else None,
        "mae_counts_per_pixel": float(np.mean(np.abs(residuals))) if residuals.size else None,
        "rmse_counts_per_pixel": float(np.sqrt(np.mean(residuals**2))) if residuals.size else None,
    }


def masked_scores_by_energy(mask, estimate, truth):
    return [
        {"Em_bin": index, **masked_scores(mask[index], estimate[index], truth[index])}
        for index in range(truth.shape[0])
    ]


def write_report(output_dir, rows, summary):
    with (output_dir / "masked_recovery_by_energy.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (output_dir / "run.json").write_text(report + "\n", encoding="utf-8")
    print(report)
