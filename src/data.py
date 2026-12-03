"""Shared file paths and data loading, used by every step.

Prediction row sources (the project description asks us to state them):
  - Row 0, classification score:
      midterm_predictions/waveform_classification/waveform_classification_predictions.npy
      (best classification submission, Gradescope id 444579448)
  - Row 1, reconstructed energy in keV:
      midterm_predictions/energy_regression/energy_regression_predictions.npy
      (best regression submission, Gradescope id 444397418)
"""
from pathlib import Path

import numpy as np

# Folder layout of the repo
REPO = Path(__file__).resolve().parent.parent
CLASSIFICATION_FILE = REPO / "midterm_predictions" / "waveform_classification" / "waveform_classification_predictions.npy"
REGRESSION_FILE = REPO / "midterm_predictions" / "energy_regression" / "energy_regression_predictions.npy"
COHORT_FILE = REPO / "final_data" / "final_cohort_indices.npz"
RESULTS = REPO / "results"
COMBINED_FILE = RESULTS / "combined_predictions.npy"

SAMPLE_NAMES = ["A", "B", "C", "Target"]


def load_samples():
    """Return a dict {sample name: (score array, energy array)}.

    Uses the combined (2, 35000) array written by step 1.
    """
    predictions = np.load(COMBINED_FILE)
    cohort = np.load(COHORT_FILE)

    samples = {}
    for name in SAMPLE_NAMES:
        indices = cohort[name]
        score = predictions[0, indices]
        energy = predictions[1, indices]
        samples[name] = (score, energy)
    return samples
