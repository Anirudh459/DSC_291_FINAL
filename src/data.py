'''
Shared file paths and the data loader that every step uses.

Our predictions come from two of our midterm submissions, one per row of the
combined array:
    Row 0, classifier score:
        midterm_predictions/waveform_classification/waveform_classification_predictions.npy
        (our best classification submission)
    Row 1, predicted energy in keV:
        midterm_predictions/energy_regression/energy_regression_predictions.npy
        (our best energy regression submission)
'''
from pathlib import Path

import numpy as np

# folders and files of the repo, found from where this file sits
REPO = Path(__file__).resolve().parent.parent
CLASSIFICATION_FILE = REPO / "midterm_predictions" / "waveform_classification" / "waveform_classification_predictions.npy"
REGRESSION_FILE = REPO / "midterm_predictions" / "energy_regression" / "energy_regression_predictions.npy"
COHORT_FILE = REPO / "final_data" / "final_cohort_indices.npz"
RESULTS = REPO / "results"
COMBINED_FILE = RESULTS / "combined_predictions.npy"

# the four samples listed in the cohort file
SAMPLE_NAMES = ["A", "B", "C", "Target"]


def load_samples():
    '''
    Load the score and predicted energy of every event, and split the events
    into the four samples using the cohort file.

    Input:
        none (reads the combined predictions that step 1 writes, and the cohort file)
    Output:
        samples: a dictionary that maps each sample name (A, B, C, Target)
                 to a pair (score array, energy array) for its events
    '''
    # row 0 = score, row 1 = energy, one column per event
    predictions = np.load(COMBINED_FILE)
    # the cohort file lists which events belong to each sample
    cohort = np.load(COHORT_FILE)

    samples = {}
    for name in SAMPLE_NAMES:
        # pick out this sample's events from both rows
        indices = cohort[name]
        score = predictions[0, indices]
        energy = predictions[1, indices]
        samples[name] = (score, energy)
    return samples
