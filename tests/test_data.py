import json

import numpy as np
import pytest

from cardiofed import paths
from cardiofed.constants import CLASSES, HOSPITALS, SPLITS
from cardiofed.data.cohort import build_cohort, load_split, read_manifest
from cardiofed.data.partition import STRATEGIES, assign_hospitals
from cardiofed.data.preprocessing import preprocess, standardise_upload
from cardiofed.data.ptbxl import rhythm_class


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        ({"NORM": 100.0, "SR": 0.0}, "NSR"),
        ({"AFIB": 0.0, "AFLT": 0.0}, "AF"),
        ({"PSVT": 0.0}, "TACHY"),
        ({"SR": 0.0, "AFIB": 0.0}, None),  # conflicting rhythms
        ({"SR": 0.0, "PACE": 0.0}, None),  # paced
        ({"NORM": 100.0}, None),  # no rhythm statement
    ],
)
def test_rhythm_class(codes, expected):
    assert rhythm_class(codes) == expected


def test_preprocess_removes_offset_wander_and_mains_noise():
    t = np.arange(1000) / 100
    qrs_band = np.sin(2 * np.pi * 10 * t)
    noisy = 5 + qrs_band + 3 * np.sin(2 * np.pi * 0.1 * t) + np.sin(2 * np.pi * 49 * t)
    output = preprocess(np.tile(noisy, (12, 1)))
    assert output.dtype == np.float32
    assert np.allclose(output.mean(-1), 0, atol=1e-4)
    assert np.allclose(output.std(-1), 1, atol=1e-3)
    assert np.corrcoef(output[0], qrs_band)[0, 1] > 0.98


def test_preprocess_keeps_flat_leads_at_zero_and_rejects_bad_input():
    signal = np.random.default_rng(0).normal(size=(12, 1000))
    signal[3] = 0.7
    assert np.all(preprocess(signal)[3] == 0)
    with pytest.raises(ValueError, match="expected"):
        preprocess(signal[:, :500])
    signal[0, 0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        preprocess(signal)


def test_standardise_upload_resamples_and_orients():
    t = np.arange(6000) / 500
    signal = np.tile(np.sin(2 * np.pi * 3 * t), (12, 1)).T  # (samples, leads) at 500 Hz
    output = standardise_upload(signal, 500)
    assert output.shape == (12, 1000)
    expected = np.sin(2 * np.pi * 3 * np.arange(1000) / 100)
    assert np.abs(output[0, 20:-20] - expected[20:-20]).max() < 0.02
    with pytest.raises(ValueError, match="10 seconds"):
        standardise_upload(signal[:2000], 500)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_partition_keeps_each_patient_in_one_hospital(records, strategy):
    hospital = assign_hospitals(records, strategy, seed=3)
    assert set(hospital) == set(range(len(HOSPITALS)))
    for patient in np.unique(records.patients):
        assert len(set(hospital[records.patients == patient])) == 1
    assert np.array_equal(hospital, assign_hospitals(records, strategy, seed=3))


def test_site_partition_follows_the_largest_sites(records):
    hospital = assign_hospitals(records, "site")
    for index in range(len(HOSPITALS)):
        assert len(np.unique(records.sites[hospital == index])) == 1


def test_cohort_is_complete_disjoint_and_pseudonymised(cohort, records):
    manifest = read_manifest(cohort)
    total, owners = 0, {}
    for key in HOSPITALS:
        for split in SPLITS:
            data = load_split(cohort, key, split)
            patients = np.load(paths.cohort_dir(cohort) / key / f"{split}_patients.npy")
            summary = manifest["hospitals"][key]["splits"][split]
            assert len(data) == len(data.signals) == summary["records"]
            assert sum(summary["class_counts"].values()) == len(data)
            total += len(data)
            for patient in set(patients):
                assert len(patient) == 16
                assert owners.setdefault(patient, (key, split)) == (key, split)
    assert total == len(records.labels)
    assert len(owners) == len(np.unique(records.patients))
    assert manifest["classes"] == list(CLASSES)
    json.dumps(manifest)


def test_cohort_rejects_a_patient_spanning_two_splits(workspace, records):
    folds = records.folds.copy()
    patient = np.flatnonzero(np.bincount(records.patients) > 1)[0]
    folds[np.flatnonzero(records.patients == patient)[0]] = folds[0] % 10 + 1
    folds[np.flatnonzero(records.patients == patient)[1]] = 10
    broken = type(records)(**{**vars(records), "folds": folds})
    with pytest.raises(ValueError, match="another split"):
        build_cohort(broken, "broken")


@pytest.mark.parametrize("name", ["../escape", "a/b", "", "a..b"])
def test_cohort_names_cannot_escape_the_data_folder(name):
    with pytest.raises(ValueError):
        paths.cohort_dir(name)
