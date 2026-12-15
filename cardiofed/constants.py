"""Facts shared by every part of the project: signal shape, classes and hospitals."""

SAMPLING_RATE = 100  # Hz
DURATION_SECONDS = 10
SIGNAL_LENGTH = SAMPLING_RATE * DURATION_SECONDS
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
NUM_LEADS = len(LEADS)

CLASSES = ("NSR", "AF", "TACHY", "BRADY", "SARRH")
CLASS_NAMES = {
    "NSR": "Normal sinus rhythm",
    "AF": "Atrial fibrillation or flutter",
    "TACHY": "Supraventricular or sinus tachycardia",
    "BRADY": "Sinus bradycardia",
    "SARRH": "Sinus arrhythmia",
}
NUM_CLASSES = len(CLASSES)

# PTB-XL rhythm statements (SCP-ECG codes) and the class each one maps to.
RHYTHM_TO_CLASS = {
    "SR": "NSR",
    "AFIB": "AF",
    "AFLT": "AF",
    "STACH": "TACHY",
    "SVTAC": "TACHY",
    "PSVT": "TACHY",
    "SBRAD": "BRADY",
    "SARRH": "SARRH",
}
# Rhythm statements with no class here. A record carrying any of them is left out.
UNMAPPED_RHYTHMS = ("PACE", "SVARR", "BIGU", "TRIGU")

HOSPITALS = ("alpha", "beta", "gamma", "delta")
HOSPITAL_NAMES = {key: f"Hospital {key.title()}" for key in HOSPITALS}
SPLITS = ("train", "val", "test")
