from pathlib import Path
import mne
import numpy as np
import pandas as pd

# ==============================================================================
# 1. STIMULUS METADATA (StimVal -> Language & Exact Duration in Seconds)
# ==============================================================================
DURATION_MAP = {
    # Spanish (1-30)
    1: 4, 2: 4, 3: 4, 4: 4, 5: 4, 6: 4, 7: 4, 8: 4, 9: 4, 10: 8,
    11: 6, 12: 4, 13: 4, 14: 7, 15: 3, 16: 5, 17: 4, 18: 5, 19: 5, 20: 4,
    21: 8, 22: 5, 23: 4, 24: 4, 25: 5, 26: 5, 27: 7, 28: 4, 29: 4, 30: 3,
    # Italian (31-60)
    31: 5, 32: 4, 33: 5, 34: 5, 35: 5, 36: 4, 37: 4, 38: 4, 39: 4, 40: 5,
    41: 5, 42: 5, 43: 6, 44: 5, 45: 8, 46: 5, 47: 6, 48: 5, 49: 5, 50: 5,
    51: 5, 52: 5, 53: 5, 54: 5, 55: 4, 56: 4, 57: 6, 58: 5, 59: 6, 60: 5,
    # German (61-90)
    61: 4, 62: 5, 63: 5, 64: 3, 65: 4, 66: 4, 67: 4, 68: 5, 69: 5, 70: 3,
    71: 4, 72: 3, 73: 4, 74: 4, 75: 4, 76: 3, 77: 4, 78: 4, 79: 4, 80: 4,
    81: 3, 82: 4, 83: 4, 84: 4, 85: 4, 86: 4, 87: 4, 88: 4, 89: 4, 90: 4,
    # Korean (91-120)
    91: 3, 92: 3, 93: 4, 94: 3, 95: 4, 96: 3, 97: 3, 98: 4, 99: 4, 100: 4,
    101: 4, 102: 4, 103: 4, 104: 3, 105: 3, 106: 3, 107: 4, 108: 4, 109: 4, 110: 3,
    111: 3, 112: 4, 113: 4, 114: 4, 115: 3, 116: 3, 117: 4, 118: 4, 119: 3, 120: 3,
    # English (121-150)
    121: 5, 122: 6, 123: 5, 124: 3, 125: 3, 126: 4, 127: 5, 128: 4, 129: 4, 130: 3,
    131: 3, 132: 4, 133: 5, 134: 3, 135: 6, 136: 5, 137: 3, 138: 3, 139: 3, 140: 3,
    141: 5, 142: 5, 143: 4, 144: 4, 145: 3, 146: 4, 147: 4, 148: 5, 149: 5, 150: 3,
}


def get_language_info(stim_val: int) -> tuple[str, int]:
    """Returns (language_name, language_id) from StimVal (1-150)."""
    if 1 <= stim_val <= 30:
        return "Spanish", 0
    elif 31 <= stim_val <= 60:
        return "Italian", 1
    elif 61 <= stim_val <= 90:
        return "German", 2
    elif 91 <= stim_val <= 120:
        return "Korean", 3
    elif 121 <= stim_val <= 150:
        return "English", 4
    raise ValueError(f"Unknown StimVal: {stim_val}")


# ==============================================================================
# 2. E-PRIME LOG PARSER (.txt)
# ==============================================================================
def parse_eprime_txt(txt_path: Path) -> pd.DataFrame:
    """
    Parses E-Prime 3 .txt export (typically UTF-16LE) to extract StimVal
    and comprehension responses (Slide[Lang].RESP: 1=Yes, 2=Partial, 3=No).
    """
    for enc in ("utf-16", "utf-8", "latin1"):
        try:
            text = txt_path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue

    records = []
    current_trial = {}
    resp_keys = {
        "SlideSpanish.RESP", "SlideGermany.RESP", "SlideEnglish.RESP",
        "SlideItalian.RESP", "SlideKorean.RESP"
    }

    for line in text.splitlines():
        line = line.strip()
        if line == "*** LogFrame Start ***":
            current_trial = {}
        elif line == "*** LogFrame End ***":
            if "StimVal" in current_trial:
                records.append(current_trial)
        elif ":" in line:
            key, val = [part.strip() for part in line.split(":", 1)]
            if key == "StimVal":
                current_trial["StimVal"] = int(val)
            elif key in resp_keys and val.isdigit():
                current_trial["Comprehension_RESP"] = int(val)

    return pd.DataFrame(records)


# ==============================================================================
# 3. MAIN PREPROCESSING PIPELINE
# ==============================================================================
def preprocess_subject(
    vhdr_path: Path,
    txt_path: Path,
    subject_id: str,
    target_sfreq: float = 250.0,
    l_freq: float = 0.5,
    h_freq: float = 45.0,
    zscore_windows: bool = True,
) -> dict:
    """
    Preprocesses a single subject's BrainVision recording according to the
    2500 Hz actiCAP snap protocol and returns 400 ms & 1 s window datasets.
    """
    # --- A. Load Raw BrainVision Data (2500 Hz) ---
    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose=False)

    # --- B. Configure Channel Types (VEOG/HEOG as eog, Audio as misc) & Montage ---
    ch_type_map = {}
    if "VEOG" in raw.ch_names:
        ch_type_map["VEOG"] = "eog"
    if "HEOG" in raw.ch_names:
        ch_type_map["HEOG"] = "eog"
    if "Audio" in raw.ch_names:
        ch_type_map["Audio"] = "misc"
    raw.set_channel_types(ch_type_map, on_unit_change="ignore")

    montage = mne.channels.make_standard_montage("easycap-M1")
    raw.set_montage(montage, on_missing="ignore", verbose=False)

    # --- C. Filter at Native 2500 Hz (Anti-Aliasing + 50 Hz Line Notch) ---
    # Only filter EEG and EOG channels (leave 'Audio' untouched)
    raw.notch_filter(freqs=[50.0, 100.0], picks=["eeg", "eog"], verbose=False)
    raw.filter(l_freq=l_freq, h_freq=h_freq, picks=["eeg", "eog"], verbose=False)

    # --- D. EOG Artifact Removal via ICA (Using VEOG & HEOG) ---
    raw_ica = raw.copy().filter(l_freq=1.0, h_freq=None, picks="eeg", verbose=False)
    ica = mne.preprocessing.ICA(n_components=20, method="picard", random_state=42, verbose=False)
    ica.fit(raw_ica, picks="eeg", verbose=False)

    eog_indices, _ = ica.find_bads_eog(raw, ch_name=["VEOG", "HEOG"], verbose=False)
    ica.exclude = eog_indices
    ica.apply(raw, verbose=False)

    # --- E. Drop VEOG, HEOG & Audio -> Enforce Exact 61 Scalp EEG Channels ---
    non_eeg = [ch for ch in ["VEOG", "HEOG", "Audio"] if ch in raw.ch_names]
    raw.drop_channels(non_eeg)
    assert len(raw.ch_names) == 61, f"Expected 61 EEG channels, got {len(raw.ch_names)}"

    # Common Average Reference across the 61 scalp channels
    raw.set_eeg_reference("average", projection=False, verbose=False)

    # --- F. Integer Decimation (2500 Hz -> 250 Hz, factor of 10) ---
    raw.resample(sfreq=target_sfreq, npad="auto", verbose=False)

    # --- G. Extract Stimulus Events & Merge E-Prime Comprehension Labels ---
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    eprime_df = parse_eprime_txt(txt_path)
    resp_lookup = dict(zip(eprime_df["StimVal"], eprime_df["Comprehension_RESP"]))

    code_to_stimval = {}
    for desc, code in event_id.items():
        # Strictly require BrainVision 'Stimulus/' prefix so 'Response/R 1..3' is ignored
        if not desc.startswith("Stimulus/"):
            continue
        digits = "".join(filter(str.isdigit, desc))
        if digits:
            val = int(digits)
            if 1 <= val <= 150:
                code_to_stimval[code] = val

    stim_events = [e for e in events if e[2] in code_to_stimval]
    print(f"  Matched {len(stim_events)} stimulus trials (expected 150)")

    # --- H. Variable-Duration Trial Slicing -> 400 ms & 1 s Sliding Windows ---
    window_configs = {
        "400ms": {"win_sec": 0.4, "step_sec": 0.2},   # 50% overlap (100 samples @ 250 Hz)
        "1000ms": {"win_sec": 1.0, "step_sec": 0.5},  # 50% overlap (250 samples @ 250 Hz)
    }

    outputs = {}
    sfreq = raw.info["sfreq"]
    eeg_data = raw.get_data()  # Shape: (61, total_samples)
    ch_names = np.array(raw.ch_names)

    for scale_name, cfg in window_configs.items():
        win_samples = int(round(cfg["win_sec"] * sfreq))
        step_samples = int(round(cfg["step_sec"] * sfreq))

        X_windows = []
        y_lang = []
        y_comp = []
        stim_ids = []

        for sample_onset, _, event_code in stim_events:
            stim_val = code_to_stimval[event_code]
            duration_sec = DURATION_MAP[stim_val]
            _, lang_id = get_language_info(stim_val)
            comp_label = resp_lookup.get(stim_val, -1)

            trial_end = sample_onset + int(round(duration_sec * sfreq))
            if trial_end > eeg_data.shape[1]:
                continue

            for start in range(sample_onset, trial_end - win_samples + 1, step_samples):
                segment = eeg_data[:, start : start + win_samples]

                # Remove mean AND linear trend per window
                segment_detrended = mne.filter.detrend(segment, order=1, axis=-1)

                if zscore_windows:
                    std = np.std(segment_detrended, axis=-1, keepdims=True)
                    segment_detrended = segment_detrended / np.where(std == 0, 1.0, std)

                X_windows.append(segment_detrended)
                y_lang.append(lang_id)
                y_comp.append(comp_label)
                stim_ids.append(stim_val)

        n_win = len(X_windows)
        outputs[scale_name] = {
            "X": np.array(X_windows, dtype=np.float32),               # (N_windows, 61, win_samples)
            "y_language": np.array(y_lang, dtype=np.int64),           # 0=ES, 1=IT, 2=DE, 3=KO, 4=EN
            "y_comprehension": np.array(y_comp, dtype=np.int64),      # 1, 2, or 3
            "stim_val": np.array(stim_ids, dtype=np.int64),           # Sentence ID (1-150)
            "subject_id": np.full(n_win, subject_id, dtype="<U8"),    # Subject tag per window
            "ch_names": ch_names,                                     # Saved 61 channel order
            "sfreq": np.array(sfreq, dtype=np.float32),
        }

    return outputs


# ==============================================================================
# 4. SAVE & RUN PIPELINE INTO data/preprocessed/
# ==============================================================================
def save_preprocessed_subject(
    data: dict, subject_id: str, preprocessed_dir: Path
) -> None:
    """Saves per-subject 400ms and 1000ms .npz files into data/preprocessed/."""
    preprocessed_dir.mkdir(parents=True, exist_ok=True)

    for scale_name, payload in data.items():
        out_file = preprocessed_dir / f"S_{subject_id}_{scale_name}.npz"
        np.savez_compressed(out_file, **payload)
        print(f"  Saved -> {out_file} | X: {payload['X'].shape}")


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    raw_dir = PROJECT_ROOT / "data" / "raw"
    preprocessed_dir = PROJECT_ROOT / "data" / "preprocessed"
    subjects = ["0009", "0010", "0013", "0014", "0015", "0017"]

    for subj in subjects:
        vhdr = raw_dir / f"S_{subj}_E_0002_0001.vhdr"
        txt = raw_dir / f"S_{subj}_E_0002_0001.txt"

        if vhdr.exists() and txt.exists():
            print(f"Processing Subject {subj}...")
            data = preprocess_subject(
                vhdr_path=vhdr,
                txt_path=txt,
                subject_id=subj,
                target_sfreq=250.0,
            )
            save_preprocessed_subject(data, subj, preprocessed_dir)
        else:
            print(f"Skipping Subject {subj}: files not found in {raw_dir}")