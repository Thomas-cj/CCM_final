from pathlib import Path
import mne
import numpy as np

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
# 2. E-PRIME SEQUENCE PARSER & 7-BIT MODULO-128 ALIGNER
# ==============================================================================
def parse_eprime_sequence(txt_path: Path) -> list[dict]:
    """
    Extracts the ordered sequence of experimental trials from E-Prime 3 .txt
    using a frame stack so nested LogFrame levels (e.g., StimVal in a child
    stimulus frame and Slide[Lang].RESP in the parent trial frame) stay linked,
    while ignoring any practice blocks.
    """
    text = ""
    for enc in ("utf-16", "utf-8", "latin1"):
        try:
            text = txt_path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue

    trials: list[dict] = []
    frame_stack: list[dict] = []
    resp_keys = {
        "SlideSpanish.RESP",
        "SlideGermany.RESP",
        "SlideEnglish.RESP",
        "SlideItalian.RESP",
        "SlideKorean.RESP",
    }

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line == "*** LogFrame Start ***":
            frame_stack.append({"_trial_start_idx": len(trials)})
        elif line == "*** LogFrame End ***":
            if not frame_stack:
                continue
            frame = frame_stack.pop()
            start_idx = frame.pop("_trial_start_idx")

            # Check Procedure on current frame and any enclosing ancestor frames
            procs = [frame.get("Procedure", "")] + [
                anc.get("Procedure", "") for anc in frame_stack
            ]
            is_practice = any("Practice" in p for p in procs)

            if is_practice:
                # Remove any child trials recorded before the parent Practice tag was read
                del trials[start_idx:]
            elif "StimVal" in frame:
                trials.append(frame)
            elif "Comprehension_RESP" in frame and len(trials) > start_idx:
                # Attach parent-level response to the child stimulus trial recorded inside it
                if "Comprehension_RESP" not in trials[-1]:
                    trials[-1]["Comprehension_RESP"] = frame["Comprehension_RESP"]
        elif ":" in line and frame_stack:
            key, val = [part.strip() for part in line.split(":", 1)]
            if key == "StimVal" and val.isdigit():
                frame_stack[-1]["StimVal"] = int(val)
            elif key == "Procedure":
                frame_stack[-1]["Procedure"] = val
            elif key in resp_keys and val.isdigit():
                frame_stack[-1]["Comprehension_RESP"] = int(val)

    # Ensure only the 150 main experiment trials are kept if practice frames lacked tags
    if len(trials) > 150:
        trials = trials[-150:]
    return trials


def align_vmrk_with_eprime(
    raw: mne.io.Raw, txt_path: Path
) -> list[tuple[int, int, int]]:
    """
    Aligns BrainVision 'Stimulus/' triggers (including S 0 for StimVal=128 and
    wrapped 1..22 for StimVal=129..150) with the true StimVal sequence in E-Prime
    via Longest Common Subsequence (LCS) dynamic programming.
    """
    eprime_trials = parse_eprime_sequence(txt_path)
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    inv_id = {v: k for k, v in event_id.items()}

    raw_stim_markers = []
    for sample, _, code in events:
        desc = inv_id[code]
        if desc.startswith("Stimulus/"):
            digits = "".join(filter(str.isdigit, desc))
            if digits:
                raw_stim_markers.append((int(sample), int(digits)))

    n_mrk = len(raw_stim_markers)
    n_epr = len(eprime_trials)

    # DP table matching 7-bit hardware triggers (m_val == t_val % 128)
    dp = np.zeros((n_mrk + 1, n_epr + 1), dtype=int)
    for i in range(n_mrk - 1, -1, -1):
        m_val = raw_stim_markers[i][1]
        for j in range(n_epr - 1, -1, -1):
            t_val = eprime_trials[j]["StimVal"]
            if m_val == t_val or m_val == (t_val % 128):
                dp[i, j] = 1 + dp[i + 1, j + 1]
            else:
                dp[i, j] = max(dp[i + 1, j], dp[i, j + 1])

    matched_events = []
    i, j = 0, 0
    while i < n_mrk and j < n_epr:
        sample, m_val = raw_stim_markers[i]
        t_val = eprime_trials[j]["StimVal"]
        if m_val == t_val or m_val == (t_val % 128):
            comp_resp = eprime_trials[j].get("Comprehension_RESP", -1)
            matched_events.append((sample, t_val, comp_resp))
            i += 1
            j += 1
        elif dp[i + 1, j] >= dp[i, j + 1]:
            i += 1
        else:
            j += 1

    return matched_events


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
    zscore_continuous: bool = True,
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
    raw.notch_filter(freqs=[50.0, 100.0], picks=["eeg", "eog"], verbose=False)
    raw.filter(l_freq=l_freq, h_freq=h_freq, picks=["eeg", "eog"], verbose=False)

    # --- D. EOG Artifact Removal via ICA (Retaining 99% Scalp Variance) ---
    raw_ica = raw.copy().filter(l_freq=1.0, h_freq=None, picks="eeg", verbose=False)
    ica = mne.preprocessing.ICA(
        n_components=0.99, method="picard", random_state=42, verbose=False
    )
    ica.fit(raw_ica, picks="eeg", verbose=False)

    eog_indices, _ = ica.find_bads_eog(raw, ch_name=["VEOG", "HEOG"], verbose=False)
    ica.exclude = eog_indices
    ica.apply(raw, verbose=False)
    print(f"  ICA components: {ica.n_components_} | Excluded EOG: {eog_indices}")

    # --- E. Drop VEOG, HEOG & Audio -> Enforce Exact 61 Scalp EEG Channels ---
    non_eeg = [ch for ch in ["VEOG", "HEOG", "Audio"] if ch in raw.ch_names]
    raw.drop_channels(non_eeg)
    assert len(raw.ch_names) == 61, f"Expected 61 EEG channels, got {len(raw.ch_names)}"

    # Common Average Reference across the 61 scalp channels
    raw.set_eeg_reference("average", projection=False, verbose=False)

    # --- F. Integer Decimation (2500 Hz -> 250 Hz, factor of 10) ---
    raw.resample(sfreq=target_sfreq, npad="auto", verbose=False)

    # --- G. Align Stimulus Events with E-Prime Log (Fixing 7-bit Wrap-Around) ---
    matched_events = align_vmrk_with_eprime(raw, txt_path)
    comp_counts = {}
    for _, _, c in matched_events:
        comp_counts[c] = comp_counts.get(c, 0) + 1
    print(f"  Aligned {len(matched_events)} stimulus trials | Comprehension counts: {comp_counts}")

    # --- H. Continuous Per-Channel Normalization & Variable-Duration Slicing ---
    sfreq = raw.info["sfreq"]
    eeg_data = raw.get_data()  # Shape: (61, total_samples)
    ch_names = np.array(raw.ch_names)

    # Normalize once per channel across the continuous recording so relative
    # spatial energy differences across the 61 electrodes are preserved per window
    if zscore_continuous:
        ch_mean = np.mean(eeg_data, axis=-1, keepdims=True)
        ch_std = np.std(eeg_data, axis=-1, keepdims=True)
        eeg_data = (eeg_data - ch_mean) / np.where(ch_std == 0, 1.0, ch_std)

    window_configs = {
        "400ms": {"win_sec": 0.4, "step_sec": 0.2},   # 50% overlap (100 samples @ 250 Hz)
        "1000ms": {"win_sec": 1.0, "step_sec": 0.5},  # 50% overlap (250 samples @ 250 Hz)
    }

    outputs = {}
    for scale_name, cfg in window_configs.items():
        win_samples = int(round(cfg["win_sec"] * sfreq))
        step_samples = int(round(cfg["step_sec"] * sfreq))

        X_windows = []
        y_lang = []
        y_comp = []
        stim_ids = []

        for idx, (sample_onset, stim_val, comp_label) in enumerate(matched_events):
            duration_sec = DURATION_MAP[stim_val]
            _, lang_id = get_language_info(stim_val)

            nominal_end = sample_onset + int(round(duration_sec * sfreq))
            if idx + 1 < len(matched_events):
                next_onset = matched_events[idx + 1][0]
                trial_end = min(nominal_end, next_onset, eeg_data.shape[1])
            else:
                trial_end = min(nominal_end, eeg_data.shape[1])

            for start in range(sample_onset, trial_end - win_samples + 1, step_samples):
                segment = eeg_data[:, start : start + win_samples]

                # Remove mean AND linear trend per window (Ariza et al. Section 2.1)
                segment_detrended = mne.filter.detrend(segment, order=1, axis=-1)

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