from collections import Counter
from pathlib import Path
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import mne
import numpy as np

# ==============================================================================
# 1. CONFIGURATION & STIMULUS METADATA
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FIGURES_DIR = PROJECT_ROOT / "figures" / "eeg_events"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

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

LANG_COLORS = {
    "Spanish": "#1f77b4",
    "Italian": "#ff7f0e",
    "German":  "#2ca02c",
    "Korean":  "#d62728",
    "English": "#9467bd",
}


def stimval_to_lang(stim_val: int) -> str:
    if 1 <= stim_val <= 30:
        return "Spanish"
    elif 31 <= stim_val <= 60:
        return "Italian"
    elif 61 <= stim_val <= 90:
        return "German"
    elif 91 <= stim_val <= 120:
        return "Korean"
    elif 121 <= stim_val <= 150:
        return "English"
    return "Other"


# ==============================================================================
# 2. E-PRIME SEQUENCE PARSER & 7-BIT MODULO-128 CONTIGUOUS ALIGNER
# ==============================================================================
def parse_eprime_sequence(txt_path: Path) -> list[dict]:
    """Extracts the ordered sequence of experimental trials from E-Prime 3 .txt."""
    text = ""
    for enc in ("utf-16", "utf-8", "latin1"):
        try:
            text = txt_path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue

    trials = []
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
            proc = current_trial.get("Procedure", "")
            if "StimVal" in current_trial and "Practice" not in proc:
                trials.append(current_trial)
        elif ":" in line:
            key, val = [part.strip() for part in line.split(":", 1)]
            if key == "StimVal" and val.isdigit():
                current_trial["StimVal"] = int(val)
            elif key == "Procedure":
                current_trial["Procedure"] = val
            elif key in resp_keys and val.isdigit():
                current_trial["Comprehension_RESP"] = int(val)

    if len(trials) > 150:
        trials = trials[-150:]
    return trials


def align_vmrk_with_eprime(
    raw: mne.io.Raw, txt_path: Path
) -> list[tuple[int, int, int]]:
    """
    Decodes 7-bit wrapped BrainVision triggers (StimVal % 128) against the
    ground-truth E-Prime .txt sequence using contiguous-offset matching.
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

    if n_mrk <= n_epr:
        for offset in range(n_epr - n_mrk + 1):
            if all(
                raw_stim_markers[i][1] == (eprime_trials[offset + i]["StimVal"] % 128)
                for i in range(n_mrk)
            ):
                matched = []
                for i in range(n_mrk):
                    sample = raw_stim_markers[i][0]
                    tr = eprime_trials[offset + i]
                    matched.append((sample, tr["StimVal"], tr.get("Comprehension_RESP", -1)))
                return matched

    SKIP_PENALTY = 5
    dp = np.full((n_mrk + 1, n_epr + 1), -10**9, dtype=int)
    dp[n_mrk, :] = 0
    for i in range(n_mrk - 1, -1, -1):
        m_val = raw_stim_markers[i][1]
        for j in range(n_epr - 1, -1, -1):
            t_mod = eprime_trials[j]["StimVal"] % 128
            match_score = (10 + dp[i + 1, j + 1]) if m_val == t_mod else -10**9
            skip_mrk = dp[i + 1, j] - SKIP_PENALTY
            skip_epr = dp[i, j + 1] - (0 if i == 0 else SKIP_PENALTY)
            dp[i, j] = max(match_score, skip_mrk, skip_epr)

    matched = []
    i, j = 0, 0
    while i < n_mrk and j < n_epr:
        sample, m_val = raw_stim_markers[i]
        tr = eprime_trials[j]
        t_mod = tr["StimVal"] % 128
        if m_val == t_mod and dp[i, j] == 10 + dp[i + 1, j + 1]:
            matched.append((sample, tr["StimVal"], tr.get("Comprehension_RESP", -1)))
            i += 1
            j += 1
        elif dp[i + 1, j] - SKIP_PENALTY >= dp[i, j + 1] - (0 if i == 0 else SKIP_PENALTY):
            i += 1
        else:
            j += 1

    return matched


def load_subject_recording(subject_id: str) -> tuple[mne.io.Raw, list[dict]]:
    vhdr_path = RAW_DIR / f"S_{subject_id}_E_0002_0001.vhdr"
    txt_path = RAW_DIR / f"S_{subject_id}_E_0002_0001.txt"

    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose=False)

    ch_types = {}
    if "VEOG" in raw.ch_names:
        ch_types["VEOG"] = "eog"
    if "HEOG" in raw.ch_names:
        ch_types["HEOG"] = "eog"
    if "Audio" in raw.ch_names:
        ch_types["Audio"] = "misc"
    raw.set_channel_types(ch_types, on_unit_change="ignore")

    raw.notch_filter(freqs=[50.0], picks=["eeg", "eog"], verbose=False)
    raw.filter(l_freq=0.5, h_freq=45.0, picks=["eeg", "eog"], verbose=False)
    raw.resample(250.0, npad="auto", verbose=False)

    matched_events = align_vmrk_with_eprime(raw, txt_path)
    sfreq = raw.info["sfreq"]
    trial_records = []

    for idx, (sample, stim_val, comp_resp) in enumerate(matched_events):
        onset_sec = sample / sfreq
        nominal_dur = float(DURATION_MAP[stim_val])

        if idx + 1 < len(matched_events):
            max_dur = (matched_events[idx + 1][0] / sfreq) - onset_sec - 0.1
            dur = min(nominal_dur, max(0.5, max_dur))
        else:
            dur = nominal_dur

        trial_records.append(
            {
                "trial_num": idx + 1,
                "onset": onset_sec,
                "duration": dur,
                "lang": stimval_to_lang(stim_val),
                "stim_val": stim_val,
                "resp": comp_resp,
            }
        )

    lang_counts = Counter(t["lang"] for t in trial_records)
    print(f"Subject {subject_id}: aligned {len(trial_records)} trials | {dict(lang_counts)}")
    return raw, trial_records


# ==============================================================================
# 3. METHOD A: PAGINATED MULTI-PAGE PDF COVERING ALL TRIALS
# ==============================================================================
def save_all_trials_paginated_pdf(
    raw: mne.io.Raw,
    trial_records: list[dict],
    subject_id: str,
    window_sec: float = 45.0,
) -> None:
    if not trial_records:
        print(f"Skipping PDF for Subject {subject_id}: no trials found.")
        return

    channels_to_plot = [
        ch for ch in ["Fp1", "Fz", "F7", "FC5", "T7", "Cz", "T8", "FC6", "Pz", "O1", "VEOG", "Audio"]
        if ch in raw.ch_names
    ]

    first_onset = max(0.0, trial_records[0]["onset"] - 2.0)
    last_end = min(raw.times[-1], trial_records[-1]["onset"] + trial_records[-1]["duration"] + 2.0)
    sfreq = raw.info["sfreq"]

    page_starts = np.arange(first_onset, last_end, window_sec)
    pdf_path = FIGURES_DIR / f"S_{subject_id}_all_trials_strips.pdf"

    with PdfPages(pdf_path) as pdf:
        for page_idx, start_sec in enumerate(page_starts, start=1):
            end_sec = min(last_end, start_sec + window_sec)

            page_trials = [
                tr for tr in trial_records
                if (tr["onset"] + tr["duration"]) >= start_sec and tr["onset"] <= end_sec
            ]
            if not page_trials:
                continue

            data, times = raw.get_data(
                picks=channels_to_plot,
                start=int(start_sec * sfreq),
                stop=int(end_sec * sfreq),
                return_times=True,
            )

            fig, axes = plt.subplots(
                len(channels_to_plot), 1,
                figsize=(16, 10),
                sharex=True,
                dpi=120,
            )
            fig.suptitle(
                f"Subject {subject_id} — Page {page_idx}/{len(page_starts)} "
                f"({start_sec:.1f}s – {end_sec:.1f}s | Trials #{page_trials[0]['trial_num']}–#{page_trials[-1]['trial_num']})",
                fontsize=12,
                fontweight="bold",
            )

            for idx, (ax, ch_name) in enumerate(zip(axes, channels_to_plot)):
                trace = data[idx]
                if ch_name == "Audio":
                    ax.plot(times, trace, color="#333333", linewidth=0.6)
                    ax.set_ylabel("Audio", fontsize=8, rotation=0, labelpad=25, va="center")
                elif ch_name == "VEOG":
                    ax.plot(times, trace * 1e6, color="#8c564b", linewidth=0.7)
                    ax.set_ylabel("VEOG\n(µV)", fontsize=8, rotation=0, labelpad=25, va="center")
                else:
                    ax.plot(times, trace * 1e6, color="#1b263b", linewidth=0.7)
                    ax.set_ylabel(f"{ch_name}\n(µV)", fontsize=8, rotation=0, labelpad=25, va="center")

                for tr in page_trials:
                    ev_start = tr["onset"]
                    ev_end = tr["onset"] + tr["duration"]
                    color = LANG_COLORS[tr["lang"]]

                    ax.axvspan(ev_start, ev_end, color=color, alpha=0.18, zorder=0)
                    ax.axvline(ev_start, color=color, linestyle="--", linewidth=0.9, alpha=0.8)

                    if idx == 0:
                        ax.text(
                            ev_start + 0.1,
                            0.90,
                            f"#{tr['trial_num']} {tr['lang'][:2].upper()} [ID:{tr['stim_val']}] ({int(round(tr['duration']))}s)",
                            transform=ax.get_xaxis_transform(),
                            fontsize=7.0,
                            fontweight="bold",
                            color=color,
                            va="top",
                        )

                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.tick_params(axis="y", labelsize=7)

            axes[-1].set_xlabel("Time (seconds)", fontsize=10)
            axes[-1].set_xlim(start_sec, end_sec)
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    print(f"Saved multi-page all-trials PDF -> {pdf_path}")


# ==============================================================================
# 4. METHOD B: SINGLE-IMAGE ALL-TRIALS ERP / ENVELOPE MATRIX
# ==============================================================================
def save_all_trials_matrix_png(
    raw: mne.io.Raw,
    trial_records: list[dict],
    subject_id: str,
    channel: str = "Cz",
) -> None:
    if not trial_records:
        print(f"Skipping matrix PNG for Subject {subject_id}: no trials found.")
        return

    sfreq = raw.info["sfreq"]
    tmin, tmax = -0.5, 8.0
    n_samples = int((tmax - tmin) * sfreq)

    lang_order = ["Spanish", "Italian", "German", "Korean", "English"]
    sorted_trials = sorted(trial_records, key=lambda t: (lang_order.index(t["lang"]), t["stim_val"]))

    ch_idx = raw.ch_names.index(channel)
    full_data = raw.get_data(picks=[ch_idx])[0] * 1e6

    matrix = np.zeros((len(sorted_trials), n_samples))
    for row_idx, tr in enumerate(sorted_trials):
        start_samp = int((tr["onset"] + tmin) * sfreq)
        end_samp = start_samp + n_samples
        if 0 <= start_samp and end_samp <= len(full_data):
            epoch = full_data[start_samp:end_samp]
            baseline = epoch[: int(0.5 * sfreq)].mean()
            matrix[row_idx] = epoch - baseline

    fig, ax = plt.subplots(figsize=(12, 9), dpi=150)
    vmax = np.percentile(np.abs(matrix), 95)
    im = ax.imshow(
        matrix,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        extent=[tmin, tmax, len(sorted_trials), 0],
    )

    ax.axvline(0.0, color="black", linestyle="-", linewidth=1.3, label="Sentence Onset")
    offsets = [tr["duration"] for tr in sorted_trials]
    y_rows = np.arange(len(sorted_trials)) + 0.5
    ax.plot(offsets, y_rows, color="black", linestyle="--", linewidth=1.0, label="Sentence End (3–8s)")

    prev_lang = None
    for row_idx, tr in enumerate(sorted_trials):
        if tr["lang"] != prev_lang:
            if row_idx > 0:
                ax.axhline(row_idx, color="black", linewidth=1.2)
            count = sum(1 for t in sorted_trials if t["lang"] == tr["lang"])
            ax.text(
                tmax + 0.15,
                row_idx + count / 2.0,
                f"{tr['lang']} ({count})",
                va="center",
                ha="left",
                fontsize=10,
                fontweight="bold",
                color=LANG_COLORS[tr["lang"]],
            )
            prev_lang = tr["lang"]

    cbar = plt.colorbar(im, ax=ax, pad=0.14, shrink=0.8)
    cbar.set_label("Amplitude (µV)", fontsize=10)

    ax.set_title(
        f"Subject {subject_id} — All {len(sorted_trials)} Trials Stacked (Channel {channel})",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Time Relative to Sentence Onset (seconds)", fontsize=10)
    ax.set_ylabel("Trial Index (Grouped by Language)", fontsize=10)
    ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    png_path = FIGURES_DIR / f"S_{subject_id}_all_trials_matrix_{channel}.png"
    plt.savefig(png_path)
    plt.close(fig)
    print(f"Saved all-trials matrix PNG -> {png_path}")


if __name__ == "__main__":
    for subj in ["0009", "0010", "0013", "0014", "0015", "0017"]:
        if (RAW_DIR / f"S_{subj}_E_0002_0001.vhdr").exists():
            raw_subj, trials = load_subject_recording(subj)
            save_all_trials_paginated_pdf(raw_subj, trials, subj, window_sec=45.0)
            #save_all_trials_matrix_png(raw_subj, trials, subj, channel="Cz")