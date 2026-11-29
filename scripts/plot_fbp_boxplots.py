from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import simpson
from scipy.signal import welch

# ==============================================================================
# 1. CONFIGURATION & FREQUENCY BAND DEFINITIONS
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROCESSED_DIR = PROJECT_ROOT / "data" / "preprocessed"
FIGURES_DIR = PROJECT_ROOT / "figures" / "fbp_boxplots"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SUBJECTS = ["0009", "0010", "0013", "0014", "0015", "0017"]

LANGUAGES = {
    0: ("Spanish", "#1f77b4"),
    1: ("Italian", "#ff7f0e"),
    2: ("German",  "#2ca02c"),
    3: ("Korean",  "#d62728"),
    4: ("English", "#9467bd"),
}

EEG_BANDS = [
    ("Delta (0.5–4 Hz)",  0.5,  4.0),
    ("Theta (4–8 Hz)",    4.0,  8.0),
    ("Alpha (8–13 Hz)",   8.0, 13.0),
    ("Beta (13–30 Hz)",  13.0, 30.0),
    ("Gamma (30–45 Hz)", 30.0, 45.0),
]


# ==============================================================================
# 2. COMPUTE RELATIVE FREQUENCY BAND POWER (FBP)
# ==============================================================================
def compute_relative_fbp(X: np.ndarray, sfreq: float) -> dict[str, np.ndarray]:
    """
    Computes relative Frequency Band Power (band power / total 0.5-45 Hz power)
    averaged across the 61 scalp channels for each window.
    Returns a dict mapping band_name -> array of shape (N_windows,).
    """
    nperseg = X.shape[-1]
    freqs, psd = welch(X, fs=sfreq, nperseg=nperseg, axis=-1)

    # Total power across the 0.5 - 45 Hz passband
    total_mask = (freqs >= 0.5) & (freqs <= 45.0)
    total_power = simpson(psd[:, :, total_mask], x=freqs[total_mask], axis=-1)
    total_power = np.where(total_power == 0, 1e-12, total_power)

    band_powers = {}
    for band_name, f_low, f_high in EEG_BANDS:
        band_mask = (freqs >= f_low) & (freqs <= f_high)
        abs_power = simpson(psd[:, :, band_mask], x=freqs[band_mask], axis=-1)
        # Relative band power averaged across all 61 channels per window
        rel_power = (abs_power / total_power).mean(axis=1)
        band_powers[band_name] = rel_power

    return band_powers


# ==============================================================================
# 3. PLOT FBP BOXPLOTS FOR EACH SUBJECT
# ==============================================================================
def plot_subject_fbp_boxplots(subject_id: str, scale: str = "1000ms") -> None:
    npz_path = PREPROCESSED_DIR / f"S_{subject_id}_{scale}.npz"
    if not npz_path.exists():
        print(f"Skipping {subject_id}: {npz_path} not found.")
        return

    data = np.load(npz_path)
    X = data["X"]                  # (N_windows, 61, win_samples)
    y_lang = data["y_language"]    # (N_windows,)
    sfreq = float(data["sfreq"])

    fbp_dict = compute_relative_fbp(X, sfreq)

    fig, axes = plt.subplots(1, 5, figsize=(20, 5.2), dpi=150)
    fig.suptitle(
        f"Subject {subject_id} — Relative Frequency Band Power (FBP) by Language ({scale} windows)",
        fontsize=14,
        fontweight="bold",
    )

    lang_ids = list(LANGUAGES.keys())
    lang_names = [LANGUAGES[i][0] for i in lang_ids]
    lang_colors = [LANGUAGES[i][1] for i in lang_ids]

    for ax, (band_name, _, _) in zip(axes, EEG_BANDS):
        band_vals = fbp_dict[band_name]
        grouped_data = [band_vals[y_lang == lid] for lid in lang_ids]

        bp = ax.boxplot(
            grouped_data,
            tick_labels=lang_names,
            patch_artist=True,
            showfliers=False,  # Hide extreme outliers so interquartile boxes stay readable
            medianprops=dict(color="black", linewidth=1.6),
            boxprops=dict(linewidth=1.1),
            whiskerprops=dict(linewidth=1.1),
            capprops=dict(linewidth=1.1),
        )

        for patch, color in zip(bp["boxes"], lang_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        ax.set_title(band_name, fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

        if ax is axes[0]:
            ax.set_ylabel("Relative Band Power (Ratio)")

    plt.tight_layout()
    out_path = FIGURES_DIR / f"S_{subject_id}_fbp_boxplots_{scale}.png"
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved FBP boxplot -> {out_path}")


if __name__ == "__main__":
    for subj in SUBJECTS:
        plot_subject_fbp_boxplots(subj, scale="1000ms")