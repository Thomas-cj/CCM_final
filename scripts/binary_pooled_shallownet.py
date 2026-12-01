from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROCESSED_DIR = PROJECT_ROOT / "data" / "preprocessed"
RESULTS_DIR = PROJECT_ROOT / "results" / "shallow_fbcsp_binary_pooled"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SUBJECTS = ["0009", "0010", "0013", "0014", "0015", "0017"]
CLASS_NAMES = ["Not Understood", "Understood"]


# ==============================================================================
# 2. SHALLOWFBCSPNET ARCHITECTURE (Schirrmeister et al., 2017)
# ==============================================================================
class ShallowFBCSPNet(nn.Module):
    """
    PyTorch implementation of ShallowFBCSPNet tailored for 61-channel EEG
    at 250 Hz (supports both 1000ms [250 samples] and 400ms [100 samples]).

    Pipeline:
      Temporal Conv -> Spatial Conv (across 61 ch) -> BatchNorm -> Square ->
      Mean Pool -> Log -> Dropout -> Linear/Conv Classifier
    """

    def __init__(
        self,
        n_chans: int = 61,
        n_classes: int = 2,
        n_times: int = 250,
        n_filters_time: int = 40,
        n_filters_spat: int = 40,
        filter_time_length: int = 25,
        pool_time_length: int = 75,
        pool_time_stride: int = 15,
        drop_prob: float = 0.5,
    ):
        super().__init__()

        # 1. Temporal convolution (learns band-pass frequency filters)
        self.conv_time = nn.Conv2d(
            in_channels=1,
            out_channels=n_filters_time,
            kernel_size=(1, filter_time_length),
            stride=(1, 1),
            bias=True,
        )

        # 2. Spatial convolution across all 61 scalp channels (learns CSP-like filters)
        self.conv_spat = nn.Conv2d(
            in_channels=n_filters_time,
            out_channels=n_filters_spat,
            kernel_size=(n_chans, 1),
            stride=(1, 1),
            bias=False,
        )

        self.bnorm = nn.BatchNorm2d(n_filters_spat, momentum=0.1, eps=1e-5)
        self.pool = nn.AvgPool2d(
            kernel_size=(1, pool_time_length),
            stride=(1, pool_time_stride),
        )
        self.dropout = nn.Dropout(p=drop_prob)

        # Dynamically compute flattened feature dimension for any n_times (100 or 250)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_chans, n_times)
            out = self.pool(self.bnorm(self.conv_spat(self.conv_time(dummy))))
            final_time_len = out.shape[-1]

        # 3. Classification convolution across remaining time steps
        self.conv_classifier = nn.Conv2d(
            in_channels=n_filters_spat,
            out_channels=n_classes,
            kernel_size=(1, final_time_len),
            bias=True,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.conv_time.weight, gain=1.0)
        nn.init.constant_(self.conv_time.bias, 0.0)
        nn.init.xavier_uniform_(self.conv_spat.weight, gain=1.0)
        nn.init.xavier_uniform_(self.conv_classifier.weight, gain=1.0)
        nn.init.constant_(self.conv_classifier.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x: (batch, n_chans, n_times) -> add singleton channel dim: (batch, 1, C, T)
        x = x.unsqueeze(1)
        x = self.conv_time(x)
        x = self.conv_spat(x)
        x = self.bnorm(x)

        # Log-power envelope extraction: Square -> Mean Pool -> Log
        x = torch.square(x)
        x = self.pool(x)
        x = torch.log(torch.clamp(x, min=1e-6))

        x = self.dropout(x)
        x = self.conv_classifier(x)
        return x.squeeze(-1).squeeze(-1)  # (batch, n_classes)


def build_model_for_scale(scale: str, n_chans: int = 61, n_classes: int = 2) -> ShallowFBCSPNet:
    """Selects temporal kernel/pooling sizes suited to 1000ms (250) vs 400ms (100) at 250 Hz."""
    if scale == "1000ms":
        return ShallowFBCSPNet(
            n_chans=n_chans,
            n_classes=n_classes,
            n_times=250,
            filter_time_length=25,  # 100 ms temporal filter
            pool_time_length=75,    # 300 ms pooling window
            pool_time_stride=15,    # 60 ms stride
        )
    elif scale == "400ms":
        return ShallowFBCSPNet(
            n_chans=n_chans,
            n_classes=n_classes,
            n_times=100,
            filter_time_length=15,  # 60 ms temporal filter
            pool_time_length=35,    # 140 ms pooling window
            pool_time_stride=7,     # 28 ms stride
        )
    raise ValueError(f"Unsupported scale: {scale}")


# ==============================================================================
# 3. DATA LOADING, TRAINING & CONFUSION MATRIX PLOTTING UTILITIES
# ==============================================================================
def load_pooled_dataset(scale: str = "400ms") -> dict[str, np.ndarray]:
    """
    Loads and concatenates all subjects into one combined binary dataset.
    Maps E-Prime comprehension responses per Ariza et al. (Section 4.2):
      - y_comprehension == 3 ("No")  -> 0 ("Not Understood")
      - y_comprehension == 1 ("Yes") -> 1 ("Understood")
      - Excludes partial comprehension (2) and missing responses (-1).
    """
    X_list, y_list, stim_list, subj_list = [], [], [], []
    for subj in SUBJECTS:
        path = PREPROCESSED_DIR / f"S_{subj}_{scale}.npz"
        if not path.exists():
            continue
        d = np.load(path)
        y_comp = d["y_comprehension"]
        valid_mask = np.isin(y_comp, [1, 3])

        y_bin = np.where(y_comp[valid_mask] == 1, 1, 0).astype(np.int64)
        X_list.append(d["X"][valid_mask])
        y_list.append(y_bin)
        stim_list.append(d["stim_val"][valid_mask])
        subj_list.append(d["subject_id"][valid_mask])

    return {
        "X": np.concatenate(X_list, axis=0),               # (N_total, 61, T)
        "y": np.concatenate(y_list, axis=0),               # (N_total,) in {0, 1}
        "stim_val": np.concatenate(stim_list, axis=0),     # (N_total,)
        "subject_id": np.concatenate(subj_list, axis=0),   # (N_total,)
    }


def draw_confusion_matrix(
    ax: plt.Axes,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
):
    """Renders a row-normalized percentage confusion matrix with raw sample counts."""
    labels = list(range(len(CLASS_NAMES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_pct = (cm.astype(np.float64) / row_sums) * 100.0

    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

    tick_marks = np.arange(len(CLASS_NAMES))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(CLASS_NAMES, fontsize=9)
    ax.set_ylabel("True Comprehension", fontsize=10)
    ax.set_xlabel("Predicted Comprehension", fontsize=10)

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            pct = cm_pct[i, j]
            count = cm[i, j]
            text_color = "white" if pct > 50.0 else "black"
            ax.text(
                j,
                i,
                f"{pct:.1f}%\n({count})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    return im


def train_and_eval_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    scale: str,
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 0.000625,
    weight_decay: float = 0.01,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_classes = len(CLASS_NAMES)
    # Inverse-frequency class weights balance unequal Understood vs. Not Understood counts
    class_counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    class_weights = class_counts.sum() / (float(n_classes) * np.maximum(class_counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, device=device))

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)

    model = build_model_for_scale(
        scale=scale, n_chans=X_train.shape[1], n_classes=n_classes
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    best_preds = np.zeros_like(y_val)

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Validation pass
        model.eval()
        preds_list = []
        with torch.no_grad():
            for xb, _ in val_loader:
                logits = model(xb.to(device))
                preds_list.append(logits.argmax(dim=1).cpu().numpy())

        val_preds = np.concatenate(preds_list)
        acc = accuracy_score(y_val, val_preds)
        if acc >= best_acc:
            best_acc = acc
            best_preds = val_preds

    return best_preds, best_acc


# ==============================================================================
# 4. POOLED MULTI-SUBJECT EVALUATION WITH CONFUSION MATRICES
# ==============================================================================
def run_pooled_cv(scale: str = "400ms", n_splits: int = 5, epochs: int = 80) -> None:
    """
    Pools all 6 subjects together and runs 5-fold StratifiedGroupKFold grouped
    by `stim_val` for binary comprehension (Not Understood vs. Understood).
    """
    print(f"\n=== ShallowFBCSPNet Binary Comprehension Pooled {n_splits}-Fold CV ({scale}) ===")
    data = load_pooled_dataset(scale)
    X, y, groups, subj_ids = data["X"], data["y"], data["stim_val"], data["subject_id"]
    counts = np.bincount(y, minlength=len(CLASS_NAMES))
    print(
        f"Total pooled windows: {len(y)} across {len(SUBJECTS)} subjects | "
        f"Not Understood: {counts[0]}, Understood: {counts[1]} | Shape: {X.shape}"
    )

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_preds = np.zeros_like(y)
    fold_accs = []

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups=groups), start=1):
        preds, acc = train_and_eval_fold(
            X[tr_idx], y[tr_idx],
            X[va_idx], y[va_idx],
            scale=scale,
            epochs=epochs,
            seed=42 + fold,
        )
        oof_preds[va_idx] = preds
        fold_accs.append(acc)
        print(f"Fold {fold}/{n_splits} | Train: {len(tr_idx)} | Val: {len(va_idx)} | Accuracy: {acc * 100:.2f}%")

    overall_acc = accuracy_score(y, oof_preds) * 100.0
    mean_fold_acc = np.mean(fold_accs) * 100.0
    std_fold_acc = np.std(fold_accs) * 100.0

    print(f"\nPooled Binary OOF Accuracy ({scale}): {overall_acc:.2f}% (Fold Mean: {mean_fold_acc:.2f}% ± {std_fold_acc:.2f}%)")
    print("\nAggregate Classification Report (All Subjects Pooled):")
    print(classification_report(y, oof_preds, target_names=CLASS_NAMES, digits=3))
    print("Aggregate Confusion Matrix (Rows = True, Cols = Predicted):")
    print(confusion_matrix(y, oof_preds, labels=list(range(len(CLASS_NAMES)))))

    # Per-subject breakdown from the pooled model's out-of-fold predictions
    print("\nPer-Subject Accuracy Breakdown (from Pooled Model):")
    for subj in SUBJECTS:
        s_mask = subj_ids == subj
        s_acc = accuracy_score(y[s_mask], oof_preds[s_mask]) * 100.0
        print(f"  Subject {subj} ({s_mask.sum()} windows): {s_acc:.2f}%")

    # 1. Save Pooled Aggregate Confusion Matrix PNG
    fig_agg, ax_agg = plt.subplots(figsize=(6.5, 5.5), dpi=150)
    im = draw_confusion_matrix(
        ax_agg,
        y,
        oof_preds,
        title=f"ShallowFBCSPNet Binary Pooled ({scale}) — All 6 Subjects\nOOF Accuracy: {overall_acc:.2f}% ({mean_fold_acc:.2f}% ± {std_fold_acc:.2f}%)",
    )
    cbar = fig_agg.colorbar(im, ax=ax_agg, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=9)
    plt.tight_layout()
    agg_path = RESULTS_DIR / f"cm_binary_pooled_aggregate_{scale}.png"
    plt.savefig(agg_path)
    plt.close(fig_agg)

    # 2. Save 2x3 Per-Subject Confusion Matrix Grid PNG (from Pooled Model)
    fig_grid, axes = plt.subplots(2, 3, figsize=(15, 9.5), dpi=150)
    for ax, subj in zip(axes.flat, SUBJECTS):
        s_mask = subj_ids == subj
        s_acc = accuracy_score(y[s_mask], oof_preds[s_mask]) * 100.0
        draw_confusion_matrix(
            ax,
            y[s_mask],
            oof_preds[s_mask],
            title=f"Subject {subj} (Pooled Model Acc: {s_acc:.2f}%)",
        )
    fig_grid.suptitle(
        f"ShallowFBCSPNet Binary Pooled ({scale}) — Per-Subject Out-of-Fold Confusion Matrices",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    grid_path = RESULTS_DIR / f"cm_binary_pooled_per_subject_{scale}.png"
    plt.savefig(grid_path, bbox_inches="tight")
    plt.close(fig_grid)

    print(f"\nSaved pooled aggregate confusion matrix -> {agg_path}")
    print(f"Saved pooled per-subject confusion matrix grid -> {grid_path}")


if __name__ == "__main__":
    run_pooled_cv(scale="400ms", n_splits=5, epochs=80)