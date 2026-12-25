"""Phần dùng chung của các notebook NHANES (01–04, 06, 09): nạp dữ liệu, chia tập, chấm điểm, vẽ hình.

Cách chia và cách che dữ liệu giống scripts/train_model.py, nên mọi notebook so sánh trên cùng một tập test.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,  # noqa: E402
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split  # noqa: E402

from src.models.datasets import DATASETS, mask_augment  # noqa: E402

BLUE, RED, GREEN, GRAY, ORANGE, PURPLE = "#2563eb", "#dc2626", "#16a34a", "#6b7280", "#f59e0b", "#8b5cf6"
np.set_printoptions(legacy="1.25")  # in 0.97 thay vì np.float64(0.97)
plt.rcParams.update({"figure.dpi": 90, "axes.spines.top": False, "axes.spines.right": False})


def load_split(name: str = "nhanes") -> SimpleNamespace:
    """Chia 70/10/20 phân tầng theo nhãn; *_aug là tập đã nhân đôi bằng cách che 40%, X_te_masked là tập test bị che."""
    spec = DATASETS[name]
    df = pd.read_csv(spec.csv_path)
    X, y = df[spec.features].astype(float), df[spec.label].astype(int)
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.125, stratify=y_tmp, random_state=42)
    X_aug, y_aug = mask_augment(X_tr, y_tr, spec, seed=0)
    X_val_aug, y_val_aug = mask_augment(X_val, y_val, spec, seed=1)
    X_te_masked = mask_augment(X_te, y_te, spec, seed=2)[0].iloc[len(X_te):].reset_index(drop=True)
    return SimpleNamespace(spec=spec, df=df, features=spec.features, vi=spec.feature_vi, X=X, y=y, X_tr=X_tr, y_tr=y_tr,
                           X_val=X_val, y_val=y_val, X_te=X_te, y_te=y_te, X_aug=X_aug, y_aug=y_aug, X_val_aug=X_val_aug,
                           y_val_aug=y_val_aug, X_val_masked=X_val_aug.iloc[len(X_val):].reset_index(drop=True),
                           X_te_masked=X_te_masked, te=df.loc[X_te.index])


def bootstrap_auc(y, p, n: int = 300, seed: int = 0) -> np.ndarray:
    """ROC-AUC trên n mẫu bootstrap. Cùng seed thì cùng mẫu, nên hiệu hai mảng là so sánh theo cặp."""
    y, p, rng = np.asarray(y), np.asarray(p), np.random.default_rng(seed)
    idx = (rng.integers(0, len(y), len(y)) for _ in range(n))
    return np.array([roc_auc_score(y[i], p[i]) for i in idx])


def test_table(d: SimpleNamespace, predictors: dict) -> pd.DataFrame:
    rows = []
    for name, f in predictors.items():
        p = f(d.X_te)
        lo, hi = np.percentile(bootstrap_auc(d.y_te, p), [2.5, 97.5])
        rows.append({"Mô hình": name, "ROC-AUC": roc_auc_score(d.y_te, p), "KTC 95%": f"[{lo:.3f}; {hi:.3f}]",
                     "PR-AUC": average_precision_score(d.y_te, p), "Brier": brier_score_loss(d.y_te, p),
                     "ROC-AUC khi che 40%": roc_auc_score(d.y_te, f(d.X_te_masked))})
    return pd.DataFrame(rows).set_index("Mô hình").round(4)


def paired_diff(y, p_a, p_b) -> str:
    d = bootstrap_auc(y, p_a) - bootstrap_auc(y, p_b)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f"{d.mean():+.4f}  KTC 95% [{lo:+.4f}; {hi:+.4f}]  → {'có ý nghĩa' if lo * hi > 0 else 'chưa phân biệt được'}"


def screen(y, p, t: float) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, np.asarray(p) >= t, labels=[0, 1]).ravel()
    return {"Độ nhạy": tp / max(tp + fn, 1), "Độ đặc hiệu": tn / max(tn + fp, 1), "PPV": tp / max(tp + fp, 1),
            "NPV": tn / max(tn + fn, 1), "Bỏ sót": int(fn), "Báo nhầm": int(fp)}


def pick_threshold(y_val, p_val, sensitivity: float = 0.80) -> float:
    """Ngưỡng cao nhất vẫn đạt độ nhạy yêu cầu trên validation."""
    _, tpr, thr = roc_curve(y_val, p_val)
    return float(thr[np.argmax(tpr >= sensitivity)])


def group_table(d: SimpleNamespace, p, t: float) -> pd.DataFrame:
    te, y, p = d.te, d.y_te.to_numpy(), np.asarray(p)
    groups = {"Toàn bộ": te.age_years > 0, "Nam": te.sex == 1, "Nữ": te.sex == 0, "20–44 tuổi": te.age_years < 45,
              "45–64 tuổi": te.age_years.between(45, 64), "Từ 65 tuổi": te.age_years >= 65, "Người gốc Á": te.asian == 1}
    rows = []
    for name, m in groups.items():
        m = m.to_numpy()
        s = screen(y[m], p[m], t)
        rows.append({"Nhóm": name, "n": int(m.sum()), "% bệnh": 100 * y[m].mean(), "ROC-AUC": roc_auc_score(y[m], p[m]),
                     "Độ nhạy": s["Độ nhạy"], "Độ đặc hiệu": s["Độ đặc hiệu"]})
    return pd.DataFrame(rows).set_index("Nhóm").round(3)


def plot_curves(y, preds: dict, colors=(GRAY, BLUE, RED, GREEN, ORANGE, PURPLE)) -> None:
    """ROC, precision–recall và biểu đồ hiệu chỉnh xác suất cho nhiều mô hình."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for (name, p), c in zip(preds.items(), colors):
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        frac, avg = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax[0].plot(fpr, tpr, color=c, label=f"{name} ({roc_auc_score(y, p):.3f})")
        ax[1].plot(rec[:-1], prec[:-1], color=c)
        ax[2].plot(avg, frac, "o-", ms=4, color=c)
    ax[0].plot([0, 1], [0, 1], "k:")
    ax[0].set(title="ROC", xlabel="1 − độ đặc hiệu", ylabel="Độ nhạy")
    ax[0].legend(fontsize=8)
    ax[1].axhline(np.mean(y), color="k", ls=":")
    ax[1].set(title="Precision–Recall", xlabel="Độ nhạy", ylabel="PPV", ylim=(0, 1))
    top = max(ax[2].get_xlim()[1], ax[2].get_ylim()[1])
    ax[2].plot([0, top], [0, top], "k:")
    ax[2].set(title="Hiệu chỉnh xác suất", xlabel="Xác suất dự đoán", ylabel="Tỷ lệ bệnh thực tế")
    plt.tight_layout()
    plt.show()


def permutation_drop(predict, X: pd.DataFrame, y, repeats: int = 3, seed: int = 0) -> pd.Series:
    """ROC-AUC giảm bao nhiêu khi xáo trộn từng cột (trung bình nhiều lần)."""
    rng, base, out = np.random.default_rng(seed), roc_auc_score(y, predict(X)), {}
    for f in X.columns:
        d = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[f] = rng.permutation(Xp[f].to_numpy())
            d.append(base - roc_auc_score(y, predict(Xp)))
        out[f] = np.mean(d)
    return pd.Series(out)


def partial_dependence(predict, X: pd.DataFrame, feature: str, grid) -> np.ndarray:
    """Xác suất trung bình khi gán cùng một giá trị cho mọi người, các cột khác giữ nguyên."""
    return np.array([np.mean(predict(X.assign(**{feature: float(v)}))) for v in grid])
