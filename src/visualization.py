"""Trực quan hóa phân tích dữ liệu, khảo sát tham số, đánh giá mô hình và phân tích phần dư."""

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import COLUMN_METADATA, FEATURE_COLUMNS, TARGET_COLUMN

# Cấu hình font chuẩn hỗ trợ đầy đủ tiếng Việt trên Windows/Linux
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300


def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_feature_distributions(df: pd.DataFrame, output_path: Path) -> None:
    """Hình 1: Phân phối tần suất của 8 biến đầu vào và biến đích (lưới 3x3)."""
    cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    fig, axes = plt.subplots(3, 3, figsize=(14, 10.5))
    axes_flat = axes.ravel()

    colors = ["#2B6CB0"] * 8 + ["#C53030"]
    for i, col in enumerate(cols):
        ax = axes_flat[i]
        meta = COLUMN_METADATA[col]
        vals = df[col].to_numpy()
        ax.hist(vals, bins=24, color=colors[i], alpha=0.82, edgecolor="white", linewidth=0.6)
        mean_v = float(np.mean(vals))
        med_v = float(np.median(vals))
        ax.axvline(mean_v, color="#1A202C", linestyle="--", linewidth=1.3, label=f"TB: {mean_v:.1f}")
        ax.axvline(med_v, color="#D69E2E", linestyle="-", linewidth=1.3, label=f"TV: {med_v:.1f}")
        ax.set_title(f"{meta.vietnamese_name} ({meta.unit})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(meta.english_name, fontsize=9)
        ax.set_ylabel("Tần suất", fontsize=9)
        ax.grid(axis="y", alpha=0.25, linestyle=":")
        ax.legend(fontsize=8, frameon=True, loc="upper right")

    fig.suptitle(
        "Phân phối tần suất 8 đặc trưng cấp phối và Cường độ chịu nén (n = 1.030)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save_fig(fig, output_path)


def plot_boxplots_dispersion(df: pd.DataFrame, output_path: Path) -> None:
    """Hình 2: Boxplot đánh giá độ phân tán và giá trị ngoại lệ cho từng biến."""
    cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 9.5))
    axes_flat = axes.ravel()

    for i, col in enumerate(cols):
        ax = axes_flat[i]
        meta = COLUMN_METADATA[col]
        color = "#E53E3E" if col == TARGET_COLUMN else "#3182CE"
        bp = ax.boxplot(
            df[col].to_numpy(),
            vert=False,
            patch_artist=True,
            widths=0.55,
            boxprops=dict(facecolor=color, alpha=0.55, edgecolor="#1A202C"),
            medianprops=dict(color="#1A202C", linewidth=1.8),
            whiskerprops=dict(color="#4A5568"),
            capprops=dict(color="#4A5568"),
            flierprops=dict(marker="o", markersize=4, markerfacecolor="#DD6B20", alpha=0.7),
        )
        ax.set_title(f"{meta.vietnamese_name} ({meta.unit})", fontsize=10.5, fontweight="bold")
        ax.set_yticks([])
        ax.grid(axis="x", alpha=0.3, linestyle=":")
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        ax.set_xlabel(f"Q1={q1:.1f} | Med={df[col].median():.1f} | Q3={q3:.1f}", fontsize=8.5)

    fig.suptitle(
        "Biểu đồ hộp (Boxplot) thể hiện độ phân tán và ngoại lệ của các biến",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save_fig(fig, output_path)


def plot_correlation_and_nonlinearity(df: pd.DataFrame, output_path: Path) -> None:
    """Hình 3: Ma trận tương quan Pearson và đồ thị phân tán các biến chính theo MPa."""
    fig = plt.figure(figsize=(15, 7))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.28, hspace=0.36)

    # Panel trái: Heatmap tương quan 9x9
    ax_hm = fig.add_subplot(gs[:, 0])
    cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    labels = [COLUMN_METADATA[c].vietnamese_name for c in cols]
    corr = df[cols].corr(method="pearson").to_numpy()
    im = ax_hm.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")

    ax_hm.set_xticks(range(len(cols)))
    ax_hm.set_yticks(range(len(cols)))
    ax_hm.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.5)
    ax_hm.set_yticklabels(labels, fontsize=8.5)
    ax_hm.set_title("Ma trận tương quan Pearson (r)", fontsize=11, fontweight="bold")

    for r_i in range(len(cols)):
        for c_i in range(len(cols)):
            val = corr[r_i, c_i]
            txt_color = "white" if abs(val) > 0.55 else "#1A202C"
            ax_hm.text(
                c_i, r_i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=7.5
            )
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

    # 4 biểu đồ phân tán thể hiện quan hệ tuyến tính vs phi tuyến
    scatter_features = ["cement", "age", "water", "superplasticizer"]
    positions = [(0, 1), (0, 2), (1, 1), (1, 2)]
    for feat, (row_i, col_i) in zip(scatter_features, positions):
        ax = fig.add_subplot(gs[row_i, col_i])
        meta = COLUMN_METADATA[feat]
        x = df[feat].to_numpy()
        y = df[TARGET_COLUMN].to_numpy()
        ax.scatter(x, y, s=14, alpha=0.45, color="#2B6CB0", edgecolors="none")

        # Đường hồi quy đơn biến & xu hướng bậc 2 để lộ rõ tính phi tuyến
        order = np.argsort(x)
        x_sorted = x[order]
        z1 = np.polyfit(x, y, 1)
        z2 = np.polyfit(x, y, 2)
        ax.plot(x_sorted, np.polyval(z1, x_sorted), color="#E53E3E", lw=1.6, label="Tuyến tính")
        ax.plot(
            x_sorted,
            np.polyval(z2, x_sorted),
            color="#2F855A",
            lw=1.6,
            linestyle="--",
            label="Bậc 2 (phi tuyến)",
        )
        r_val = float(np.corrcoef(x, y)[0, 1])
        ax.set_title(f"{meta.vietnamese_name} vs Cường độ (r = {r_val:.2f})", fontsize=10, fontweight="bold")
        ax.set_xlabel(f"{meta.vietnamese_name} ({meta.unit})", fontsize=8.5)
        ax.set_ylabel("Cường độ (MPa)", fontsize=8.5)
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(fontsize=7.5, loc="best")

    fig.suptitle(
        "Phân tích tương quan và dấu hiệu quan hệ phi tuyến trong dữ liệu bê tông",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    _save_fig(fig, output_path)


def plot_tree_depth_tuning(
    tuning_df: pd.DataFrame,
    best_depth_param: int | None,
    output_path: Path,
) -> None:
    """Hình 4: Đường cong khảo sát max_depth trên tập Train và Validation."""
    numeric_df = tuning_df[tuning_df["max_depth_numeric"] > 0].copy()
    depths = numeric_df["max_depth_numeric"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # RMSE
    ax1.plot(depths, numeric_df["train_rmse"], marker="o", ms=4.5, color="#2B6CB0", lw=2, label="Train RMSE")
    ax1.plot(depths, numeric_df["val_rmse"], marker="s", ms=4.5, color="#E53E3E", lw=2, label="Validation RMSE")
    if best_depth_param is not None:
        best_row = numeric_df[numeric_df["max_depth_numeric"] == best_depth_param].iloc[0]
        ax1.axvline(best_depth_param, color="#2F855A", linestyle="--", lw=1.6)
        ax1.scatter([best_depth_param], [best_row["val_rmse"]], color="#2F855A", s=90, zorder=5)
        ax1.annotate(
            f"Tối ưu: depth={best_depth_param}\nVal RMSE={best_row['val_rmse']:.2f} MPa",
            xy=(best_depth_param, best_row["val_rmse"]),
            xytext=(best_depth_param + 1.2, best_row["val_rmse"] + 1.0),
            arrowprops=dict(arrowstyle="->", color="#2F855A"),
            fontsize=9,
            fontweight="bold",
            color="#22543D",
        )
    ax1.set_title("Khảo sát độ sâu cây theo RMSE", fontsize=11, fontweight="bold")
    ax1.set_xlabel("max_depth", fontsize=10)
    ax1.set_ylabel("RMSE (MPa)", fontsize=10)
    ax1.set_xticks(range(1, 21, 2))
    ax1.grid(alpha=0.3, linestyle=":")
    ax1.legend(fontsize=9)

    # R2
    ax2.plot(depths, numeric_df["train_r2"], marker="o", ms=4.5, color="#2B6CB0", lw=2, label="Train R²")
    ax2.plot(depths, numeric_df["val_r2"], marker="s", ms=4.5, color="#E53E3E", lw=2, label="Validation R²")
    if best_depth_param is not None:
        best_row = numeric_df[numeric_df["max_depth_numeric"] == best_depth_param].iloc[0]
        ax2.axvline(best_depth_param, color="#2F855A", linestyle="--", lw=1.6)
        ax2.scatter([best_depth_param], [best_row["val_r2"]], color="#2F855A", s=90, zorder=5)
    ax2.set_title("Khảo sát độ sâu cây theo R²", fontsize=11, fontweight="bold")
    ax2.set_xlabel("max_depth", fontsize=10)
    ax2.set_ylabel("Hệ số xác định R²", fontsize=10)
    ax2.set_xticks(range(1, 21, 2))
    ax2.grid(alpha=0.3, linestyle=":")
    ax2.legend(fontsize=9)

    fig.suptitle(
        "Lựa chọn tham số max_depth cho Decision Tree Regressor trên tập Validation",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    _save_fig(fig, output_path)


def plot_actual_vs_predicted(
    y_test: np.ndarray | pd.Series,
    y_pred_linear: np.ndarray,
    y_pred_tree: np.ndarray,
    metrics_linear: Dict[str, float],
    metrics_tree: Dict[str, float],
    best_depth: int,
    output_path: Path,
) -> None:
    """Hình 5: Biểu đồ Thực tế vs Dự đoán trên tập Test cho cả hai mô hình."""
    y_t = np.asarray(y_test, dtype=float)
    min_v = float(min(y_t.min(), y_pred_linear.min(), y_pred_tree.min())) - 2
    max_v = float(max(y_t.max(), y_pred_linear.max(), y_pred_tree.max())) + 2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.8), sharex=True, sharey=True)

    panels = [
        (ax1, y_pred_linear, metrics_linear, "Linear Regression (Tuyến tính)", "#2B6CB0"),
        (ax2, y_pred_tree, metrics_tree, f"Decision Tree Regressor (max_depth={best_depth})", "#2F855A"),
    ]
    for ax, y_p, m, title, color in panels:
        ax.scatter(y_t, y_p, s=26, alpha=0.68, color=color, edgecolors="white", linewidth=0.4)
        ax.plot([min_v, max_v], [min_v, max_v], color="#C53030", linestyle="--", lw=1.8, label="Đường lý tưởng y = ŷ")
        ax.set_xlim(min_v, max_v)
        ax.set_ylim(min_v, max_v)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Giá trị thực tế y (MPa)", fontsize=10)
        ax.set_ylabel("Giá trị dự đoán ŷ (MPa)", fontsize=10)
        ax.grid(alpha=0.3, linestyle=":")
        info_txt = f"MAE  = {m['mae']:.2f} MPa\nRMSE = {m['rmse']:.2f} MPa\nR²   = {m['r2']:.4f}"
        ax.text(
            0.05,
            0.95,
            info_txt,
            transform=ax.transAxes,
            va="top",
            fontsize=9.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#F7FAFC", edgecolor="#CBD5E0"),
        )
        ax.legend(loc="lower right", fontsize=9)

    fig.suptitle(
        "So sánh giá trị Thực tế và Dự đoán trên tập Test (n = {n})".format(n=len(y_t)),
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, output_path)


def plot_residual_analysis(
    y_test: np.ndarray | pd.Series,
    y_pred_linear: np.ndarray,
    y_pred_tree: np.ndarray,
    best_depth: int,
    output_path: Path,
) -> None:
    """Hình 6: Phân tích phần dư e = y - ŷ (scatter + xu hướng cong & histogram) trên Test."""
    y_t = np.asarray(y_test, dtype=float)
    res_lin = y_t - y_pred_linear
    res_tree = y_t - y_pred_tree

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))

    # Hàng 1: Residuals vs Predicted
    for col_i, (y_p, res, title, color) in enumerate(
        [
            (y_pred_linear, res_lin, "Phần dư vs Dự đoán — Linear Regression", "#2B6CB0"),
            (y_pred_tree, res_tree, f"Phần dư vs Dự đoán — Decision Tree (depth={best_depth})", "#2F855A"),
        ]
    ):
        ax = axes[0, col_i]
        ax.scatter(y_p, res, s=24, alpha=0.65, color=color, edgecolors="white", linewidth=0.3)
        ax.axhline(0.0, color="#C53030", linestyle="--", lw=1.6, label="Đường chuẩn e = 0")

        # Đường xu hướng bậc 2 của phần dư giúp nhận diện giới hạn tuyến tính
        order = np.argsort(y_p)
        z2 = np.polyfit(y_p, res, 2)
        ax.plot(
            y_p[order],
            np.polyval(z2, y_p[order]),
            color="#D69E2E",
            lw=2.0,
            label="Xu hướng bậc 2 của phần dư",
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Giá trị dự đoán ŷ (MPa)", fontsize=9.5)
        ax.set_ylabel("Phần dư e = y - ŷ (MPa)", fontsize=9.5)
        ax.grid(alpha=0.3, linestyle=":")
        ax.legend(fontsize=8.5, loc="best")

    # Hàng 2: Histogram phần dư
    for col_i, (res, title, color) in enumerate(
        [
            (res_lin, "Phân phối phần dư — Linear Regression", "#2B6CB0"),
            (res_tree, f"Phân phối phần dư — Decision Tree (depth={best_depth})", "#2F855A"),
        ]
    ):
        ax = axes[1, col_i]
        ax.hist(res, bins=22, color=color, alpha=0.75, edgecolor="white")
        ax.axvline(0.0, color="#C53030", linestyle="--", lw=1.6, label="e = 0")
        ax.axvline(np.mean(res), color="#1A202C", linestyle="-", lw=1.4, label=f"TB = {np.mean(res):.2f}")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Phần dư e (MPa)", fontsize=9.5)
        ax.set_ylabel("Số lượng mẫu Test", fontsize=9.5)
        ax.grid(axis="y", alpha=0.3, linestyle=":")
        ax.legend(fontsize=8.5)

    fig.suptitle(
        "Phân tích phần dư (Residual Analysis) trên tập Test",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, output_path)


def plot_feature_importance_comparison(
    coef_rows: List[Dict],
    tree_importances: np.ndarray,
    output_path: Path,
) -> None:
    """Hình 7: So sánh tầm quan trọng đặc trưng giữa Linear Regression (|w_std|) và Decision Tree."""
    df_imp = pd.DataFrame(coef_rows)
    df_imp["tree_importance"] = tree_importances
    df_imp["linear_norm_importance"] = (
        df_imp["abs_coef_standardized"] / df_imp["abs_coef_standardized"].sum()
    )
    df_imp = df_imp.sort_values("tree_importance", ascending=True)

    y_pos = np.arange(len(df_imp))
    height = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.barh(
        y_pos - height / 2,
        df_imp["linear_norm_importance"],
        height=height,
        color="#2B6CB0",
        alpha=0.85,
        label="Linear Regression (Tỷ trọng |hệ số chuẩn hóa|)",
    )
    ax.barh(
        y_pos + height / 2,
        df_imp["tree_importance"],
        height=height,
        color="#2F855A",
        alpha=0.85,
        label="Decision Tree (Mức giảm MSE chuẩn hóa)",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_imp["vietnamese_name"], fontsize=10)
    ax.set_xlabel("Tỷ trọng đóng góp tương đối (tổng = 1.0)", fontsize=10)
    ax.set_title(
        "So sánh mức độ đóng góp đặc trưng giữa Hồi quy tuyến tính và Cây hồi quy",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.3, linestyle=":")
    ax.legend(loc="lower right", fontsize=9.5)

    for i, (_, r) in enumerate(df_imp.iterrows()):
        ax.text(r["linear_norm_importance"] + 0.005, i - height / 2, f"{r['linear_norm_importance']:.3f}", va="center", fontsize=8)
        ax.text(r["tree_importance"] + 0.005, i + height / 2, f"{r['tree_importance']:.3f}", va="center", fontsize=8)

    ax.set_xlim(0, max(df_imp["linear_norm_importance"].max(), df_imp["tree_importance"].max()) + 0.07)
    fig.tight_layout()
    _save_fig(fig, output_path)
