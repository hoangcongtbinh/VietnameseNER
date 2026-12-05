"""Generate publication-ready figures for the ACL report (docs/report/figures/)."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "grid.color": "#dddddd",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    }
)


def plot_overall_f1_oov() -> None:
    models = [
        "PhoBERT-CRF\n(best)",
        "PhoBERT-Lin\n(3e-5)",
        "XLM-R-CRF\n(Syllable)",
        "XLM-R-Lin\n(Syllable)",
        "XLM-R-Lin\n(Word)",
        "BiLSTM-CRF\n(best)",
        "LLM\nFew-shot",
        "LLM\nZero-shot",
        "PhoBERT\nFrozen",
    ]
    test_f1 = [95.93, 95.53, 95.51, 95.14, 94.82, 92.63, 89.55, 88.91, 86.37]
    oov_f1 = [92.54, 92.50, 91.94, 92.44, 90.00, 80.83, 87.56, 86.90, 79.78]

    x = np.arange(len(models))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11.2, 4.3))
    rects1 = ax.bar(
        x - width / 2,
        test_f1,
        width,
        label="Test Micro-F1 (%)",
        color="#1f4e79",
        edgecolor="white",
    )
    rects2 = ax.bar(
        x + width / 2,
        oov_f1,
        width,
        label="OOV F1 (%)",
        color="#2e8b57",
        edgecolor="white",
    )

    ax.set_ylabel("F1 (%)", fontsize=10)
    ax.set_title(
        "So sánh Test Micro-F1 và OOV F1 trên 3.000 câu kiểm thử PhoNER_COVID19",
        fontsize=11,
        pad=10,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.5)
    ax.set_ylim(72, 100.5)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9, loc="upper right")

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 2.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#1f4e79",
        )
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 2.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#2e8b57",
        )

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_overall_f1_oov.png", dpi=300)
    plt.close(fig)


def plot_per_entity_f1() -> None:
    entities = [
        "JOB (173)",
        "SYMPTOM_AND_DISEASE (1,136)",
        "ORGANIZATION (771)",
        "NAME (318)",
        "LOCATION (4,441)",
        "GENDER (462)",
        "AGE (582)",
        "DATE (1,654)",
        "PATIENT_ID (2,005)",
        "TRANSPORTATION (193)",
    ]

    phobert_crf = [79.66, 90.70, 91.07, 95.94, 95.79, 97.62, 98.55, 98.94, 98.58, 98.71]
    xlmr_crf = [79.65, 89.28, 90.31, 95.09, 95.54, 96.58, 98.04, 98.86, 98.33, 97.93]
    bilstm_crf = [65.06, 84.18, 84.97, 87.22, 92.49, 95.27, 96.37, 98.04, 97.42, 92.23]
    llm_fewshot = [58.93, 86.66, 77.31, 87.34, 89.18, 89.12, 83.74, 93.54, 97.80, 96.86]

    y = np.arange(len(entities))
    h = 0.20

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.barh(y + 1.5 * h, phobert_crf, h, label="PhoBERT-CRF (best)", color="#1f4e79")
    ax.barh(y + 0.5 * h, xlmr_crf, h, label="XLM-R-CRF (Syllable)", color="#4a90e2")
    ax.barh(y - 0.5 * h, bilstm_crf, h, label="BiLSTM-CRF (best)", color="#2e8b57")
    ax.barh(y - 1.5 * h, llm_fewshot, h, label="LLM Few-shot", color="#d97706")

    ax.set_xlabel("F1 theo thực thể (%)", fontsize=10)
    ax.set_title(
        "So sánh F1 (%) trên 10 loại thực thể giữa 3 nhánh mô hình",
        fontsize=11,
        pad=10,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(entities, fontsize=8.5)
    ax.set_xlim(50, 103)
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=8.5,
        loc="lower right",
    )

    for idx, val in enumerate(phobert_crf):
        ax.text(val + 0.4, idx + 1.5 * h, f"{val:.1f}", va="center", fontsize=7.2, color="#1f4e79")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_per_entity_f1.png", dpi=300)
    plt.close(fig)


def plot_span_errors() -> None:
    models = [
        "PhoBERT-CRF\n(667 lỗi)",
        "XLM-R-CRF\n(747 lỗi)",
        "BiLSTM-CRF\n(1.244 lỗi)",
        "LLM Few-shot\n(1.851 lỗi)",
        "LLM Zero-shot\n(1.947 lỗi)",
    ]
    boundary = np.array([192, 211, 327, 423, 437])
    type_err = np.array([78, 81, 111, 136, 154])
    both_err = np.array([18, 17, 41, 56, 65])
    fn_err = np.array([182, 204, 436, 550, 647])
    fp_err = np.array([197, 234, 329, 686, 644])

    x = np.arange(len(models))
    w = 0.52

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(x, fp_err, w, label="Đoán thừa (FP)", color="#b91c1c")
    ax.bar(x, fn_err, w, bottom=fp_err, label="Bỏ sót (FN)", color="#ef4444")
    ax.bar(x, boundary, w, bottom=fp_err + fn_err, label="Lệch biên", color="#f59e0b")
    ax.bar(x, type_err, w, bottom=fp_err + fn_err + boundary, label="Sai nhãn", color="#3b82f6")
    ax.bar(
        x,
        both_err,
        w,
        bottom=fp_err + fn_err + boundary + type_err,
        label="Lệch biên và sai nhãn",
        color="#8b5cf6",
    )

    totals = fp_err + fn_err + boundary + type_err + both_err
    for idx, total in enumerate(totals):
        ax.text(idx, total + 30, f"{total:,}", ha="center", va="bottom", fontsize=8.5)

    ax.set_ylabel("Số lượng lỗi", fontsize=9.5)
    ax.set_title("Phân tích lỗi thực thể trên 3.000 câu kiểm thử (11.735 thực thể)", fontsize=10.2, pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.5)
    ax.set_ylim(0, 2220)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.2, loc="upper left")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_llm_errors.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot_overall_f1_oov()
    plot_per_entity_f1()
    plot_span_errors()
    print(f"Generated 3 figures in {OUT_DIR}")
