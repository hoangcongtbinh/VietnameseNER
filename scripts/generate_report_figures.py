from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
FIG_DIR = ROOT / "docs" / "report" / "figures"

RUNS = [
    ("bilstm_crf", "BiLSTM-CRF (Full, 31 ep)", "#1d4ed8", "-"),
    ("bilstm_char_bilstm", "Char-BiLSTM + CRF", "#059669", "-"),
    ("bilstm_syllable", "Syllable-level + CRF", "#7c3aed", "--"),
    ("bilstm_lr_0003", "LR = 3e-4", "#0284c7", "-."),
    ("bilstm_word_baseline", "Word Baseline (Seed 42)", "#0f766e", ":"),
    ("bilstm_dropout_05", "Dropout = 0.5", "#d97706", "-."),
    ("bilstm_hidden_128", "Hidden = 128", "#9333ea", ":"),
    ("bilstm_no_crf", "No CRF (Softmax)", "#dc2626", "--"),
    ("bilstm_no_char", "No Char (Word-only)", "#64748b", "--"),
]


def load_history(run_name: str):
    path = CKPT_DIR / run_name / "metrics.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })


def plot_dev_f1(data_map):
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for run_name, label, color, ls in RUNS:
        hist = data_map[run_name]["history"]
        epochs = [h["epoch"] for h in hist]
        dev_f1 = [h["dev_f1"] * 100.0 for h in hist]
        ax.plot(epochs, dev_f1, label=label, color=color, linestyle=ls, linewidth=1.7)

    ax.set_title("Weights & Biases: Dev F1 (%) theo Epoch giua cac cau hinh Ablation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dev Span-level Strict F1 (%)")
    ax.set_xlim(1, 33)
    ax.set_ylim(75, 95)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "wandb_dev_f1_curves.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_train_loss(data_map):
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for run_name, label, color, ls in RUNS:
        hist = data_map[run_name]["history"]
        epochs = [h["epoch"] for h in hist]
        losses = [h["train_loss"] for h in hist]
        ax.plot(epochs, losses, label=label, color=color, linestyle=ls, linewidth=1.7)

    ax.set_title("Weights & Biases: Train Loss theo Epoch giua cac cau hinh Ablation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train Loss (NLL / Cross-Entropy)")
    ax.set_xlim(1, 33)
    ax.set_ylim(0, 17)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "wandb_train_loss_curves.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_ablation_bars(data_map, oov_map):
    labels = [
        "BiLSTM-CRF",
        "Char-BiLSTM",
        "LR=3e-4",
        "Syllable",
        "Baseline",
        "Drop=0.5",
        "Hid=128",
        "No CRF",
        "No Char",
    ]
    keys = [
        "bilstm_crf",
        "bilstm_char_bilstm",
        "bilstm_lr_0003",
        "bilstm_syllable",
        "bilstm_word_baseline",
        "bilstm_dropout_05",
        "bilstm_hidden_128",
        "bilstm_no_crf",
        "bilstm_no_char",
    ]
    overall = [data_map[k]["test_f1"] * 100.0 for k in keys]
    oov = [oov_map[k] for k in keys]

    x = list(range(len(keys)))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    b1 = ax.bar([i - w / 2 for i in x], overall, width=w, label="Test F1 (Overall)", color="#2563eb")
    b2 = ax.bar([i + w / 2 for i in x], oov, width=w, label="OOV F1 (>=1 tu la)", color="#f59e0b")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_title("So sanh Test F1 Tong the vs. OOV F1 tren tap Test (W&B Ablation)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("F1-Score (%)")
    ax.set_ylim(65, 99)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "wandb_ablation_f1_oov.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    data_map = {r: load_history(r) for r, *_ in RUNS}

    import sys
    sys.path.insert(0, str(ROOT))
    from src.data_loader.conll_dataset import read_conll
    from scripts.analyze_oov import compute_oov_metrics, parse_prediction_file

    word_vocab = {t.lower() for toks, _ in read_conll(ROOT / "data/processed/word/train.conll") for t in toks}
    syl_vocab = {t.lower() for toks, _ in read_conll(ROOT / "data/processed/syllable/train.conll") for t in toks}
    oov_map = {}
    for r, *_ in RUNS:
        v = syl_vocab if "syllable" in r else word_vocab
        res = compute_oov_metrics(parse_prediction_file(str(CKPT_DIR / r / "test_pred.tsv")), v, lower=True)
        oov_map[r] = res["oov"]["f1"] * 100.0

    plot_dev_f1(data_map)
    plot_train_loss(data_map)
    plot_ablation_bars(data_map, oov_map)
    print("Generated PDF figures in:", FIG_DIR)
    for f in sorted(FIG_DIR.glob("*.pdf")):
        print(" ", f.name, f.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
