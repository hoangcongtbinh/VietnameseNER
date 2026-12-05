"""Kiểm thử khung chuẩn hóa logging Weights & Biases."""

import torch

from src.evaluation.wandb_logger import (
    build_run_metadata,
    collect_hardware_info,
    compute_dataset_stats,
    compute_split_stats,
    count_model_params,
    extract_canonical_summary,
    format_epoch_metrics,
    infer_data_level,
    log_final_evaluation,
)


def test_hardware_and_param_counts():
    hw = collect_hardware_info(torch.device("cpu"))
    assert hw["device"] == "cpu"
    assert hw["gpu_name"] == "CPU"
    assert "torch_version" in hw

    layer = torch.nn.Linear(4, 2)
    counts = count_model_params(layer)
    assert counts["num_params"] == 10
    assert counts["trainable_params"] == 10

    layer.weight.requires_grad = False
    counts_frozen = count_model_params(layer)
    assert counts_frozen["num_params"] == 10
    assert counts_frozen["trainable_params"] == 2


def test_infer_data_level_and_metadata():
    assert infer_data_level({"level": "syllable"}) == "syllable"
    assert infer_data_level({"train": "data/processed/syllable/train.conll"}) == "syllable"
    assert infer_data_level({"train": "data/processed/word/train.conll"}) == "word"
    assert infer_data_level(path_hint="data/processed/syllable/test.conll") == "syllable"

    group, tags = build_run_metadata("bilstm-crf", "word", seed=42, extra_tags=["char:cnn", "crf:on"])
    assert group == "bilstm-crf-word"
    assert "bilstm-crf" in tags
    assert "level:word" in tags
    assert "seed:42" in tags
    assert "char:cnn" in tags


def test_format_epoch_metrics():
    record = {
        "epoch": 3,
        "train_loss": 1.25,
        "val_loss": 0.95,
        "dev_precision": 0.91,
        "dev_recall": 0.89,
        "dev_f1": 0.90,
        "dev_macro_f1": 0.86,
        "lr": 0.001,
        "epoch_time_sec": 12.5,
        "ignored_str": "abc",
    }
    formatted = format_epoch_metrics(record)
    assert formatted["epoch"] == 3
    assert formatted["train/loss"] == 1.25
    assert formatted["val/loss"] == 0.95
    assert formatted["train/lr"] == 0.001
    assert formatted["train/epoch_time_sec"] == 12.5
    assert formatted["dev/precision"] == 0.91
    assert formatted["dev/recall"] == 0.89
    assert formatted["dev/f1"] == 0.90
    assert formatted["dev/macro_f1"] == 0.86
    assert "ignored_str" not in formatted


def test_extract_canonical_summary():
    payload = {
        "best_dev_f1": 0.91,
        "test_precision": 0.90,
        "test_recall": 0.88,
        "test_f1": 0.89,
        "test_macro_f1": 0.85,
        "train_time_sec": 123.4,
        "avg_epoch_time_sec": 10.2,
        "num_params": 1000000,
        "best_epoch": 12,
        "non_numeric": "ignored",
    }
    summary = extract_canonical_summary(payload)
    assert summary["dev/best_f1"] == 0.91
    assert summary["test/precision"] == 0.90
    assert summary["test/recall"] == 0.88
    assert summary["test/f1"] == 0.89
    assert summary["test/macro_f1"] == 0.85
    assert summary["train/time_sec"] == 123.4
    assert summary["train/avg_epoch_time_sec"] == 10.2
    assert summary["system/num_params"] == 1000000.0
    assert summary["train/best_epoch"] == 12.0
    assert "non_numeric" not in summary

    # Chuẩn hóa system/eval_samples từ test_sents hoặc total_samples
    assert extract_canonical_summary({"test_sents": 3000})["system/eval_samples"] == 3000.0
    assert extract_canonical_summary({"total_samples": 200})["system/eval_samples"] == 200.0
    assert (
        extract_canonical_summary({"eval_samples": 150, "test_sents": 3000})["system/eval_samples"]
        == 150.0
    )


def test_log_final_evaluation_with_error_examples():
    class FakeRun:
        def __init__(self):
            self.summary = {}
            self.logged = []

        def log(self, payload):
            self.logged.append(payload)

    run = FakeRun()
    log_final_evaluation(
        run,
        summary_metrics={"test_f1": 0.92, "test_sents": 3000},
        per_entity={"LOCATION": {"precision": 0.9, "recall": 0.95, "f1": 0.924, "support": 100}},
        error_counts={"total_gold": 100, "exact_match": 90, "type_error": 2},
        error_examples={
            "type_error": [
                {
                    "sent_idx": 3,
                    "text": "Bạch Mai",
                    "gold_tag": "ORGANIZATION",
                    "pred_tag": "LOCATION",
                    "sentence": "Bệnh nhân điều trị tại Bạch Mai",
                }
            ],
            "false_negative": [
                {
                    "sent_idx": 7,
                    "tag": "JOB",
                    "text": "bác sĩ",
                    "sentence": "Anh là bác sĩ",
                }
            ],
        },
    )
    assert run.summary["test/f1"] == 0.92
    assert run.summary["system/eval_samples"] == 3000.0
    assert run.summary["per_entity/LOCATION_f1"] == 0.924
    assert run.summary["errors/type_error"] == 2

    logged_keys = {k for item in run.logged for k in item.keys()}
    assert {"per_entity_metrics", "error_breakdown", "error_examples"} <= logged_keys


def test_compute_dataset_stats():
    train = [
        (["Bệnh_viện", "Chợ_Rẫy", "ở", "TP_HCM"], ["B-ORGANIZATION", "I-ORGANIZATION", "O", "B-LOCATION"]),
    ]
    dev = [
        (["Hà_Nội", "đẹp"], ["B-LOCATION", "O"]),
    ]
    test = [
        (["47", "tuổi"], ["B-AGE", "O"]),
    ]
    stats = compute_dataset_stats(train, dev, test)
    assert stats["train"]["num_sents"] == 1
    assert stats["train"]["num_tokens"] == 4
    assert stats["train"]["num_entities"] == 2
    assert stats["train"]["entity_counts"] == {"LOCATION": 1, "ORGANIZATION": 1}
    assert stats["dev"]["num_entities"] == 1
    assert stats["test"]["entity_counts"] == {"AGE": 1}
