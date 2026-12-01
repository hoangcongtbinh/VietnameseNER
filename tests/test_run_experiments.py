"""Kiểm thử bộ chạy kịch bản hàng loạt (grid expansion, chống lặp, resume)."""

import json
from pathlib import Path

import torch
import yaml

from scripts.run_experiments import (
    build_train_command,
    compute_config_hash,
    expand_manifest,
    filter_experiments,
    inspect_experiment_status,
)
from scripts.train_bilstm import main as train_bilstm_main


def test_expand_manifest_and_hash_stability(tmp_path: Path):
    base_cfg = {
        "data": {"train": "a.conll", "dev": "b.conll", "test": "c.conll", "level": "word"},
        "model": {"dropout": 0.1, "use_crf": False},
        "train": {"epochs": 10, "lr": 0.001, "seed": 42, "use_wandb": False},
    }
    base_path = tmp_path / "base.yaml"
    base_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    manifest = {
        "defaults": {"wandb_project": "vietnamese-ner"},
        "experiments": [
            {
                "id": "single_exp",
                "runner": "bilstm",
                "base_config": str(base_path),
                "tags": ["core"],
                "overrides": {"model.use_crf": True},
            },
            {
                "id": "grid_exp",
                "runner": "transformer",
                "base_config": str(base_path),
                "tags": ["tuning"],
                "grid": {
                    "train.lr": [1e-5, 3e-5],
                    "model.dropout": [0.1, 0.2],
                },
            },
        ],
    }
    manifest_path = tmp_path / "experiments.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    _, exps = expand_manifest(manifest_path, root_dir=tmp_path)
    assert len(exps) == 5
    assert exps[0]["id"] == "single_exp"
    assert exps[0]["config"]["model"]["use_crf"] is True

    grid_ids = [e["id"] for e in exps[1:]]
    assert "grid_exp__lr1e-05_dropout0.1" in grid_ids
    assert "grid_exp__lr3e-05_dropout0.2" in grid_ids

    # Đổi cờ W&B không làm thay đổi config_hash
    cfg_a = dict(exps[0]["config"])
    cfg_b = yaml.safe_load(yaml.safe_dump(cfg_a))
    cfg_b["train"]["use_wandb"] = True
    cfg_b["train"]["wandb_entity"] = "team-uet"
    cfg_b["train"]["wandb_tags"] = ["core", "ablation"]
    assert compute_config_hash(cfg_a) == compute_config_hash(cfg_b)

    cmd = build_train_command(exps[0], tmp_path / "resolved.yaml", resume=False, use_wandb=True)
    assert "--wandb_tags" in cmd
    assert "core" in cmd

    # Lọc theo model, tag, only, from
    assert len(filter_experiments(exps, models=["bilstm"])) == 1
    assert len(filter_experiments(exps, models=["transformer"])) == 4
    assert len(filter_experiments(exps, models=["transformer"], tags=["tuning"])) == 4
    assert len(filter_experiments(exps, models=["bilstm"], tags=["tuning"])) == 0
    assert len(filter_experiments(exps, tags=["tuning"])) == 4
    assert len(filter_experiments(exps, only=["grid_exp"])) == 4
    assert len(filter_experiments(exps, from_id="grid_exp__lr3e-05_dropout0.1")) == 2


def test_inspect_status_transitions(tmp_path: Path):
    out_dir = tmp_path / "checkpoints" / "exp1"
    cfg = {"data": {"level": "word"}, "train": {"epochs": 10, "lr": 0.001}}
    exp = {
        "id": "exp1",
        "out_dir": out_dir,
        "config": cfg,
        "config_hash": compute_config_hash(cfg),
    }

    # 1. Chưa chạy -> PENDING
    assert inspect_experiment_status(exp)["status"] == "PENDING"

    # 2. Có latest.pt -> IN_PROGRESS + can_resume
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": 4}, out_dir / "latest.pt")
    info_prog = inspect_experiment_status(exp)
    assert info_prog["status"] == "IN_PROGRESS"
    assert info_prog["can_resume"] is True
    assert "4/10" in info_prog["detail"]

    # 3. Đủ best.pt + test_pred.tsv + metrics.json cùng hash -> DONE
    (out_dir / "best.pt").write_bytes(b"ok")
    (out_dir / "test_pred.tsv").write_text("a\tO\tO\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps({"test_f1": 0.88, "cfg": cfg}), encoding="utf-8"
    )
    info_done = inspect_experiment_status(exp)
    assert info_done["status"] == "DONE"
    assert info_done["test_f1"] == 0.88

    # 4. Đổi lr trong config -> STALE
    exp_changed = dict(exp)
    cfg_new = {"data": {"level": "word"}, "train": {"epochs": 10, "lr": 0.005}}
    exp_changed["config"] = cfg_new
    exp_changed["config_hash"] = compute_config_hash(cfg_new)
    assert inspect_experiment_status(exp_changed)["status"] == "STALE"


def test_bilstm_resume_from_latest_checkpoint(tmp_path: Path):
    sample_conll = (
        "Nguyễn_Văn_A B-PER\n"
        "ở O\n"
        "Hà_Nội B-LOC\n\n"
        "Bệnh_viện B-ORG\n"
        "Bạch_Mai I-ORG\n"
        "tại O\n"
        "Hà_Nội B-LOC\n"
    )
    for name in ("train.conll", "dev.conll", "test.conll"):
        (tmp_path / name).write_text(sample_conll, encoding="utf-8")

    out_dir = tmp_path / "checkpoints" / "bilstm_resume_test"
    cfg = {
        "data": {
            "train": str(tmp_path / "train.conll"),
            "dev": str(tmp_path / "dev.conll"),
            "test": str(tmp_path / "test.conll"),
            "level": "word",
            "lower_words": True,
            "max_word_len": 20,
        },
        "embedding": {"path": None, "binary": False, "dim": 16, "freeze": False},
        "model": {
            "use_char": True,
            "char_dim": 8,
            "char_filters": 8,
            "char_encoder_type": "cnn",
            "char_dropout": 0.0,
            "hidden": 16,
            "num_layers": 1,
            "dropout": 0.0,
            "word_dropout": 0.0,
            "use_crf": True,
            "constrain_bio": False,
        },
        "train": {
            "epochs": 1,
            "batch_size": 2,
            "lr": 0.01,
            "clip": 5.0,
            "patience": 5,
            "seed": 42,
            "use_wandb": False,
            "out_dir": str(out_dir),
        },
    }
    cfg_path = tmp_path / "bilstm.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # Chạy 1 epoch đầu
    train_bilstm_main(str(cfg_path), epochs=1, resume=False)
    assert (out_dir / "latest.pt").exists()
    m1 = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert m1["epochs_trained"] == 1

    # Resume tiếp lên 2 epochs
    train_bilstm_main(str(cfg_path), epochs=2, resume=True)
    m2 = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert m2["epochs_trained"] == 2
    assert [row["epoch"] for row in m2["history"]] == [1, 2]
