from types import SimpleNamespace
import pytest
import torch
import torch.nn as nn
import yaml

from scripts.evaluate_all import collect_experiment_results, format_markdown_table
from scripts.train_phobert import main as train_transformer_main
from src.data_loader.token_alignment import (
    IGNORE_INDEX,
    TransformerNERDataset,
    align_tokens_and_tags,
    make_transformer_collate,
)
from src.evaluation.metrics import compute_span_metrics
from src.models.pretrained import TransformerNER, TransformerNERPredictor


class DummySubwordTokenizer:
    def __init__(self) -> None:
        self.bos_token_id = 0
        self.pad_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        self.mapping = {
            "Nguyễn_Văn_A": [10, 11, 12],
            "làm_việc": [13, 14],
            "tại": [15],
            "Hà_Nội": [16, 17],
            "Bệnh_viện": [18, 19],
            "Chợ_Rẫy": [20, 21],
            "ở": [22],
            "TP_HCM": [23, 24, 25],
        }

    def encode(self, text: str, add_special_tokens: bool = False):
        return list(self.mapping.get(text, [self.unk_token_id]))


class DummyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.emb = nn.Embedding(vocab_size, hidden_size, padding_idx=1)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        x = torch.tanh(self.proj(self.emb(input_ids)))
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        return SimpleNamespace(last_hidden_state=x)


def test_align_tokens_and_tags_subword_expansion():
    tok = DummySubwordTokenizer()
    tag2id = {"O": 0, "B-PER": 1, "B-LOC": 2}
    tokens = ["Nguyễn_Văn_A", "làm_việc", "tại", "Hà_Nội"]
    tags = ["B-PER", "O", "O", "B-LOC"]

    res = align_tokens_and_tags(tokens, tags, tok, tag2id, max_seq_len=32)

    assert res["input_ids"] == [0, 10, 11, 12, 13, 14, 15, 16, 17, 2]
    assert res["first_subword_indices"] == [1, 4, 6, 7]
    assert res["word_tags"] == [1, 0, 0, 2]
    assert res["word_count"] == 4
    assert res["labels"] == [
        IGNORE_INDEX,
        1,
        IGNORE_INDEX,
        IGNORE_INDEX,
        0,
        IGNORE_INDEX,
        0,
        2,
        IGNORE_INDEX,
        IGNORE_INDEX,
    ]


def test_align_tokens_and_tags_truncation():
    tok = DummySubwordTokenizer()
    tag2id = {"O": 0, "B-PER": 1, "B-LOC": 2}
    tokens = ["Nguyễn_Văn_A", "làm_việc", "tại", "Hà_Nội"]
    tags = ["B-PER", "O", "O", "B-LOC"]

    res = align_tokens_and_tags(tokens, tags, tok, tag2id, max_seq_len=6)
    assert len(res["input_ids"]) <= 6
    assert res["input_ids"][0] == 0
    assert res["input_ids"][-1] == 2
    assert res["word_count"] == 2
    assert res["tokens"] == ["Nguyễn_Văn_A", "làm_việc"]


def test_transformer_ner_linear_and_crf_and_freeze():
    torch.manual_seed(42)
    tok = DummySubwordTokenizer()
    tag2id = {"O": 0, "B-PER": 1, "I-PER": 2, "B-LOC": 3, "I-LOC": 4}
    id2tag = {v: k for k, v in tag2id.items()}
    sents = [
        (["Nguyễn_Văn_A", "làm_việc", "tại", "Hà_Nội"], ["B-PER", "O", "O", "B-LOC"]),
        (["Bệnh_viện", "Chợ_Rẫy", "ở", "TP_HCM"], ["B-LOC", "I-LOC", "O", "B-LOC"]),
    ]

    ds = TransformerNERDataset(sents, tok, tag2id, max_seq_len=32)
    collate = make_transformer_collate(pad_token_id=1, pad_tag_id=0)
    batch = collate([ds[0], ds[1]])

    for use_crf in (False, True):
        backbone = DummyBackbone(vocab_size=64, hidden_size=32)
        model = TransformerNER(
            num_tags=len(tag2id),
            backbone=backbone,
            hidden_size=32,
            dropout=0.0,
            use_crf=use_crf,
            constrain_bio=use_crf,
            id_to_tag=id2tag,
            freeze_backbone=False,
        )
        model.train()
        preds = model.predict(batch)
        assert model.training is True
        assert [len(p) for p in preds] == [4, 4]

        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        init_loss = model.loss(batch).item()
        for _ in range(40):
            opt.zero_grad()
            loss = model.loss(batch)
            loss.backward()
            opt.step()
        final_loss = model.loss(batch).item()
        assert final_loss < init_loss * 0.2
        assert model.predict(batch) == [
            batch["tags"][0, :4].tolist(),
            batch["tags"][1, :4].tolist(),
        ]

    frozen_model = TransformerNER(
        num_tags=len(tag2id),
        backbone=DummyBackbone(),
        hidden_size=32,
        freeze_backbone=True,
    )
    assert all(not p.requires_grad for p in frozen_model.backbone.parameters())
    assert all(p.requires_grad for p in frozen_model.classifier.parameters())


def test_transformer_predictor_and_end_to_end_pipeline(tmp_path):
    train_path = tmp_path / "train.conll"
    dev_path = tmp_path / "dev.conll"
    test_path = tmp_path / "test.conll"

    sample_conll = (
        "Nguyễn_Văn_A B-PER\n"
        "làm_việc O\n"
        "tại O\n"
        "Hà_Nội B-LOC\n\n"
        "Bệnh_viện B-ORG\n"
        "Chợ_Rẫy I-ORG\n"
        "ở O\n"
        "TP_HCM B-LOC\n"
    )
    for p in (train_path, dev_path, test_path):
        p.write_text(sample_conll, encoding="utf-8")

    out_dir = tmp_path / "checkpoints" / "phobert_test"
    cfg = {
        "data": {
            "train": str(train_path),
            "dev": str(dev_path),
            "test": str(test_path),
            "level": "word",
            "lower_words": False,
            "max_seq_len": 32,
        },
        "model": {
            "name": "dummy-phobert",
            "hidden_size": 32,
            "dropout": 0.0,
            "use_crf": True,
            "constrain_bio": True,
            "freeze_backbone": False,
        },
        "train": {
            "epochs": 2,
            "batch_size": 2,
            "grad_accum_steps": 1,
            "lr": 0.01,
            "head_lr": 0.02,
            "weight_decay": 0.0,
            "warmup_ratio": 0.0,
            "clip": 1.0,
            "patience": 2,
            "seed": 42,
            "use_wandb": False,
            "out_dir": str(out_dir),
        },
    }
    cfg_path = tmp_path / "phobert.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    tok = DummySubwordTokenizer()
    backbone = DummyBackbone(vocab_size=64, hidden_size=32)

    metrics_payload = train_transformer_main(
        str(cfg_path),
        lr=0.005,
        head_lr=0.015,
        dropout=0.0,
        batch_size=2,
        tokenizer=tok,
        backbone=backbone,
    )
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "test_pred.tsv").exists()
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "sentence_predictions.json").exists()
    assert "test_macro_f1" in metrics_payload
    assert "per_entity" in metrics_payload
    assert "in_vocab_f1" in metrics_payload
    assert "oov_f1" in metrics_payload
    assert "error_counts" in metrics_payload
    assert metrics_payload["cfg"]["train"]["lr"] == pytest.approx(0.005)
    assert metrics_payload["cfg"]["train"]["head_lr"] == pytest.approx(0.015)
    assert metrics_payload["cfg"]["model"]["dropout"] == pytest.approx(0.0)
    assert metrics_payload["cfg"]["train"]["batch_size"] == 2
    assert "val_loss" in metrics_payload["history"][0]
    assert "dev_precision" in metrics_payload["history"][0]
    assert "dev_recall" in metrics_payload["history"][0]

    predictor = TransformerNERPredictor(
        out_dir / "best.pt",
        device="cpu",
        tokenizer=tok,
        backbone=DummyBackbone(vocab_size=64, hidden_size=32),
        segmenter=lambda s: s.split(),
    )
    pred_pairs = predictor.predict("Nguyễn_Văn_A làm_việc tại Hà_Nội")
    assert len(pred_pairs) == 4
    ents = predictor.predict_entities("Nguyễn_Văn_A làm_việc tại Hà_Nội")
    assert isinstance(ents, list)
    assert predictor.predict("   ") == []
    assert predictor.predict_entities("   ") == []

    results = collect_experiment_results(tmp_path / "checkpoints", train_path)
    assert len(results) == 1
    assert results[0]["model"] == "phobert_test"
    md = format_markdown_table(results)
    assert "phobert_test" in md

    span_m = compute_span_metrics([["B-PER", "O", "B-LOC"]], [["B-PER", "O", "O"]])
    assert "macro_f1" in span_m
    assert "PER" in span_m["per_entity"]
    assert "LOC" in span_m["per_entity"]
