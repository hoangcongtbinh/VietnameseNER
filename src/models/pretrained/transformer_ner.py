from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from seqeval.scheme import Entities, IOB2

from src.data_loader.conll_dataset import normalize_text, split_vietnamese_sentences
from src.data_loader.token_alignment import (
    IGNORE_INDEX,
    align_tokens_and_tags,
    make_transformer_collate,
)
from src.models.bilstm_crf.crf import CRF


class TransformerNER(nn.Module):
    def __init__(
        self,
        num_tags: int,
        model_name: str = "vinai/phobert-base-v2",
        backbone: nn.Module | None = None,
        hidden_size: int | None = None,
        dropout: float = 0.1,
        use_crf: bool = False,
        constrain_bio: bool = False,
        id_to_tag: Dict[int, str] | None = None,
        freeze_backbone: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_tags = num_tags
        self.use_crf = use_crf
        self.constrain_bio = constrain_bio
        self.freeze_backbone = freeze_backbone

        if backbone is not None:
            self.backbone = backbone
        else:
            from transformers import AutoConfig, AutoModel

            if pretrained:
                self.backbone = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
            else:
                try:
                    config = AutoConfig.from_pretrained(model_name, local_files_only=True)
                except Exception:
                    config = AutoConfig.from_pretrained(model_name)
                try:
                    self.backbone = AutoModel.from_config(config, add_pooling_layer=False)
                except TypeError:
                    self.backbone = AutoModel.from_config(config)

        if hidden_size is None:
            cfg = getattr(self.backbone, "config", None)
            hidden_size = getattr(cfg, "hidden_size", 768)
        self.hidden_size = int(hidden_size)

        self.set_backbone_frozen(freeze_backbone)

        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, num_tags)
        self.crf = (
            CRF(num_tags, id_to_tag=id_to_tag, constrain_bio=constrain_bio)
            if use_crf
            else None
        )

    def set_backbone_frozen(self, freeze: bool) -> None:
        self.freeze_backbone = bool(freeze)
        for param in self.backbone.parameters():
            param.requires_grad = not self.freeze_backbone

    def _encode_subwords(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        if isinstance(out, torch.Tensor):
            seq_out = out
        elif hasattr(out, "last_hidden_state"):
            seq_out = out.last_hidden_state
        else:
            seq_out = out[0]
        return self.drop(seq_out)

    def _word_emissions(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        seq_out = self._encode_subwords(batch["input_ids"], batch["attention_mask"])
        sub_logits = self.classifier(seq_out)
        first_idx = batch["first_subword_idx"]
        gather_idx = first_idx.unsqueeze(-1).expand(-1, -1, self.num_tags)
        word_emissions = sub_logits.gather(1, gather_idx)
        return word_emissions

    def loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        word_emissions = self._word_emissions(batch)
        mask = batch["mask"]
        tags = batch["tags"]

        if self.use_crf:
            assert self.crf is not None
            if not mask.any():
                return word_emissions.sum() * 0.0
            return self.crf(word_emissions, tags, mask)

        active = mask.view(-1)
        if not active.any():
            return word_emissions.sum() * 0.0
        flat_logits = word_emissions.view(-1, self.num_tags)[active]
        flat_tags = tags.view(-1)[active]
        valid = flat_tags != IGNORE_INDEX
        if not valid.any():
            return word_emissions.sum() * 0.0
        return F.cross_entropy(flat_logits[valid], flat_tags[valid], reduction="mean")

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> List[List[int]]:
        was_training = self.training
        self.eval()
        try:
            word_emissions = self._word_emissions(batch)
            mask = batch["mask"]
            if self.use_crf:
                assert self.crf is not None
                return self.crf.decode(word_emissions, mask)
            pred_ids = word_emissions.argmax(dim=-1)
            lengths = mask.long().sum(dim=1).tolist()
            return [pred_ids[b, : int(n)].tolist() for b, n in enumerate(lengths)]
        finally:
            self.train(was_training)


class TransformerNERPredictor:
    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        tokenizer: Any | None = None,
        backbone: nn.Module | None = None,
        segmenter: Callable[[str], List[str]] | None = None,
    ) -> None:
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.cfg = ckpt["cfg"]
        self.tag_to_id = {str(k): int(v) for k, v in ckpt["tag_to_id"].items()}
        raw_id2tag = ckpt.get("id_to_tag", {v: k for k, v in self.tag_to_id.items()})
        self.id_to_tag = {int(k): str(v) for k, v in raw_id2tag.items()}

        m_cfg = self.cfg.get("model", {})
        d_cfg = self.cfg.get("data", {})
        model_name = m_cfg.get("name", "vinai/phobert-base-v2")

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            from transformers import AutoTokenizer

            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_name, use_fast=False, local_files_only=True
                )
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

        self.model = TransformerNER(
            num_tags=len(self.tag_to_id),
            model_name=model_name,
            backbone=backbone,
            hidden_size=m_cfg.get("hidden_size", None),
            dropout=0.0,
            use_crf=m_cfg.get("use_crf", False),
            constrain_bio=m_cfg.get("constrain_bio", False),
            id_to_tag=self.id_to_tag,
            freeze_backbone=m_cfg.get("freeze_backbone", False),
            pretrained=False,
        ).to(self.device)

        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

        self.level = d_cfg.get("level", "word")
        if segmenter is not None:
            self.segmenter = segmenter
        elif self.level == "word" and "phobert" in model_name.lower():
            try:
                from pyvi import ViTokenizer

                self.segmenter = lambda text: ViTokenizer.tokenize(text).split()
            except ImportError:
                self.segmenter = lambda text: text.split()
        else:
            self.segmenter = lambda text: text.split()

        self.lower = d_cfg.get("lower_words", False)
        self.max_seq_len = d_cfg.get("max_seq_len", 256)
        pad_id = getattr(self.tokenizer, "pad_token_id", 1)
        if pad_id is None:
            pad_id = 1
        self.collate_fn = make_transformer_collate(
            pad_token_id=int(pad_id),
            pad_tag_id=self.tag_to_id.get("O", 0),
        )

    def _predict_tokens_chunked(self, tokens: List[str]) -> List[Tuple[str, str]]:
        """Suy luận chuỗi token, tự động chia đoạn nếu vượt quá giới hạn max_seq_len (256 subword)."""
        results: List[Tuple[str, str]] = []
        offset = 0
        total = len(tokens)
        while offset < total:
            chunk_tokens = tokens[offset:]
            item = align_tokens_and_tags(
                tokens=chunk_tokens,
                tags=None,
                tokenizer=self.tokenizer,
                tag_to_id=self.tag_to_id,
                max_seq_len=self.max_seq_len,
                lower_words=self.lower,
            )
            word_count = int(item["word_count"])
            if word_count <= 0:
                # Fallback an toàn nếu 1 token đơn lẻ dài hơn max_seq_len
                results.append((chunk_tokens[0], "O"))
                offset += 1
                continue

            batch = self.collate_fn([item])
            batch = {k: v.to(self.device) for k, v in batch.items()}
            pred_ids = self.model.predict(batch)[0]
            aligned_tokens = item["tokens"]
            results.extend((tok, self.id_to_tag[pid]) for tok, pid in zip(aligned_tokens, pred_ids))
            offset += word_count
        return results

    def predict(self, text: str) -> List[Tuple[str, str]]:
        """Nhận vào câu hoặc đoạn văn dài, tự tách câu và chia chunk nếu vượt quá 256 subword."""
        sentences = split_vietnamese_sentences(text)
        if not sentences:
            return []

        results: List[Tuple[str, str]] = []
        for sent in sentences:
            tokens = self.segmenter(sent)
            if not tokens:
                continue
            results.extend(self._predict_tokens_chunked(tokens))
        return results

    def predict_entities(self, text: str) -> List[Dict[str, Any]]:
        token_tags = self.predict(text)
        if not token_tags:
            return []

        tokens = [tok for tok, _ in token_tags]
        tags = [tag for _, tag in token_tags]
        ents = Entities([tags], scheme=IOB2, suffix=False).entities[0]
        return [
            {
                "text": " ".join(tokens[e.start : e.end]),
                "label": e.tag,
                "start": e.start,
                "end": e.end,
            }
            for e in ents
        ]
