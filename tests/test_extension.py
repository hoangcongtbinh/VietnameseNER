import tempfile
from pathlib import Path
import torch

from src.data_loader.augmentation import (
    ORTH_FEAT_DIM,
    augment_contextual_entity_replacement,
    extract_orth_features,
    oversample_rare_sentences,
)
from src.data_loader.conll_dataset import NERDataset, build_vocabs, make_collate
from src.data_loader.embeddings import build_embedding_matrix, load_pretrained
from src.models.bilstm_crf.char_encoder import CharCNN
from src.models.bilstm_crf.model import BiLSTMCRF


def test_simple_keyed_vectors_text_loader():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "tiny.vec"
        p.write_text("2 4\nbác_sĩ 1.0 0.0 0.0 0.0\nhà_nội 0.0 1.0 0.0 0.0\n", encoding="utf-8")
        kv = load_pretrained(str(p), binary=False)
        assert kv.vector_size == 4
        assert "bác_sĩ" in kv.key_to_index
        sents = [(["Bác_sĩ", "Hà_Nội", "lạ"], ["B-JOB", "B-LOCATION", "O"])]
        wv, _, _, _ = build_vocabs(sents, lower_words=True)
        mat, stats = build_embedding_matrix(wv, kv, dim=4, seed=42)
        assert mat.shape == (len(wv), 4)
        assert stats["found"] == 2


def test_multiscale_char_cnn_shapes():
    enc = CharCNN(n_chars=50, char_dim=16, num_filters=10, kernel_sizes=[2, 3, 4])
    assert enc.out_dim == 30
    chars = torch.randint(0, 50, (2, 5, 8))
    chars[0, 4, :] = 0  # padding word
    out = enc(chars)
    assert out.shape == (2, 5, 30)
    assert torch.allclose(out[0, 4], torch.zeros(30))


def test_orth_features_and_augmentation():
    f_job = extract_orth_features("bác_sĩ")
    assert len(f_job) == ORTH_FEAT_DIM
    assert f_job[3] == 1.0 and f_job[4] == 1.0  # has_underscore & in_job_lexicon
    f_id = extract_orth_features("BN123")
    assert f_id[1] == 1.0 and f_id[2] == 1.0  # is_upper & has_digit

    sents = [
        (["Bệnh_nhân", "là", "bác_sĩ", "tại", "Hà_Nội"], ["O", "O", "B-JOB", "O", "B-LOCATION"]),
        (["Hôm_nay", "trời", "đẹp"], ["O", "O", "O"]),
    ]
    over = oversample_rare_sentences(sents, rare_tags=("JOB",), factor=2, seed=42)
    assert len(over) == 3

    rep = augment_contextual_entity_replacement(sents, target_tags=("JOB",), factor=2, seed=42)
    assert len(rep) == 3
    aug_toks, aug_tags = rep[-1]
    assert len(aug_toks) == len(aug_tags)
    assert "B-JOB" in aug_tags


def test_bilstm_crf_extension_forward_and_logit_bias():
    sents = [
        (["Bệnh_nhân", "là", "bác_sĩ", "tại", "Hà_Nội"], ["O", "O", "B-JOB", "O", "B-LOCATION"]),
        (["BN18", "nữ", "25"], ["B-PATIENT_ID", "B-GENDER", "B-AGE"]),
    ]
    wv, cv, tag2id, id2tag = build_vocabs(sents, lower_words=True)
    ds = NERDataset(sents, wv, cv, tag2id, lower_words=True, use_orth_feats=True)
    batch = make_collate()([ds[0], ds[1]])
    assert batch["orth_feats"].shape[-1] == ORTH_FEAT_DIM

    model = BiLSTMCRF(
        vocab_size=len(wv),
        num_tags=len(tag2id),
        n_chars=len(cv),
        word_dim=16,
        char_dim=8,
        char_filters=6,
        char_kernel_sizes=[2, 3, 4],
        orth_dim=ORTH_FEAT_DIM,
        hidden=16,
        num_layers=1,
        use_crf=True,
        constrain_bio=True,
        id_to_tag=id2tag,
    )
    loss = model.loss(batch)
    assert loss.ndim == 0 and loss.item() >= 0.0

    bias = torch.zeros(len(tag2id))
    bias[tag2id["B-JOB"]] = 100.0
    preds = model.predict(batch, logit_bias=bias)
    assert len(preds[0]) == 5
    assert all(p == tag2id["B-JOB"] for p in preds[0])
