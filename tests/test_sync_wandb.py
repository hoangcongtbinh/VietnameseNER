from scripts.sync_wandb import normalize_run_name, sync_checkpoint_run


def test_normalize_run_name_matches_hyphenated_and_underscored_names():
    assert normalize_run_name(" PhoBERT-Word-CRF ") == "phobert_word_crf"


def test_sync_checkpoint_run_skips_existing_name_variants(tmp_path, capsys):
    metrics_path = tmp_path / "phobert-word-crf" / "metrics.json"

    run_name = sync_checkpoint_run(
        metrics_path=metrics_path,
        project="vietnamese-ner",
        entity="example",
        dry_run=False,
        existing_names={"phobert_word_crf"},
    )

    assert run_name == "phobert-word-crf"
    assert "already exists" in capsys.readouterr().out
