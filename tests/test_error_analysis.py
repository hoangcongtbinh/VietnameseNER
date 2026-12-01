import pytest

from src.llm_experiments.error_analysis import (
    analyze_span_errors,
    build_sentence_error_records,
    compute_per_label_metrics,
    compute_token_confusion_matrix,
)


def test_span_error_taxonomy_conservation_and_categories():
    # Câu 1:
    # - Exact match: "Bệnh_viện Chợ_Rẫy" (ORGANIZATION)
    # - Boundary error (shorter): gold "Đại_học Quốc_gia Hà_Nội" (ORG) vs pred "Đại_học Quốc_gia" (ORG)
    # - Type error: gold "Hà_Nội" (LOCATION) vs pred "Hà_Nội" (ORGANIZATION)
    # - False negative (omission): gold "24 - 7" (DATE) vs pred O
    # - False positive (hallucination): gold O vs pred "xe_máy" (TRANSPORTATION)
    sent1 = [
        ("Bệnh_viện", "B-ORGANIZATION", "B-ORGANIZATION"),
        ("Chợ_Rẫy", "I-ORGANIZATION", "I-ORGANIZATION"),
        ("và", "O", "O"),
        ("Đại_học", "B-ORGANIZATION", "B-ORGANIZATION"),
        ("Quốc_gia", "I-ORGANIZATION", "I-ORGANIZATION"),
        ("Hà_Nội", "I-ORGANIZATION", "O"),
        ("tại", "O", "O"),
        ("Hà_Nội", "B-LOCATION", "B-ORGANIZATION"),
        ("ngày", "O", "O"),
        ("24", "B-DATE", "O"),
        ("-", "I-DATE", "O"),
        ("7", "I-DATE", "O"),
        ("bằng", "O", "O"),
        ("xe_máy", "O", "B-TRANSPORTATION"),
    ]

    # Câu 2: Boundary + Type error (giao nhau nhưng khác cả nhãn lẫn ranh giới)
    sent2 = [
        ("Bác_sĩ", "O", "O"),
        ("Nguyễn", "B-NAME", "B-JOB"),
        ("Văn_A", "I-NAME", "O"),
    ]

    preds = [sent1, sent2]
    res = analyze_span_errors(preds)
    c = res["counts"]

    assert c["total_gold"] == 5
    assert c["total_pred"] == 5
    assert c["exact_match"] == 1
    assert c["boundary_error"] == 1
    assert c["type_error"] == 1
    assert c["boundary_and_type_error"] == 1
    assert c["false_negative_omission"] == 1
    assert c["false_positive_hallucination"] == 1

    # Bảo toàn số lượng
    assert (
        c["exact_match"]
        + c["boundary_error"]
        + c["type_error"]
        + c["boundary_and_type_error"]
        + c["false_negative_omission"]
        == c["total_gold"]
    )
    assert (
        c["exact_match"]
        + c["boundary_error"]
        + c["type_error"]
        + c["boundary_and_type_error"]
        + c["false_positive_hallucination"]
        == c["total_pred"]
    )

    assert res["boundary_subtypes"]["shorter"] == 1
    assert res["type_confusions"][0]["gold"] == "LOCATION"
    assert res["type_confusions"][0]["pred"] == "ORGANIZATION"


def test_per_label_metrics_basic():
    sent = [
        ("H.T.P", "B-NAME", "B-NAME"),
        ("47", "B-AGE", "B-AGE"),
        ("tuổi", "O", "O"),
        ("24", "B-DATE", "O"),
    ]
    lm = compute_per_label_metrics([sent])
    assert lm["per_label"]["NAME"]["f1"] == pytest.approx(1.0)
    assert lm["per_label"]["AGE"]["f1"] == pytest.approx(1.0)
    assert lm["per_label"]["DATE"]["fn"] == 1
    assert lm["per_label"]["DATE"]["f1"] == pytest.approx(0.0)
    assert lm["micro"]["tp"] == 2
    assert lm["micro"]["fn"] == 1
    assert lm["micro"]["fp"] == 0


def test_build_sentence_error_records_and_confusion_matrix():
    good_sent = [("Hà_Nội", "B-LOCATION", "B-LOCATION"), ("đẹp", "O", "O")]
    bad_sent = [("Bạch_Mai", "B-ORGANIZATION", "B-LOCATION")]

    records = build_sentence_error_records([good_sent, bad_sent])
    assert len(records) == 2
    assert records[0]["status"] == "good"
    assert records[0]["error_types"] == []
    assert records[0]["gold_entities"][0]["label"] == "LOCATION"
    assert records[1]["status"] == "bad"
    assert records[1]["error_types"] == ["type_error"]
    assert records[1]["gold_bio"] == ["B-ORGANIZATION"]
    assert records[1]["pred_bio"] == ["B-LOCATION"]

    cm = compute_token_confusion_matrix([good_sent, bad_sent])
    assert cm["labels"] == ["LOCATION", "ORGANIZATION", "O"]
    loc_i = cm["labels"].index("LOCATION")
    org_i = cm["labels"].index("ORGANIZATION")
    o_i = cm["labels"].index("O")
    assert cm["matrix"][loc_i][loc_i] == 1
    assert cm["matrix"][org_i][loc_i] == 1
    assert cm["matrix"][o_i][o_i] == 1
