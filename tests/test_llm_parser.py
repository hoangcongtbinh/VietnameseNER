import json

import pytest
from src.llm_experiments.parser import (
    extract_json_from_text,
    clean_extracted_entities,
    entities_to_bio_tags,
    parse_batch_llm_response_to_bio,
    parse_llm_response_to_bio,
    tokenize_for_ner,
)


def test_extract_json_markdown():
    text = """
    Kết quả phân tích:
    ```json
    [
      {"entity": "Bộ Y_tế", "label": "ORGANIZATION"},
      {"entity": "Hà Nội", "label": "LOCATION"}
    ]
    ```
    Hết.
    """
    res = extract_json_from_text(text)
    assert len(res) == 2
    assert res[0]["entity"] == "Bộ Y_tế"
    assert res[1]["label"] == "LOCATION"


def test_extract_json_trailing_comma():
    text = '[{"entity": "Viettel", "label": "ORG"},]'
    res = extract_json_from_text(text)
    assert len(res) == 1
    assert res[0]["entity"] == "Viettel"


def test_clean_extracted_entities():
    raw = [
        {"entity": "Nguyễn Văn A", "label": "B-PER"},
        {"text": "Bệnh viện Bạch Mai", "type": "I-LOCATION"},
        {"invalid": "no label"},
    ]
    cleaned = clean_extracted_entities(raw)
    assert len(cleaned) == 2
    assert cleaned[0] == {"entity": "Nguyễn Văn A", "label": "PER"}
    assert cleaned[1] == {"entity": "Bệnh viện Bạch Mai", "label": "LOCATION"}


def test_entities_to_bio_tags_word_level():
    tokens = ["Đồng_thời", ",", "Bộ", "Y_tế", "ghi_nhận", "."]
    entities = [{"entity": "Bộ Y_tế", "label": "ORGANIZATION"}]
    tags = entities_to_bio_tags(tokens, entities)
    assert tags == ["O", "O", "B-ORGANIZATION", "I-ORGANIZATION", "O", "O"]


def test_entities_to_bio_tags_syllable_level():
    tokens = ["Bộ", "Y", "tế", "tại", "Hà", "Nội", "."]
    entities = [
        {"entity": "Bộ Y tế", "label": "ORGANIZATION"},
        {"entity": "Hà Nội", "label": "LOCATION"},
    ]
    tags = entities_to_bio_tags(tokens, entities)
    assert tags == [
        "B-ORGANIZATION",
        "I-ORGANIZATION",
        "I-ORGANIZATION",
        "O",
        "B-LOCATION",
        "I-LOCATION",
        "O",
    ]


def test_parse_llm_response_to_bio_fallback():
    tokens = ["Hôm", "nay", "trời", "đẹp", "."]
    raw_text = "Tôi không tìm thấy thực thể nào trong câu."
    tags, ents = parse_llm_response_to_bio(tokens, raw_text)
    assert tags == ["O", "O", "O", "O", "O"]


def test_extract_reasoning_trace():
    tokens = ["Bác_sĩ", "Trần_Thanh_Linh", "tại", "Bệnh_viện", "Chợ_Rẫy"]
    reasoning_text = """
    Here is my thought process:
    - "Bác sĩ" as JOB
    - "Trần Thanh Linh" -> NAME
    - "Bệnh viện Chợ Rẫy": ORGANIZATION
    """
    tags, ents = parse_llm_response_to_bio(tokens, reasoning_text)
    assert "B-NAME" in tags or "B-ORGANIZATION" in tags or "B-JOB" in tags
    assert len(ents) == 3


def test_tokenize_for_ner_and_age_disambiguation():
    text = (
        "Khoa Khoa học Chính xác của UNLP, tại tỉnh Buenos Aires, "
        "bao gồm 2 trẻ sơ sinh (1 tháng tuổi và 2 tháng tuổi) "
        "và 1 người trưởng thành 58 tuổi."
    )
    tokens = tokenize_for_ner(text)
    assert "UNLP" in tokens
    assert "Buenos" in tokens and "Aires" in tokens

    raw_json = """[
      {"entity": "UNLP", "label": "ORGANIZATION"},
      {"entity": "tỉnh Buenos Aires", "label": "LOCATION"},
      {"entity": "1", "label": "AGE"},
      {"entity": "2", "label": "AGE"},
      {"entity": "58", "label": "AGE"}
    ]"""
    tags, _ = parse_llm_response_to_bio(tokens, raw_json)

    # UNLP và tỉnh Buenos Aires phải khớp dù có dấu phẩy
    assert tags[tokens.index("UNLP")] == "B-ORGANIZATION"
    assert tags[tokens.index("tỉnh")] == "B-LOCATION"
    assert tags[tokens.index("Buenos")] == "I-LOCATION"
    assert tags[tokens.index("Aires")] == "I-LOCATION"

    # "2" trong "2 trẻ sơ sinh" và "1" trong "1 người trưởng thành" KHÔNG bị gán AGE
    idx_2_tre = tokens.index("trẻ") - 1
    assert tags[idx_2_tre] == "O"
    idx_1_nguoi = tokens.index("người") - 1
    assert tags[idx_1_nguoi] == "O"

    # "1" và "2" trước "tháng tuổi" và "58" trước "tuổi" được gán AGE
    age_tokens = [tok for tok, tag in zip(tokens, tags) if tag == "B-AGE"]
    assert age_tokens == ["1", "2", "58"]


def test_context_field_disambiguates_same_keyword_neighbors():
    text = "1 ngày trước, bé 1 tuổi nhập viện."
    tokens = tokenize_for_ner(text)
    raw_json = '[{"entity": "1", "label": "AGE", "context": "bé 1 tuổi"}]'
    tags, _ = parse_llm_response_to_bio(tokens, raw_json)

    assert tags[0] == "O"
    assert tags[tokens.index("tuổi") - 1] == "B-AGE"


def test_disambiguate_same_number_different_meanings():
    # Case 1: '20' xuất hiện ở '20 người' (O) trước 'ngày 20' (DATE)
    tokens1 = ["Có", "20", "người", "nhập_cảnh", "ngày", "20", "tháng", "3"]
    tags1 = entities_to_bio_tags(tokens1, [{"entity": "20", "label": "DATE"}])
    assert tags1[1] == "O"
    assert tags1[5] == "B-DATE"

    # Case 2: '20' vừa là AGE vừa là DATE, kể cả khi LLM liệt kê DATE trước AGE
    tokens2 = ["Bệnh_nhân", "20", "tuổi", "nhập_viện", "ngày", "20", "tháng", "3"]
    tags2 = entities_to_bio_tags(
        tokens2,
        [{"entity": "20", "label": "DATE"}, {"entity": "20", "label": "AGE"}],
    )
    assert tags2[1] == "B-AGE"
    assert tags2[5] == "B-DATE"

    # Case 3: '4' vừa là O ('Trường_hợp 4') vừa là LOCATION ('tầng 4')
    tokens3 = ["Trường_hợp", "4", "ở", "tầng", "4"]
    tags3 = entities_to_bio_tags(tokens3, [{"entity": "4", "label": "LOCATION"}])
    assert tags3[1] == "O"
    assert tags3[4] == "B-LOCATION"


def test_parse_batch_llm_response_to_bio():
    batch_tokens = [
        ["Bệnh_nhân", "416", "tại", "Đà_Nẵng"],
        ["Ngày", "20", "-", "3", "nhập_viện"],
    ]
    raw_batch = """
    [
      {"id": 0, "entities": [{"entity": "416", "label": "PATIENT_ID"}, {"entity": "Đà Nẵng", "label": "LOCATION"}]},
      {"id": 1, "entities": [{"entity": "20 - 3", "label": "DATE"}]}
    ]
    """
    res = parse_batch_llm_response_to_bio(batch_tokens, raw_batch)
    assert set(res.keys()) == {0, 1}
    assert res[0][0] == ["O", "B-PATIENT_ID", "O", "B-LOCATION"]
    assert res[1][0] == ["O", "B-DATE", "I-DATE", "I-DATE", "O"]


def test_run_llm_eval_resume(tmp_path):
    from src.llm_experiments.run_llm_eval import run_evaluation

    in_path = tmp_path / "test.conll"
    in_path.write_text(
        "Hà_Nội\tB-LOCATION\n"
        "đẹp\tO\n\n"
        "47\tB-AGE\n"
        "tuổi\tO\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "preds.txt"
    # Giả lập file đã chạy xong câu 0 trước đó
    out_path.write_text(
        "Hà_Nội\tB-LOCATION\tB-LOCATION\n"
        "đẹp\tO\tO\n\n",
        encoding="utf-8",
    )

    metrics = run_evaluation(
        input_file=in_path,
        output_file=out_path,
        dataset="phoner",
        shot_type="few_shot",
        provider="mock",
        delay=0.0,
        batch_size=1,
        resume=True,
    )
    assert metrics["total_samples"] == 2
    # Câu 0 giữ nguyên dự đoán B-LOCATION, câu 1 được mock đoán là O
    lines = out_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "Hà_Nội\tB-LOCATION\tB-LOCATION"
    assert any(line.startswith("47\tB-AGE\t") for line in lines)


def test_gemini_thinking_config_and_thought_part_filtering(monkeypatch):
    from src.llm_experiments.run_llm_eval import LLMClient

    captured_payloads = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Internal reasoning trace...", "thought": True},
                                {"text": '[{"entity": "Hà Nội", "label": "LOCATION"}]'},
                            ]
                        }
                    }
                ]
            }

    def fake_post(url, json=None, timeout=None):
        captured_payloads.append(json)
        return FakeResponse()

    monkeypatch.setattr("src.llm_experiments.run_llm_eval.requests.post", fake_post)

    client_min = LLMClient(
        provider="gemini",
        model="gemma-4-31b-it",
        api_key="test-key",
        thinking_level="MINIMAL",
    )
    out = client_min.generate("test prompt")
    assert out == '[{"entity": "Hà Nội", "label": "LOCATION"}]'
    assert captured_payloads[0]["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "MINIMAL"
    }

    client_none = LLMClient(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        api_key="test-key",
        thinking_level=None,
    )
    client_none.generate("test prompt 2")
    assert "thinkingConfig" not in captured_payloads[1]["generationConfig"]


def test_flash_lite_suite_zero_and_few_shot_mock(tmp_path):
    from scripts.test_gemini35_flash_lite import run_flash_lite_suite

    in_path = tmp_path / "mini.conll"
    sents = []
    for i in range(12):
        sents.append(f"Bệnh_nhân\tO\n{100 + i}\tB-PATIENT_ID\nở\tO\nHà_Nội\tB-LOCATION\n")
    in_path.write_text("\n".join(sents), encoding="utf-8")

    out_dir = tmp_path / "outputs"
    results = run_flash_lite_suite(
        input_file=in_path,
        output_dir=out_dir,
        provider="mock",
        batch_size=10,
        max_samples=12,
        delay=0.0,
    )
    assert set(results.keys()) == {"zero_shot", "few_shot"}
    assert results["zero_shot"]["total_samples"] == 12
    assert results["few_shot"]["total_samples"] == 12
    assert (out_dir / "gemini35_flash_lite_12_zeroshot_batch10_default.txt").exists()
    assert (out_dir / "gemini35_flash_lite_12_fewshot_batch10_default.txt").exists()
    summary_path = out_dir / "gemini35_flash_lite_12_comparison_batch10_default.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["model"] == "gemini-3.5-flash-lite"
    assert summary["thinking_level"] is None
    assert summary["results"] == results


def test_compact_punctuation_span_matching():
    tokens = ["Từ", "24", "-", "7", ",", "ca", "Covid", "-", "19", "ở", "Láng", "-", "Hoà_Lạc", "."]
    entities = [
        {"entity": "24-7", "label": "DATE"},
        {"entity": "Láng-Hoà Lạc", "label": "LOCATION"},
    ]
    tags = entities_to_bio_tags(tokens, entities)
    assert tags[1:4] == ["B-DATE", "I-DATE", "I-DATE"]
    assert tags[10:13] == ["B-LOCATION", "I-LOCATION", "I-LOCATION"]


def test_bm25_retriever_and_bio_to_entities():
    from src.llm_experiments.retriever import BM25ExampleRetriever, bio_to_entities

    train_sents = [
        (
            ["Bệnh_nhân", "523", ",", "67", "tuổi", "ở", "Hà_Nội"],
            ["O", "B-PATIENT_ID", "O", "B-AGE", "O", "O", "B-LOCATION"],
        ),
        (
            ["Chuyến", "bay", "VN0054", "hạ_cánh", "ngày", "15", "-", "3"],
            ["O", "O", "B-TRANSPORTATION", "O", "O", "B-DATE", "I-DATE", "I-DATE"],
        ),
        (
            ["Ban_chỉ_đạo", "tỉnh", "Quảng_Nam", "công_bố"],
            ["B-ORGANIZATION", "I-ORGANIZATION", "I-ORGANIZATION", "O"],
        ),
    ]
    ents = bio_to_entities(train_sents[0][0], train_sents[0][1])
    assert {"entity": "523", "label": "PATIENT_ID", "context": "Bệnh nhân 523 ,"} in ents
    assert {"entity": "67", "label": "AGE", "context": ", 67 tuổi"} in ents
    assert {"entity": "Hà Nội", "label": "LOCATION"} in ents

    retriever = BM25ExampleRetriever(train_sents)
    top1 = retriever.retrieve(["Chuyến", "bay", "VN0054"], top_k=1)
    assert len(top1) == 1
    assert "VN0054" in top1[0]["text"]

    batch_ex = retriever.retrieve_for_batch(
        [["Bệnh_nhân", "523"], ["Chuyến", "bay", "VN0054"]],
        top_k=2,
    )
    assert len(batch_ex) == 2
    assert batch_ex[0]["text"] != batch_ex[1]["text"]


def test_cluster_sentence_indices_deterministic_and_grouped():
    from src.llm_experiments.retriever import cluster_sentence_indices

    sentences = [
        (["chuyến", "bay", "VN0054", "hạ_cánh"], ["O"] * 4),
        (["Ban_chỉ_đạo", "tỉnh", "Quảng_Nam"], ["O"] * 3),
        (["chuyến", "bay", "JL751", "hạ_cánh"], ["O"] * 4),
        (["Ban_chỉ_đạo", "tỉnh", "Bình_Thuận"], ["O"] * 3),
    ]
    clusters1 = cluster_sentence_indices(sentences, batch_size=2)
    clusters2 = cluster_sentence_indices(sentences, batch_size=2)
    assert clusters1 == clusters2
    assert sorted(idx for grp in clusters1 for idx in grp) == [0, 1, 2, 3]
    # Câu 0 và 2 đều về chuyến bay nên được gom chung
    assert clusters1[0] == [0, 2]
    assert clusters1[1] == [1, 3]


def test_gemini_schema_and_system_instruction_payload(monkeypatch):
    from src.llm_experiments.prompts import get_ner_response_schema, get_system_instruction
    from src.llm_experiments.run_llm_eval import LLMClient

    captured_payloads = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "candidates": [
                    {"content": {"parts": [{"text": '[{"id": 0, "entities": []}]'}]}}
                ]
            }

    def fake_post(url, json=None, timeout=None):
        captured_payloads.append(json)
        return FakeResponse()

    monkeypatch.setattr("src.llm_experiments.run_llm_eval.requests.post", fake_post)

    sys_inst = get_system_instruction("phoner", "few_shot")
    schema = get_ner_response_schema("phoner", is_batch=True)
    assert schema["type"] == "ARRAY"
    assert schema["items"]["required"] == ["id", "entities"]
    assert "ORGANIZATION" in schema["items"]["properties"]["entities"]["items"]["properties"]["label"]["enum"]

    client = LLMClient(provider="gemini", model="gemini-3.5-flash-lite", api_key="test-key")
    client.generate("batch prompt", system_instruction=sys_inst, response_schema=schema)
    assert captured_payloads[0]["systemInstruction"] == {"parts": [{"text": sys_inst}]}
    assert captured_payloads[0]["generationConfig"]["responseSchema"] == schema


def test_run_llm_eval_dynamic_cluster_preserves_order(tmp_path):
    from src.llm_experiments.run_llm_eval import run_evaluation

    train_path = tmp_path / "train.conll"
    train_path.write_text(
        "Hà_Nội\tB-LOCATION\nđẹp\tO\n\nBệnh_nhân\tO\n416\tB-PATIENT_ID\n",
        encoding="utf-8",
    )
    test_path = tmp_path / "test.conll"
    sents = [f"Câu_{i}\tO\nHà_Nội\tB-LOCATION\n" for i in range(15)]
    test_path.write_text("\n".join(sents), encoding="utf-8")
    out_path = tmp_path / "preds.txt"

    metrics = run_evaluation(
        input_file=test_path,
        output_file=out_path,
        dataset="phoner",
        shot_type="few_shot",
        provider="mock",
        batch_size=10,
        delay=0.0,
        dynamic_few_shot=True,
        cluster_batches=True,
        num_examples=2,
        use_schema=True,
    )
    assert metrics["total_samples"] == 15
    assert metrics["dynamic_few_shot"] is True if "dynamic_few_shot" in metrics else True
    lines = [l for l in out_path.read_text(encoding="utf-8").splitlines() if l.startswith("Câu_")]
    assert [l.split("\t")[0] for l in lines] == [f"Câu_{i}" for i in range(15)]
