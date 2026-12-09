"""Unit & integration tests for Pure-CPU KoELECTRA ONNX NER (Phase 2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.orchestrator.pipeline import LocalPIIPipeline
from detectors.ner.koelectra_ner import KoElectraONNXNER

ROOT = Path(__file__).resolve().parents[1]
NER_MODEL = ROOT / "models" / "ner" / "koelectra_small_int8.onnx"
NER_TOK = ROOT / "models" / "ner" / "tokenizer.json"
NER_LBL = ROOT / "models" / "ner" / "label_map.json"


@pytest.mark.skipif(not (NER_MODEL.is_file() and NER_TOK.is_file()), reason="NER ONNX model not staged yet")
def test_ner_cpu_only_and_unlabeled_freetext() -> None:
    ner = KoElectraONNXNER(
        model_path=NER_MODEL,
        tokenizer_path=NER_TOK,
        label_map_path=NER_LBL if NER_LBL.is_file() else None,
        num_threads=4,
    )
    assert ner.session.get_providers() == ["CPUExecutionProvider"]

    sample = "어제 오후 회의에서 박지훈이 서초동 래미안 102동 504호로 서류를 전달하고 한빛솔루션 측에 보고했다."
    hits = ner.predict(sample)
    by_type = {}
    for h in hits:
        by_type.setdefault(h.entity_type, []).append(sample[h.start: h.end])

    assert any("박지훈" in s for s in by_type.get("PERSON", [])), f"Missed unlabeled PERSON: {hits}"
    assert any("504호" in s or "서초동" in s for s in by_type.get("ADDRESS", [])), f"Missed unlabeled ADDRESS: {hits}"


@pytest.mark.skipif(not (NER_MODEL.is_file() and NER_TOK.is_file()), reason="NER ONNX model not staged yet")
def test_ner_preserves_3char_names_ending_in_josa_chars() -> None:
    ner = KoElectraONNXNER(
        model_path=NER_MODEL,
        tokenizer_path=NER_TOK,
        label_map_path=NER_LBL if NER_LBL.is_file() else None,
        num_threads=4,
    )
    sample = "어제 회의에서 김지은이 발표를 마치고 박하은에게 자료를 넘겼다."
    hits = ner.predict(sample)
    persons = [sample[h.start: h.end] for h in hits if h.entity_type == "PERSON"]
    assert "김지은" in persons, f"Expected intact '김지은', got {persons}"
    assert "박하은" in persons, f"Expected intact '박하은', got {persons}"


@pytest.mark.skipif(not (NER_MODEL.is_file() and NER_TOK.is_file()), reason="NER ONNX model not staged yet")
def test_ner_sliding_window_long_document() -> None:
    ner = KoElectraONNXNER(
        model_path=NER_MODEL,
        tokenizer_path=NER_TOK,
        label_map_path=NER_LBL if NER_LBL.is_file() else None,
        num_threads=4,
    )
    filler = "정기 점검 절차와 일반 운영 지침에 따라 모든 시스템 로그를 주기적으로 백업합니다. " * 25
    long_text = filler + "최종 승인자는 최민준이며 반송지는 역삼동 현대아이파크 301호입니다."
    hits = ner.predict(long_text)
    persons = [long_text[h.start: h.end] for h in hits if h.entity_type == "PERSON"]
    assert any("최민준" in p for p in persons), f"Sliding window missed tail PERSON: {persons}"


@pytest.mark.skipif(not (NER_MODEL.is_file() and NER_TOK.is_file()), reason="NER ONNX model not staged yet")
def test_ner_onnx_padding_invariance() -> None:
    import numpy as np
    from detectors.ner.koelectra_ner import _softmax_2d

    ner = KoElectraONNXNER(
        model_path=NER_MODEL,
        tokenizer_path=NER_TOK,
        label_map_path=NER_LBL if NER_LBL.is_file() else None,
        num_threads=4,
    )
    short_txt = "박지훈이 어제 보고서를 전달했다."
    long_txt = "어제 오후 회의에서 김철수 과장과 이영희 부장이 서울특별시 강남구 테헤란로 152 파이낸스센터 12층에서 합동 검수를 완료했다."
    s_ids = [ner.cls_id] + ner.tokenizer.encode(short_txt, add_special_tokens=False).ids + [ner.sep_id]
    l_ids = [ner.cls_id] + ner.tokenizer.encode(long_txt, add_special_tokens=False).ids + [ner.sep_id]

    log_single = ner._run_windows_batch([s_ids])[0]
    log_padded = ner._run_windows_batch([s_ids, l_ids])[0]
    # Dynamic INT8 shares per-tensor activation scales across batch items (~0.1 logit noise),
    # while eager attention_mask preserves exact argmax & tight softmax probability invariance.
    assert np.array_equal(log_single.argmax(-1), log_padded.argmax(-1)), "Padding altered INT8 NER argmax!"
    prob_diff = float(np.max(np.abs(_softmax_2d(log_single) - _softmax_2d(log_padded))))
    assert prob_diff < 0.05, f"Padding softmax drift too high in ONNX NER: {prob_diff}"


@pytest.mark.skipif(not (NER_MODEL.is_file() and NER_TOK.is_file()), reason="NER ONNX model not staged yet")
def test_ner_hard_negatives_and_pipeline_integration() -> None:
    from core.document_ir.models import DocumentIR, TextSegment
    from parsers.normalizer import normalize_text_with_intervals

    pipe = LocalPIIPipeline(
        ROOT,
        enable_ocr=False,
        enable_yunet=False,
        enable_barcode=False,
        enable_e5=True,
        enable_ner=True,
        enable_track_b=False,
    )
    assert pipe.ner is not None

    # Hard negative: surname-starting common nouns + broad region
    hn = "오늘 구내식당 메뉴는 김치찌개와 김밥이며 최종 검토 보고서를 서울 강남구 본사로 보냈다."
    seg = normalize_text_with_intervals(hn, segment_id="s1", source_id="src1", source_type="PDF_TEXT", page=1)
    ir = DocumentIR(
        file_id="test_hn",
        source_format="PDF",
        input_sha256="0" * 64,
        page_count=1,
        segments=[seg],
    )
    cands = pipe.detect_nlp_on_ir(ir, policy_profile="STANDARD")
    redacted_persons = [c for c in cands if c.entity_type == "PERSON" and c.decision == "REDACT"]
    assert not redacted_persons, f"False PERSON redaction on hard negative: {redacted_persons}"

    # Structural sanity: clean URL must never become EMAIL, non-surname health term must not auto-redact PERSON
    for txt in (
        "https://docs.example.org/manual/v1/5",
        "올바른 스트레칭 방법과 직장인 거북목 예방을 위한 의자 높이 조절 건강 운동 가이드입니다.",
        "근무처: 다온에너지솔루션, 직급: 팀장",
    ):
        s2 = normalize_text_with_intervals(txt, segment_id="s2", source_id="src2", source_type="PDF_TEXT", page=1)
        ir2 = DocumentIR(file_id="t2", source_format="PDF", input_sha256="0" * 64, page_count=1, segments=[s2])
        c2 = pipe.detect_nlp_on_ir(ir2, policy_profile="STANDARD")
        assert not any(c.entity_type == "EMAIL" and c.decision in ("REDACT", "REVIEW") for c in c2), f"False EMAIL: {c2}"
        assert not any(c.entity_type == "PERSON" and c.decision == "REDACT" for c in c2), f"False PERSON: {c2}"


@pytest.mark.skipif(not (NER_MODEL.is_file() and NER_TOK.is_file()), reason="NER ONNX model not staged yet")
def test_ner_colloquial_particles_honorifics_and_org_merge() -> None:
    ner = KoElectraONNXNER(
        model_path=NER_MODEL,
        tokenizer_path=NER_TOK,
        label_map_path=NER_LBL if NER_LBL.is_file() else None,
        num_threads=4,
    )
    cases = [
        ("어제 지유랑 카페에서 만났어.", "지유"),
        ("서류를 서준한테 바로 전달해 줘.", "서준"),
        ("서준이한테 물어보고 민수한테서 연락 받으면 알려줘.", "서준"),
        ("민수한테서 연락이 왔고 지유야 내일 보자.", "민수"),
        ("박지훈님이 확인했고 김지은씨가 보냈다.", "박지훈"),
        ("이민수과장이 승인했고 남궁민수한테 전달했다.", "이민수"),
        ("이민수과장이 승인했고 남궁민수한테 전달했다.", "남궁민수"),
    ]
    for sent, expected_name in cases:
        hits = ner.predict(sent)
        persons = [sent[h.start: h.end] for h in hits if h.entity_type == "PERSON"]
        assert expected_name in persons, f"Missed {expected_name!r} in {sent!r}; got {persons}"

    org_sent = "근무처: 다온에너지솔루션, 직급: 팀장"
    org_hits = ner.predict(org_sent)
    assert not any(h.entity_type == "PERSON" for h in org_hits), f"False PERSON in ORG compound: {org_hits}"
    orgs = [org_sent[h.start: h.end] for h in org_hits if h.entity_type == "ORG"]
    assert "다온에너지솔루션" in orgs, f"Expected merged full ORG '다온에너지솔루션', got {orgs}"


def test_missing_model_warning_and_cli_direct_invocation(tmp_path: Path) -> None:
    import shutil
    import subprocess
    import sys

    # Empty project root with only configs/ -> missing NER & D-FINE must warn (never silent)
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    with pytest.warns(RuntimeWarning, match="missing enabled model files"):
        pipe = LocalPIIPipeline(
            tmp_path,
            enable_ocr=False,
            enable_yunet=False,
            enable_barcode=False,
            enable_dfine=True,
            enable_e5=False,
            enable_ner=True,
        )
    assert len(pipe.missing_models) == 2
    assert any("KoELECTRA NER" in m for m in pipe.missing_models)
    assert any("D-FINE-N" in m for m in pipe.missing_models)

    with pytest.raises(FileNotFoundError, match="KoELECTRA NER"):
        LocalPIIPipeline(
            tmp_path,
            enable_ocr=False,
            enable_yunet=False,
            enable_barcode=False,
            enable_dfine=False,
            enable_e5=False,
            enable_ner=True,
            require_enabled_models=True,
        )

    # Direct `python apps/cli/main.py --help` must succeed without ModuleNotFoundError
    proc = subprocess.run(
        [sys.executable, str(ROOT / "apps" / "cli" / "main.py"), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Direct CLI invocation failed: {proc.stderr}"
    assert "--require-models" in proc.stdout
