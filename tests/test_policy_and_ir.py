"""Unit tests for Policy Engine (ContextEvidence, Fail-Closed invariants) and Interval IR."""

from __future__ import annotations

import math
from pathlib import Path

from core.document_ir.models import GeometryStore, PIICandidate
from core.policy.engine import (
    ContextEvidence,
    PolicyConfig,
    decide_candidate,
    merge_overlapping_candidates,
)

ROOT = Path(__file__).resolve().parents[1]


def _cfg() -> PolicyConfig:
    return PolicyConfig(ROOT / "configs" / "policies.yaml", ROOT / "configs" / "thresholds.yaml")


def test_decide_candidate_blocks_on_nan_or_error() -> None:
    cfg = _cfg()
    cand = PIICandidate(entity_type="BANK_ACCOUNT", risk_tier="TIER_2", confidence=0.6, detectors=["REGEX"])
    assert decide_candidate(cand, ContextEvidence(pos_score=math.nan, neg_score=0.2, mode="DUAL_ANCHOR"), cfg) == "BLOCK"
    cand_err = cand.model_copy(update={"inference_error": True})
    assert decide_candidate(cand_err, ContextEvidence(pos_score=0.9, neg_score=0.1, mode="DUAL_ANCHOR"), cfg) == "BLOCK"


def test_tier1_ocr_fallback_can_never_be_ignored() -> None:
    cfg = _cfg()
    cand = PIICandidate(
        entity_type="RRN",
        risk_tier="TIER_1",
        confidence=0.60,
        detectors=["REGEX", "OCR_DATE_FALLBACK"],
        is_ocr_fallback_only=True,
        eligible_for_ignore=True,  # Must be forced False by TIER_1 invariant
    )
    ev = ContextEvidence(pos_score=0.10, neg_score=0.99, mode="DUAL_ANCHOR")
    assert decide_candidate(cand, ev, cfg, mode="STANDARD") == "REVIEW"
    assert decide_candidate(cand, ev, cfg, mode="STRICT") == "REDACT"


def test_classifier_and_dual_anchor_modes_both_supported() -> None:
    cfg = _cfg()
    cand = PIICandidate(
        entity_type="BANK_ACCOUNT",
        risk_tier="TIER_2",
        confidence=0.55,
        detectors=["REGEX"],
        eligible_for_ignore=True,
    )
    assert decide_candidate(cand, ContextEvidence(pos_score=0.88, neg_score=0.60, mode="DUAL_ANCHOR"), cfg) == "REDACT"
    assert decide_candidate(cand, ContextEvidence(pos_score=0.50, neg_score=0.88, mode="DUAL_ANCHOR"), cfg) == "IGNORE"
    assert decide_candidate(cand, ContextEvidence(pos_score=0.90, mode="CLASSIFIER"), cfg) == "REDACT"
    assert decide_candidate(cand, ContextEvidence(pos_score=0.10, mode="CLASSIFIER"), cfg) == "IGNORE"


def test_intra_tier2_merge_phone_beats_bank_account() -> None:
    cfg = _cfg()
    c_phone = PIICandidate(
        entity_type="PHONE", risk_tier="TIER_2", segment_id="s1", norm_start=0, norm_end=13,
        confidence=0.92, detectors=["REGEX"], hard_positive=True
    )
    c_acct = PIICandidate(
        entity_type="BANK_ACCOUNT", risk_tier="TIER_2", segment_id="s1", norm_start=0, norm_end=13,
        confidence=0.55, detectors=["REGEX", "SEP"]
    )
    merged = merge_overlapping_candidates([c_acct, c_phone], cfg)
    assert len(merged) == 1
    assert merged[0].entity_type == "PHONE"
    assert "SEP" in merged[0].detectors


def test_geometry_store_compact_numpy() -> None:
    g = GeometryStore()
    gid1 = g.add_box(10.0, 20.0, 100.0, 40.0)
    gid2 = g.add_polygon([(0.0, 0.0), (50.0, 0.0), (50.0, 30.0), (0.0, 30.0)])
    assert gid1 == 0 and gid2 == 1
    arr = g.to_numpy()
    assert arr.shape == (2, 4)
    assert str(arr.dtype) == "float32"
