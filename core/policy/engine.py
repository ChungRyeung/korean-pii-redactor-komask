"""LocalPII v1.2 Rev.2 Policy Engine.

Implements:
- Model-agnostic ContextEvidence (DUAL_ANCHOR | CLASSIFIER | NONE)
- Exhaustive 6-tier Fail-Closed decision tree (zero Dead Zones)
- TIER_1 invariant enforcement (never eligible_for_ignore)
- Span conflict resolution & merge with intra-Tier-2 priorities
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import yaml

from core.document_ir.models import PIICandidate


@dataclass(frozen=True)
class ContextEvidence:
    pos_score: Optional[float] = None
    neg_score: Optional[float] = None
    mode: Literal["DUAL_ANCHOR", "CLASSIFIER", "NONE"] = "NONE"


class PolicyConfig:
    def __init__(self, policies_path: Path, thresholds_path: Path) -> None:
        self.policies = yaml.safe_load(policies_path.read_text(encoding="utf-8"))
        self.thresholds = yaml.safe_load(thresholds_path.read_text(encoding="utf-8"))

        self.entity_tiers: dict[str, str] = self.policies.get("entity_tiers", {})
        self.tier2_priority: dict[str, int] = self.policies.get("tier2_priority", {})
        self.detector_priority: dict[str, int] = self.policies.get("detector_priority", {})

        # Precompute dual-anchor group lookup
        self._dual_group_lookup: dict[str, dict[str, float]] = {}
        da = self.thresholds.get("dual_anchor", {})
        for _gname, gcfg in da.get("groups", {}).items():
            for etype in gcfg.get("entities", []):
                self._dual_group_lookup[etype] = gcfg

    def get_profile(self, profile_name: str = "STANDARD") -> dict:
        profiles = self.policies.get("profiles", {})
        if profile_name not in profiles:
            raise ValueError(f"Unknown policy profile: {profile_name}")
        return profiles[profile_name]

    def _get_mode_entry(self, entity_type: str, ev_mode: str) -> dict[str, float]:
        if ev_mode == "CLASSIFIER":
            sec = self.thresholds.get("classifier", {})
            overrides = sec.get("overrides", {})
            if entity_type in overrides:
                return overrides[entity_type]
            return sec.get("default", {"tau_pos": 0.70, "tau_neg": 0.75, "margin": 0.15})

        sec = self.thresholds.get("dual_anchor", {})
        overrides = sec.get("overrides", {})
        if entity_type in overrides:
            return overrides[entity_type]
        if entity_type in self._dual_group_lookup:
            return self._dual_group_lookup[entity_type]
        return sec.get("default", {"tau_pos": 0.78, "tau_neg": 0.78, "margin": 0.04})

    def get_tau_pos(self, entity_type: str, ev_mode: str) -> float:
        return float(self._get_mode_entry(entity_type, ev_mode)["tau_pos"])

    def get_tau_neg(self, entity_type: str, ev_mode: str) -> float:
        return float(self._get_mode_entry(entity_type, ev_mode)["tau_neg"])

    def get_margin(self, entity_type: str, ev_mode: str) -> float:
        return float(self._get_mode_entry(entity_type, ev_mode)["margin"])

    def get_track_b_thresholds(self) -> dict[str, float]:
        return self.thresholds.get(
            "track_b",
            {"tau_pos": 0.835, "tau_neg": 0.815, "margin": 0.03, "min_chars": 12, "max_length": 128},
        )

    def get_vision_thresholds(self) -> dict[str, float]:
        return self.thresholds.get(
            "vision",
            {
                "yunet_score_threshold": 0.65,
                "yunet_nms_threshold": 0.30,
                "yunet_tile_overlap": 0.15,
                "ocr_min_avg_score_for_no_rotate": 0.65,
                "ocr_min_chars_for_no_rotate": 8,
            },
        )


def _is_invalid_num(val: Optional[float]) -> bool:
    return val is not None and (math.isnan(val) or math.isinf(val))


def decide_candidate(
    cand: PIICandidate,
    ev: ContextEvidence,
    cfg: PolicyConfig,
    mode: str = "STANDARD",
) -> Literal["REDACT", "REVIEW", "IGNORE", "BLOCK"]:
    """Exhaustive 6-tier Fail-Closed decision tree (v1.2 Rev.2 Section 2.2)."""
    # Invariant: TIER_1 can NEVER be eligible_for_ignore
    if cand.risk_tier == "TIER_1":
        cand.eligible_for_ignore = False

    # 1st: Numerical error or inference exception -> File-level Fail-Closed BLOCK
    if cand.inference_error or _is_invalid_num(ev.pos_score) or _is_invalid_num(ev.neg_score):
        return "BLOCK"

    # 2nd: Tier-1 deterministic pattern or hard-positive rule -> Never rejected by context
    if cand.risk_tier == "TIER_1" and not cand.is_ocr_fallback_only:
        return "REDACT"
    if cand.hard_positive:
        return "REDACT"

    # When no context scorer evidence is provided
    if ev.mode == "NONE" or ev.pos_score is None:
        return "REDACT" if mode == "STRICT" else "REVIEW"

    # Common DUAL_ANCHOR / CLASSIFIER normalization
    s_pos = ev.pos_score
    s_neg = ev.neg_score if ev.neg_score is not None else (1.0 - s_pos)
    delta_s = s_pos - s_neg

    cand.context_mode = ev.mode
    cand.context_pos = round(float(s_pos), 4)
    cand.context_neg = round(float(s_neg), 4)
    cand.context_margin = round(float(delta_s), 4)

    pos_pass = s_pos >= cfg.get_tau_pos(cand.entity_type, ev.mode)
    neg_pass = s_neg >= cfg.get_tau_neg(cand.entity_type, ev.mode)
    margin = cfg.get_margin(cand.entity_type, ev.mode)

    # 3rd: Conflicting context (both pos & neg pass, or conflicting keywords)
    if (pos_pass and neg_pass) or cand.has_conflicting_keywords:
        return "REDACT" if mode == "STRICT" else "REVIEW"

    # 4th: Positive context dominant
    if pos_pass and delta_s > margin:
        return "REDACT"

    # 5th: Negative context dominant + ignore eligible (Tier-2 low-confidence ONLY)
    if cand.risk_tier != "TIER_1" and neg_pass and delta_s < -margin and cand.eligible_for_ignore:
        return "IGNORE"

    # 6th: All uncertain / boundary / sub-threshold regions (Zero Dead Zones)
    return "REDACT" if mode == "STRICT" else "REVIEW"


def _candidate_rank(cand: PIICandidate, cfg: PolicyConfig) -> tuple[int, int, int, int, float]:
    tier_score = {"TIER_1": 3, "TIER_2": 2, "TIER_3": 1, "VISUAL": 3}.get(cand.risk_tier, 0)
    span_len = (
        (cand.norm_end - cand.norm_start)
        if (cand.norm_start is not None and cand.norm_end is not None)
        else 0
    )
    etype_key = cand.entity_type
    if etype_key == "BANK_ACCOUNT" and "SEP" in cand.detectors:
        etype_key = "BANK_ACCOUNT_SEP"
    intra_tier = cfg.tier2_priority.get(etype_key, 50)
    det_score = 0
    for d in cand.detectors:
        if d in ("LEGACY_CHECKSUM", "LUHN", "BIZ_CHECKSUM", "CORP_CHECKSUM"):
            det_score = max(det_score, cfg.detector_priority.get("REGEX_CHECKSUM", 100))
        elif "FALLBACK" in d:
            det_score = max(det_score, 40)
        elif "REGEX" in d:
            det_score = max(det_score, cfg.detector_priority.get("REGEX", 90))
        elif "NER" in d:
            det_score = max(det_score, cfg.detector_priority.get("NER", 80))
        elif "DICT" in d:
            det_score = max(det_score, cfg.detector_priority.get("DICTIONARY", 60))
    return (tier_score, intra_tier, span_len, det_score, cand.confidence)


def merge_overlapping_candidates(
    candidates: list[PIICandidate],
    cfg: PolicyConfig,
) -> list[PIICandidate]:
    """Resolve overlapping spans on the same segment according to v1.2 Section 2.2."""
    text_cands = [
        c for c in candidates if c.segment_id is not None and c.norm_start is not None and c.norm_end is not None
    ]
    other_cands = [c for c in candidates if c not in text_cands]

    by_seg: dict[str, list[PIICandidate]] = {}
    for c in text_cands:
        by_seg.setdefault(c.segment_id or "", []).append(c)

    merged_all: list[PIICandidate] = list(other_cands)

    for _seg_id, seg_cands in by_seg.items():
        seg_cands.sort(key=lambda c: (c.norm_start or 0, -(c.norm_end or 0)))
        clusters: list[list[PIICandidate]] = []
        for cand in seg_cands:
            if not clusters:
                clusters.append([cand])
                continue
            cur_cluster = clusters[-1]
            cur_max_end = max(x.norm_end or 0 for x in cur_cluster)
            if (cand.norm_start or 0) < cur_max_end:
                cur_cluster.append(cand)
            else:
                clusters.append([cand])

        for cluster in clusters:
            if len(cluster) == 1:
                merged_all.append(cluster[0])
                continue

            # Keep Tier-3 narrative sentences independent from Tier-1/2 token spans
            t3 = [c for c in cluster if c.risk_tier == "TIER_3"]
            t12 = [c for c in cluster if c.risk_tier != "TIER_3"]
            merged_all.extend(t3)
            if not t12:
                continue

            # Special rule 1: if a CORP_NUM explicitly matched via nearest '법인' label,
            # prevent an overlapping generic RRN/BANK_ACCOUNT from overriding it.
            corp_hits = [c for c in t12 if c.entity_type == "CORP_NUM" and "CORP_LABEL" in c.detectors]
            # Special rule 2: explicit ORG_LABEL enclosing a short interior NER-only PERSON fragment
            org_lbl_hits = [c for c in t12 if c.entity_type == "ORG" and "ORG_LABEL" in c.detectors]
            if corp_hits:
                winner = max(corp_hits, key=lambda c: _candidate_rank(c, cfg))
            elif org_lbl_hits and all(
                (c.entity_type == "ORG" or (c.entity_type == "PERSON" and "DICTIONARY" not in c.detectors and ((c.norm_end or 0) - (c.norm_start or 0)) < ((org_lbl_hits[0].norm_end or 0) - (org_lbl_hits[0].norm_start or 0))))
                for c in t12
            ):
                winner = max(org_lbl_hits, key=lambda c: _candidate_rank(c, cfg))
            else:
                winner = max(t12, key=lambda c: _candidate_rank(c, cfg))

            # Preserve all detectors and extend span if identical entity type overlaps
            all_detectors: list[str] = []
            for c in t12:
                for d in c.detectors:
                    if d not in all_detectors:
                        all_detectors.append(d)

            same_type = [c for c in t12 if c.entity_type == winner.entity_type]
            min_start = min(c.norm_start or 0 for c in same_type)
            max_end = max(c.norm_end or 0 for c in same_type)

            winner = winner.model_copy(
                update={
                    "norm_start": min_start,
                    "norm_end": max_end,
                    "detectors": all_detectors,
                    "hard_positive": any(c.hard_positive for c in same_type),
                    "has_conflicting_keywords": any(c.has_conflicting_keywords for c in same_type),
                }
            )
            merged_all.append(winner)

    return merged_all
