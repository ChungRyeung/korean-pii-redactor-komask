"""Shared 39-BIO Label Schema for LocalPII v1.2 (19 Text PII Entities + O)."""

from __future__ import annotations

ENTITY_TYPES_19: tuple[str, ...] = (
    # Tier-1 (5)
    "RRN",
    "FGN",
    "PASSPORT",
    "DRIVER_LICENSE",
    "CREDIT_CARD",
    # Tier-2 (14)
    "PERSON",
    "PHONE",
    "EMAIL",
    "ADDRESS",
    "BANK_ACCOUNT",
    "BIZ_NUM",
    "CORP_NUM",
    "VEHICLE_NO",
    "DOB",
    "ORG",
    "TITLE",
    "EMP_STU_ID",
    "USER_ID",
    "IP_MAC",
)

TIER1_SET = frozenset({"RRN", "FGN", "PASSPORT", "DRIVER_LICENSE", "CREDIT_CARD"})

LABEL_LIST: list[str] = ["O"]
for _et in ENTITY_TYPES_19:
    LABEL_LIST.append(f"B-{_et}")
    LABEL_LIST.append(f"I-{_et}")

LABEL2ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(LABEL_LIST)}
ID2LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(LABEL_LIST)}

assert len(LABEL_LIST) == 39, f"Expected 39 BIO labels, got {len(LABEL_LIST)}"
