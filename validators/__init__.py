"""Independent V1-V7 Fail-Closed Post-Validation & Final Approval Gate."""

from .gate import ValidationReport, run_v1_to_v7_validation

__all__ = ["ValidationReport", "run_v1_to_v7_validation"]
