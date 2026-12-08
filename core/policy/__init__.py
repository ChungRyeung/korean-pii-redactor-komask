"""Policy engine: ContextEvidence, priority decision tree, and span conflict merger."""

from .engine import (
    ContextEvidence,
    PolicyConfig,
    decide_candidate,
    merge_overlapping_candidates,
)

__all__ = [
    "ContextEvidence",
    "PolicyConfig",
    "decide_candidate",
    "merge_overlapping_candidates",
]
