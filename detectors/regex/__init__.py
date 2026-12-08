"""Korean rule-based PII detector (v1.2 Rev.2)."""

from .ko_rules import RegexMatch, scan_rule_based

__all__ = ["RegexMatch", "scan_rule_based"]
