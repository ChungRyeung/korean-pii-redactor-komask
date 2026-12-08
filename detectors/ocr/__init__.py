"""RapidOCR (PP-OCRv5_mobile Korean) CPU-only wrapper with 3-step rotation safety."""

from .rapid_ocr import OCRLine, RapidOCRDetector

__all__ = ["OCRLine", "RapidOCRDetector"]
