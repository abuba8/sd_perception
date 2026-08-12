from __future__ import annotations
import numpy as np
from perception.types import Detection, SignText
from perception.utils import get_logger

_logger = get_logger(__name__)

_SIGN_CLASS_IDS = {9, 11} 

class SignReader:
    """Lazy EasyOCR wrapper. Construction fails loudly if easyocr is missing."""

    def __init__(self, languages: tuple[str, ...] = ("en",), use_gpu: bool = False) -> None:
        try:
            import easyocr
        except ImportError as exc:
            raise ImportError(
                "Sign OCR requires easyocr. Install it with `pip install easyocr` "
                "(note: it downloads recognition weights on first run)."
            ) from exc
        self._reader = easyocr.Reader(list(languages), gpu=use_gpu, verbose=False)
        _logger.info("Sign OCR ready (EasyOCR, langs=%s, gpu=%s)", languages, use_gpu)
