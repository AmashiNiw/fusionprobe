"""Black-box diagnostics for multimodal predictors."""

from .audit import audit
from .report import Report, compare

__all__ = ["Report", "audit", "compare"]
