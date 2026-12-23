"""CPU-only stylometric forensics, AI-generated text detection, and prompt-group attribution."""

from .detector import StylometricClassifier
from .factor_graph import PromptGroupFactorGraph, verify_lexical_groups
from .features import StylometricFeatureExtractor, empirical_bayes_center, inspect_text
from .typography import TypographyGuard, TypographyRule

__all__ = [
    "PromptGroupFactorGraph",
    "StylometricClassifier",
    "StylometricFeatureExtractor",
    "TypographyGuard",
    "TypographyRule",
    "empirical_bayes_center",
    "inspect_text",
    "verify_lexical_groups",
]
__version__ = "0.1.0"
