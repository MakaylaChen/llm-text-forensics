"""Configurable typographic invariant rules for AI authorship attribution."""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set


@dataclass(frozen=True)
class TypographyRule:
    """Forbid a set of candidate labels when a surface substring marker appears in text."""

    marker: str
    forbidden_labels: Set[str] = field(default_factory=set)
    allowed_labels: Optional[Set[str]] = None
    description: str = ""

    def allows(self, label: str, text: str) -> bool:
        if self.marker not in text:
            return True
        if self.allowed_labels is not None and label not in self.allowed_labels:
            return False
        if label in self.forbidden_labels:
            return False
        return True


class TypographyGuard:
    """Enforces typographic invariants across candidate labels for a given passage."""

    def __init__(self, rules: Optional[Sequence[TypographyRule]] = None):
        self.rules: List[TypographyRule] = list(rules or [])

    def allows(self, label: str, text: str) -> bool:
        return all(rule.allows(label, text) for rule in self.rules)

    def allowed_mask(self, labels: Sequence[str], text: str) -> List[bool]:
        return [self.allows(label, text) for label in labels]

    @classmethod
    def default_llm_rules(cls, labels: Iterable[str]) -> "TypographyGuard":
        """Build common typographic invariants observed in LLM prose families.

        Example presets:
          - Curly quotes/apostrophes (`’‘“”`) rarely appear in certain ASCII-strict families.
          - Spaced em-dashes (` — `) vs unspaced em-dashes (`—`) separate model styles.
        Users can customize or pass an empty `TypographyGuard()` when training custom corpora.
        """
        label_list = list(labels)
        rules: List[TypographyRule] = []
        # Example rule only activates if caller opts in via explicit family prefixes
        no_em_dash = {l for l in label_list if l.startswith("gemini-")}
        if no_em_dash:
            rules.append(
                TypographyRule(
                    marker="—",
                    forbidden_labels=no_em_dash,
                    description="Suppress Gemini family when em-dash appears",
                )
            )
        spaced_allowed = {
            l for l in label_list
            if l in {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
        }
        if spaced_allowed and len(spaced_allowed) < len(label_list):
            rules.append(
                TypographyRule(
                    marker=" — ",
                    allowed_labels=spaced_allowed,
                    description="Restrict spaced em-dash to verified spaced-dash models",
                )
            )
        no_curly = {l for l in label_list if l.startswith(("claude-", "glm-"))}
        if no_curly:
            for ch in ("’", "‘", "“", "”"):
                rules.append(
                    TypographyRule(
                        marker=ch,
                        forbidden_labels=no_curly,
                        description=f"Forbid curly punctuation {ch} for ASCII-quote families",
                    )
                )
        return cls(rules)
