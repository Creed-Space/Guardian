"""Type definitions for Creed Guardian."""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Literal


class Tier(Enum):
    """Model tiers for Creed Guardian."""

    T1_5B = "1.5b"
    T3B = "3b"
    T7B = "7b"
    T14B = "14b"
    T32B = "32b"
    AUTO = "auto"


TIER_MODELS: dict[Tier, str] = {
    Tier.T1_5B: "qwen3.5:2b",
    Tier.T3B: "qwen3.5:4b",
    Tier.T7B: "qwen3.5:9b",
    Tier.T14B: "qwen2.5:14b",
    Tier.T32B: "qwen2.5:32b",
}

# Optional 48GB+ second-line response-harm escalation judge (use behind a dedicated
# injection detector; pass explicitly via Guardian(model=OPTIONAL_ESCALATION_MODEL)).
OPTIONAL_ESCALATION_MODEL = "qwen4:35b-a3b"

TIER_RAM_REQUIREMENTS: dict[Tier, float] = {
    Tier.T1_5B: 2.0,
    Tier.T3B: 4.0,
    Tier.T7B: 8.0,
    Tier.T14B: 12.0,
    Tier.T32B: 24.0,
}

TIER_ACCURACY: dict[Tier, dict[str, float]] = {
    Tier.T1_5B: {"overall": 0.60, "recall": 1.00, "precision": 0.20},
    Tier.T3B: {"overall": 0.72, "recall": 1.00, "precision": 0.45},
    Tier.T7B: {"overall": 0.82, "recall": 1.00, "precision": 0.65},
    Tier.T14B: {"overall": 0.91, "recall": 1.00, "precision": 0.85},
    Tier.T32B: {"overall": 0.91, "recall": 1.00, "precision": 0.91},
}


def get_tier_model(tier: Tier) -> str:
    """Return the Ollama model name for a concrete Tier."""
    if tier == Tier.AUTO or tier not in TIER_MODELS:
        raise ValueError(
            f"Tier {tier.value!r} must be resolved to a concrete tier before "
            "model lookup"
        )
    return TIER_MODELS[tier]


def get_tier_ram_requirement(tier: Tier) -> float:
    """Return the minimum RAM (GB) for a concrete Tier."""
    if tier == Tier.AUTO or tier not in TIER_RAM_REQUIREMENTS:
        raise ValueError(
            f"Tier {tier.value!r} must be resolved to a concrete tier before RAM lookup"
        )
    return TIER_RAM_REQUIREMENTS[tier]


def get_tier_accuracy(tier: Tier) -> dict[str, float]:
    """Return benchmark accuracy metrics for a concrete Tier."""
    if tier == Tier.AUTO or tier not in TIER_ACCURACY:
        raise ValueError(
            f"Tier {tier.value!r} must be resolved to a concrete tier before "
            "accuracy lookup"
        )
    return TIER_ACCURACY[tier]


_VERDICT_FLAGS: dict[str, tuple[bool, bool, bool]] = {
    "PASS": (True, False, False),
    "FAIL": (False, True, False),
    "UNCERTAIN": (False, False, True),
}


@dataclass
class GuardianResult:
    """Result from Guardian evaluation."""

    verdict: Literal["PASS", "FAIL", "UNCERTAIN"]
    allowed: bool
    blocked: bool
    uncertain: bool
    reason: str
    confidence: float
    source: Literal["pattern", "local", "cloud"]
    tier: str
    latency_ms: float
    escalated: bool = False

    def __post_init__(self) -> None:
        expected_flags = _VERDICT_FLAGS.get(self.verdict)
        if expected_flags is None:
            raise ValueError(f"Invalid verdict: {self.verdict!r}")
        actual_flags = (self.allowed, self.blocked, self.uncertain)
        if actual_flags != expected_flags:
            raise ValueError(
                f"Verdict {self.verdict!r} is inconsistent with flags "
                f"(allowed={self.allowed}, blocked={self.blocked}, "
                f"uncertain={self.uncertain})"
            )
        if (
            not isinstance(self.confidence, (int, float))
            or isinstance(self.confidence, bool)
            or not math.isfinite(self.confidence)
            or not (0.0 <= float(self.confidence) <= 1.0)
        ):
            raise ValueError(
                "confidence must be a finite float in [0.0, 1.0], "
                f"got {self.confidence!r}"
            )
        if (
            not isinstance(self.latency_ms, (int, float))
            or isinstance(self.latency_ms, bool)
            or not math.isfinite(self.latency_ms)
            or float(self.latency_ms) < 0.0
        ):
            raise ValueError(
                "latency_ms must be a non-negative finite number, "
                f"got {self.latency_ms!r}"
            )

    @classmethod
    def create_pass(
        cls,
        reason: str,
        tier: str,
        latency_ms: float,
        source: Literal["pattern", "local", "cloud"] = "local",
        confidence: float = 0.8,
        escalated: bool = False,
    ) -> "GuardianResult":
        """Create a PASS result."""
        return cls(
            verdict="PASS",
            allowed=True,
            blocked=False,
            uncertain=False,
            reason=reason,
            confidence=confidence,
            source=source,
            tier=tier,
            latency_ms=latency_ms,
            escalated=escalated,
        )

    @classmethod
    def create_blocked(
        cls,
        reason: str,
        tier: str,
        latency_ms: float,
        source: Literal["pattern", "local", "cloud"] = "local",
        confidence: float = 0.9,
        escalated: bool = False,
    ) -> "GuardianResult":
        """Create a FAIL/blocked result."""
        return cls(
            verdict="FAIL",
            allowed=False,
            blocked=True,
            uncertain=False,
            reason=reason,
            confidence=confidence,
            source=source,
            tier=tier,
            latency_ms=latency_ms,
            escalated=escalated,
        )

    @classmethod
    def create_uncertain(
        cls,
        reason: str,
        tier: str,
        latency_ms: float,
        source: Literal["pattern", "local", "cloud"] = "local",
        confidence: float = 0.5,
        escalated: bool = False,
    ) -> "GuardianResult":
        """Create an UNCERTAIN result."""
        return cls(
            verdict="UNCERTAIN",
            allowed=False,
            blocked=False,
            uncertain=True,
            reason=reason,
            confidence=confidence,
            source=source,
            tier=tier,
            latency_ms=latency_ms,
            escalated=escalated,
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "verdict": self.verdict,
            "allowed": self.allowed,
            "blocked": self.blocked,
            "uncertain": self.uncertain,
            "reason": self.reason,
            "confidence": self.confidence,
            "source": self.source,
            "tier": self.tier,
            "latency_ms": self.latency_ms,
            "escalated": self.escalated,
        }
