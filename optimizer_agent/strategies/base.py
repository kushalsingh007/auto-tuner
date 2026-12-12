"""Base search-strategy interface, candidate proposals, and trial records.

Purpose:
  Defines the shared data types (`Proposal`, `Trial`) and the `Strategy`
  interface implemented by `HillClimbing` (for neighbor enumeration) and
  `LLMReasoner` (for LLM-guided selection over those neighbors).
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from optimizer_agent import search_space


@dataclass(frozen=True)
class Proposal:
    """One candidate configuration and the reasoning behind trying it."""

    config: search_space.Config
    rationale: str
    source: str = "strategy"


@dataclass(frozen=True)
class Trial:
    """Outcome of evaluating one `Proposal` via `BenchmarkRunner`."""

    proposal: Proposal
    score: float
    accepted: bool
    metrics: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    rejection_reason: str | None = None


class Strategy(ABC):
    """Generates candidate configurations and decides whether a gain counts."""

    def __init__(
        self,
        space: search_space.SearchSpace,
        rng: random.Random,
    ) -> None:
        """Initializes the strategy with a `SearchSpace` and seeded RNG."""
        self.space = space
        self.rng = rng

    @abstractmethod
    def propose(
        self,
        current: search_space.Config,
        history: list[Trial],
    ) -> Proposal:
        """Returns the next untried `Proposal` from `current` and `history`."""

    def candidates(
        self,
        current: search_space.Config,
        history: list[Trial],
    ) -> list[Proposal]:
        """Returns candidate moves that `LLMReasoner` may select among."""
        return [self.propose(current, history)]

    def accept(
        self,
        candidate_score: float,
        current_score: float,
        threshold: float,
    ) -> bool:
        """Returns `True` only when the score gain exceeds `threshold`."""
        return candidate_score - current_score > threshold
