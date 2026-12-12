"""Pluggable search strategies for Auto-Tuner."""

from __future__ import annotations

from optimizer_agent.strategies import base, hill_climbing

Proposal = base.Proposal
Strategy = base.Strategy
Trial = base.Trial
HillClimbing = hill_climbing.HillClimbing

STRATEGIES: dict[str, type[Strategy]] = {
    "hill_climbing": HillClimbing,
}

__all__ = [
    "HillClimbing",
    "Proposal",
    "STRATEGIES",
    "Strategy",
    "Trial",
]
