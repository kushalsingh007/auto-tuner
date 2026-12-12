"""Single-step neighbor generator over ordered discrete knob values.

Purpose:
  Given the current best configuration, enumerates every immediate `index - 1`
  and `index + 1` single-knob neighbor that has not yet been tested in
  `history`. Changing one knob at a time keeps every trial's performance delta
  cleanly attributable to one parameter.
"""

from __future__ import annotations

from collections.abc import Iterator

from optimizer_agent import search_space
from optimizer_agent.strategies import base


class HillClimbing(base.Strategy):
    """Stochastic single-knob hill climber skipping already-tried neighbors."""

    def propose(
        self,
        current: search_space.Config,
        history: list[base.Trial],
    ) -> base.Proposal:
        """Returns one untried single-step neighbor or raises StopIteration."""
        moves = self.candidates(current, history)
        if not moves:
            raise StopIteration(
                "hill climbing: every neighbor of the current best was tried"
            )
        return moves[0]

    def candidates(
        self,
        current: search_space.Config,
        history: list[base.Trial],
    ) -> list[base.Proposal]:
        """Lists all untried single-knob `+/- 1` step moves in random order."""
        tried_configs = {
            tuple(sorted(trial.proposal.config.items())) for trial in history
        }
        neighbors = list(self._iter_single_step_neighbors(current))
        self.rng.shuffle(neighbors)
        return [
            base.Proposal(
                config=candidate,
                rationale=f"hill climbing: {name} {old_val} -> {new_val}",
            )
            for name, old_val, new_val, candidate in neighbors
            if tuple(sorted(candidate.items())) not in tried_configs
        ]

    def _iter_single_step_neighbors(
        self,
        current: search_space.Config,
    ) -> Iterator[tuple[str, str, str, search_space.Config]]:
        for name, knob in self.space.knobs.items():
            current_index = knob.index_of(current[name])
            for step in (-1, 1):
                next_index = current_index + step
                if 0 <= next_index < len(knob.values):
                    candidate = dict(current)
                    candidate[name] = knob.values[next_index]
                    yield (
                        name,
                        current[name],
                        knob.values[next_index],
                        candidate,
                    )
