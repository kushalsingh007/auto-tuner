"""Tunable RocksDB knob catalog and pre-flight safety validation.

Purpose:
  Defines which RocksDB flags Auto-Tuner is allowed to tune, their ordered discrete
  values, their baseline defaults, and the blacklist of unsafe options that
  must never be modified on a cluster (such as `comparator` or WAL flags).

Used by:
  - `cli.py` to load `configs/search_space.json` at startup.
  - `strategies/` to enumerate valid single-step neighbor configurations.
  - `orchestrator.py` and `agent_tools.py` to validate every candidate
    configuration before `benchmark_runner.py` touches any node.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

Config = dict[str, str]


@dataclass(frozen=True)
class Knob:
    """One tunable RocksDB parameter with an ordered tuple of allowed values.

    Values are stored as strings because both service gflags and RocksDB's
    `SetOptions()` API accept string key-value pairs.
    """

    name: str
    values: tuple[str, ...]
    default: str
    apply_via: str = "gflag"

    def __post_init__(self) -> None:
        """Checks that `default` is in `values` and `apply_via` is supported."""
        if self.default not in self.values:
            raise ValueError(
                f"{self.name}: default {self.default!r} not in values"
            )
        if self.apply_via not in ("gflag", "set_options"):
            raise ValueError(
                f"{self.name}: unknown apply_via {self.apply_via!r}"
            )

    def index_of(self, value: str) -> int:
        """Returns the 0-based position of `value` inside `self.values`."""
        return self.values.index(value)


@dataclass
class SearchSpace:
    """Bounded set of tunable `Knob`s paired with a `forbidden` blacklist."""

    knobs: dict[str, Knob]
    forbidden: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_json(cls, path: str | Path) -> SearchSpace:
        """Loads knob definitions and blacklisted option names from JSON.

        Args:
            path: Path to a search-space JSON file containing `knobs` and an
                optional `forbidden` list.

        Returns:
            Validated `SearchSpace` instance.
        """
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        knobs = {
            entry["name"]: Knob(
                name=entry["name"],
                values=tuple(str(val) for val in entry["values"]),
                default=str(entry["default"]),
                apply_via=entry.get("apply_via", "gflag"),
            )
            for entry in raw["knobs"]
        }
        forbidden = frozenset(raw.get("forbidden", []))
        overlap = forbidden & knobs.keys()
        if overlap:
            raise ValueError(
                f"knobs also listed as forbidden: {sorted(overlap)}"
            )
        return cls(knobs=knobs, forbidden=forbidden)

    def defaults(self) -> Config:
        """Returns the baseline configuration mapping every knob to default."""
        return {name: knob.default for name, knob in self.knobs.items()}

    def validate(self, config: Config) -> None:
        """Verifies that `config` contains only safe, known, in-range settings.

        Args:
            config: Candidate mapping of parameter name to string value.

        Raises:
            ValueError: If `config` contains a blacklisted option, an unknown
                parameter name, or a value outside that knob's `values`.
        """
        for name, value in config.items():
            if name in self.forbidden:
                raise ValueError(f"forbidden option: {name}")
            knob = self.knobs.get(name)
            if knob is None:
                raise ValueError(f"unknown option: {name}")
            if value not in knob.values:
                raise ValueError(f"{name}: value {value!r} not allowed")
