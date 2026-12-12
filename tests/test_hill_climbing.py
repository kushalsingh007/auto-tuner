"""Unit tests for orchestrator.py and HillClimbing with a scripted runner."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from optimizer_agent import (
    benchmark_runner,
    orchestrator,
    scoring,
    search_space,
    strategies,
)


class ScriptedRunner(benchmark_runner.BenchmarkRunner):
    """Test double scoring a configuration by a deterministic lambda."""

    def __init__(self, score_fn) -> None:
        self.score_fn = score_fn
        self.calls = 0

    def run(
        self,
        config: search_space.Config,
        run_id: str,
        workload_mode: str = "add",
    ) -> scoring.RunResult:
        self.calls += 1
        return scoring.RunResult(
            run_id=run_id,
            metrics={"write_throughput": float(self.score_fn(config))},
            settled=True,
        )


def make_space() -> search_space.SearchSpace:
    return search_space.SearchSpace(
        knobs={
            "a": search_space.Knob(
                name="a", values=("1", "2", "3", "4"), default="1"
            ),
            "b": search_space.Knob(
                name="b", values=("1", "2", "3"), default="2"
            ),
        },
        forbidden=frozenset({"compaction_style"}),
    )


def test_hill_climbing_reaches_peak(tmp_path: Path) -> None:
    space = make_space()
    peak = {"a": "4", "b": "3"}
    bench = ScriptedRunner(
        lambda cfg: -sum(abs(int(cfg[k]) - int(peak[k])) for k in cfg)
    )
    tuner = orchestrator.TuningAgent(
        space=space,
        strategy=strategies.HillClimbing(space, random.Random(0)),
        runner=bench,
        objective=scoring.Objective(),
        settings=orchestrator.AgentSettings(
            budget=50,
            baseline_runs=2,
            noise_k=0.0,
            patience=10,
        ),
        log_path=tmp_path / "log.jsonl",
    )
    report = tuner.run()
    assert report.best_config == peak
    assert report.restored_best is True
    events = [
        json.loads(line)
        for line in (tmp_path / "log.jsonl").read_text().splitlines()
    ]
    turn_events = [e for e in events if e["event"] == "turn_completed"]
    assert len(turn_events) == report.turns


def test_forbidden_option_rejected() -> None:
    with pytest.raises(ValueError, match="forbidden"):
        make_space().validate({"compaction_style": "1"})
